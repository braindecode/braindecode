# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import math
from typing import Annotated

import torch
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Probability, Sizes, check_divisible


class HandDisentanglement(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""HandDisentanglement from Yuan et al. (2024, 2025) [yuan2024handdt]_, [yuan2025handdt]_.

    :bdg-success:`Convolution` :bdg-warning:`Interpretability`

    :Application: Gesture recognition (sEMG)
    :Modality: sEMG
    :Task: Prediction, Embedding
    :Sampling rate: 2048 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. versionadded:: 2.2

    Dual-branch convolutional disentanglement network for high-density surface
    electromyography (HD-sEMG) hand gesture recognition [yuan2024handdt]_,
    [yuan2025handdt]_. Given a multi-channel HD-sEMG tensor
    :math:`x \in \mathbb{R}^{B \times C \times T}`, electrode channels are
    arranged into a 2-D spatial grid :math:`H_{\mathrm{grid}} \times
    W_{\mathrm{grid}} = C` while the :math:`T` temporal samples or per-electrode
    signal measures form the 2-D convolution input channels. Two parallel
    strided convolutional encoders extract a gesture-related pattern-specific
    latent map :math:`z_p` (``encoder_p``) and a subject-specific variation
    latent map :math:`z_s` (``encoder_s``) aligned with the forearm electrode
    topology. A two-layer pattern MLP projects :math:`z_p` to the gesture
    embedding read out by ``final_layer``.

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/handdisentanglement_arch.png
        :align: center
        :alt: HandDisentanglement architecture
        :width: 100%

    In the canonical 256-channel Hyser HD-sEMG setup (four :math:`8 \times 8`
    forearm arrays arranged into :math:`H_{\mathrm{grid}} = 16` rows by
    :math:`W_{\mathrm{grid}} = 16` columns at 2048 Hz with :math:`T` per-channel
    measures or time samples), ``HandDisentanglement`` reshapes :math:`x` to
    :math:`(B, T, 16, 16)`, runs three strided-2 convolutional stages of widths
    ``(512, 256, 128)`` to produce :math:`(B, 128, 2, 2)` spatial latent maps
    (flattened dimension :math:`512`), projects :math:`z_p` through two hidden
    linear layers of width ``256``, and predicts gesture class logits::

        x (B, C, T)
          -> transpose + reshape to electrode grid -> (B, T, H_grid, W_grid)
          -> encoder_p: 3 x [Conv2d(k, s, p) -> Dropout -> InstanceNorm2d -> act]
             -> z_pattern (B, C_last, H_out, W_out)               [return_features: "features"]
          -> encoder_s: 3 x [Conv2d(k, s, p) -> Dropout -> InstanceNorm2d -> act]
             -> z_subject (B, C_last, H_out, W_out)               [return_features: "subject_features"]
          -> pattern_projector: Flatten -> Linear(D_lat, H_mlp) -> head_act
                                -> Linear(H_mlp, H_mlp) -> head_act
             -> embedding (B, H_mlp)                              [return_features: "embedding"]
          -> final_layer: Linear(H_mlp, n_outputs) -> logits (B, n_outputs)

    .. rubric:: Macro Components

    - ``HandDisentanglement.encoder_p`` **Pattern-specific 2-D spatial encoder**

      *Operations.* Applies ``len(encoder_channels)`` sequential stages, each
      computing :class:`torch.nn.Conv2d` with ``(kernel_size, stride, padding)``,
      :class:`torch.nn.Dropout` (``drop_prob``),
      :class:`torch.nn.InstanceNorm2d` (``eps=instance_norm_eps``), and
      ``activation`` (default :class:`torch.nn.LeakyReLU` with
      ``negative_slope=leaky_relu_slope``). Spatial dimensions follow
      :math:`H_{i+1} = \lfloor (H_i + 2p - k) / s \rfloor + 1` and
      :math:`W_{i+1} = \lfloor (W_i + 2p - k) / s \rfloor + 1`.

      *Role.* Extracts gesture-specific muscle-activation representations
      invariant to cross-subject amplitude and placement variations
      (``Encoder_p`` in the reference).

    - ``HandDisentanglement.encoder_s`` **Subject-specific 2-D spatial encoder**

      *Operations.* Mirrors ``encoder_p`` with independent parameters over the
      same 2-D spatial grid :math:`(B, T, H_{\mathrm{grid}}, W_{\mathrm{grid}})`.

      *Role.* Captures subject- and recording-specific nuisance factors
      (physiology, contraction habits, electrode shift) exposed alongside
      ``z_pattern`` when ``return_features=True`` for disentanglement losses
      (``Encoder_s`` in the reference).

    - ``HandDisentanglement.pattern_projector`` **Pattern MLP feature projector**

      *Operations.* Flattens :math:`z_p` from :math:`(B, C_{\mathrm{last}},
      H_{\mathrm{out}}, W_{\mathrm{out}})` to :math:`(B, D_{\mathrm{lat}})` and
      applies two ``Linear -> head_activation`` layers of width
      ``head_hidden_dim`` (``ANNmodel.fc1`` and ``ANNmodel.fc2`` in the
      reference).

      *Role.* Maps the spatial pattern latent tensor into a compact gesture
      embedding suitable for linear classification.

    - ``HandDisentanglement.final_layer`` **Gesture classification head**

      *Operations.* Single :class:`torch.nn.Linear` projection from
      ``head_hidden_dim`` to ``n_outputs`` (``ANNmodel.fc3`` in the reference).

      *Role.* Produces unnormalized gesture logits from the pattern-specific
      embedding.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** ``n_times`` defines the input channel count of the first
      2-D convolution, accepting either precomputed per-electrode measures
      (time-domain features, RMS envelopes, STFT bins) or fixed-length raw
      sEMG windows.
    - **Spatial:** folds ``n_chans`` electrodes into a 2-D grid
      :math:`H_{\mathrm{grid}} \times W_{\mathrm{grid}}` (defaulting to the
      largest factor :math:`\le \lfloor\sqrt{C}\rfloor`, giving :math:`16 \times
      16` for 256-channel Hyser HD-sEMG and :math:`8 \times 16` for 128-channel
      arrays) and preserves 2-D muscle-activation locality across strided
      convolutions and per-sample instance normalization.
    - **Spectral:** operates directly on the supplied time-domain waveforms or
      pre-extracted spectral/time-domain measures without an internal STFT.

    .. rubric:: Additional Mechanisms

    - **Disentangled feature extraction:** calling
      ``model(x, return_features=True)`` returns
      ``{"features": z_pattern, "embedding": embedding, "subject_features":
      z_subject, "cls_token": None}`` so downstream training loops can attach
      triplet, cross-reconstruction, or auxiliary losses on both ``z_pattern``
      and ``z_subject``.
    - **Scope:** the pretraining reconstruction decoder (``Decoder`` /
      ``Decoder_vae``) and adversarial discriminator (``Discriminator_gan``)
      from the authors' Lightning training script are not part of this
      classification and representation class.
    - **Input requirements:** fixed ``(batch, n_chans, n_times)`` geometry where
      the downsampled spatial grid after ``encoder_p`` retains at least two
      spatial elements (:math:`H_{\mathrm{out}} \cdot W_{\mathrm{out}} \ge 2`)
      as required by :class:`torch.nn.InstanceNorm2d`.

    Parameters
    ----------
    grid_rows : int or None, default=None
        Number of rows :math:`H_{\mathrm{grid}}` in the 2-D HD-sEMG electrode
        grid. Must divide ``n_chans`` when provided. When ``None``, uses the
        largest divisor of ``n_chans`` not exceeding
        :math:`\lfloor \sqrt{\text{n\_chans}} \rfloor` (yielding ``16`` for
        256-channel Hyser HD-sEMG).
    encoder_channels : Sequence[int], default=(512, 256, 128)
        Output channel widths of the sequential 2-D convolutional stages in
        both ``encoder_p`` and ``encoder_s`` (``encoder_channels[1:]`` in the
        reference).
    kernel_size : int, default=3
        Spatial convolution kernel size in each encoder stage.
    stride : int, default=2
        Spatial downsampling stride in each encoder stage.
    padding : int, default=1
        Zero-padding applied to each spatial convolution in the encoders.
    head_hidden_dim : int, default=256
        Hidden width of the two-layer pattern classifier MLP
        (``hidden_dim`` of ``ANNmodel`` in the reference).
    drop_prob : float, default=0.1
        Dropout probability applied after each encoder convolution
        (``0.1`` in ``Encoder_p`` and ``Encoder_s`` in the reference).
    leaky_relu_slope : float, default=0.2
        Negative slope passed to :class:`torch.nn.LeakyReLU` when
        ``activation`` (or ``head_activation``) is :class:`torch.nn.LeakyReLU`
        (``0.2`` in the reference).
    instance_norm_eps : float, default=1e-5
        Numerical stability epsilon passed to :class:`torch.nn.InstanceNorm2d`.
    activation : type[nn.Module], default=nn.LeakyReLU
        Activation module class used in each convolutional stage of
        ``encoder_p`` and ``encoder_s``.
    head_activation : type[nn.Module], default=nn.ReLU
        Activation module class used inside ``pattern_projector``
        (``nn.ReLU`` in ``ANNmodel`` in the reference).

    References
    ----------
    .. [yuan2024handdt] Yuan, Y., Liu, J., Dai, C., Liu, X., Hu, B., & Fan, J.
       (2024). Exploring pattern-specific components associated with hand
       gestures through different sEMG measures. Journal of NeuroEngineering
       and Rehabilitation, 21(1), 233.
       https://doi.org/10.1186/s12984-024-01526-3
    .. [yuan2025handdt] Yuan, Y., Liu, J., Jiang, X., Fan, J., Chou, C.-H., &
       Dai, C. (2025). Understanding of task-specific and subject-specific
       components in surface EMG. International Journal of Neural Systems,
       35(09), 2550046.
       https://doi.org/10.1142/S0129065725500467
    """

    _time_axis = "fixed"
    _channel_axis = "fixed"

    def __init__(
        self,
        # braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # model-specific parameters
        grid_rows: PositiveInt | None = None,
        encoder_channels: Sizes = (512, 256, 128),
        kernel_size: PositiveInt = 3,
        stride: PositiveInt = 2,
        padding: NonNegativeInt = 1,
        head_hidden_dim: PositiveInt = 256,
        drop_prob: Probability = 0.1,
        leaky_relu_slope: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 0.2,
        instance_norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        activation: type[nn.Module] = nn.LeakyReLU,
        head_activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )
        if not isinstance(head_activation, type) or not issubclass(
            head_activation, nn.Module
        ):
            raise ValueError(
                "head_activation must be an nn.Module subclass, "
                f"got {head_activation!r}."
            )

        resolved_n_times = self.n_times
        resolved_n_chans = self.n_chans
        if grid_rows is not None:
            check_divisible(n_chans=resolved_n_chans, grid_rows=grid_rows)
            resolved_rows = grid_rows
        else:
            resolved_rows = 1
            for candidate in range(math.isqrt(resolved_n_chans), 0, -1):
                if resolved_n_chans % candidate == 0:
                    resolved_rows = candidate
                    break
        resolved_cols = resolved_n_chans // resolved_rows

        channels_tuple = tuple(int(c) for c in encoder_channels)
        out_h, out_w = resolved_rows, resolved_cols
        for stage_idx in range(len(channels_tuple)):
            out_h = (out_h + 2 * padding - kernel_size) // stride + 1
            out_w = (out_w + 2 * padding - kernel_size) // stride + 1
            if out_h < 1 or out_w < 1:
                raise ValueError(
                    f"Spatial grid ({resolved_rows}, {resolved_cols}) collapses to "
                    f"({out_h}, {out_w}) at encoder stage {stage_idx + 1} with "
                    f"kernel_size={kernel_size}, stride={stride}, padding={padding}."
                )
            if out_h * out_w < 2:
                raise ValueError(
                    f"Spatial grid ({resolved_rows}, {resolved_cols}) collapses to "
                    f"({out_h}, {out_w}) at encoder stage {stage_idx + 1}, which has "
                    "fewer than 2 spatial elements required by InstanceNorm2d. Use a "
                    "larger electrode grid, fewer encoder_channels stages, or a "
                    "smaller stride."
                )

        self.grid_rows = grid_rows
        self.resolved_grid_rows = resolved_rows
        self.resolved_grid_cols = resolved_cols
        self.encoder_channels = channels_tuple
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.head_hidden_dim = head_hidden_dim
        self.drop_prob = drop_prob
        self.leaky_relu_slope = leaky_relu_slope
        self.instance_norm_eps = instance_norm_eps
        self.activation = activation
        self.head_activation = head_activation
        self.latent_spatial_shape = (out_h, out_w)
        self.latent_dim = channels_tuple[-1] * out_h * out_w

        self.encoder_p = _SpatialConvEncoder(
            in_channels=resolved_n_times,
            stage_channels=channels_tuple,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            drop_prob=drop_prob,
            instance_norm_eps=instance_norm_eps,
            activation=activation,
            leaky_relu_slope=leaky_relu_slope,
        )
        self.encoder_s = _SpatialConvEncoder(
            in_channels=resolved_n_times,
            stage_channels=channels_tuple,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            drop_prob=drop_prob,
            instance_norm_eps=instance_norm_eps,
            activation=activation,
            leaky_relu_slope=leaky_relu_slope,
        )
        self.pattern_projector = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(self.latent_dim, head_hidden_dim),
            _make_activation(head_activation, leaky_relu_slope),
            nn.Linear(head_hidden_dim, head_hidden_dim),
            _make_activation(head_activation, leaky_relu_slope),
        )
        self.final_layer = nn.Linear(head_hidden_dim, self.n_outputs)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Classify an HD-sEMG window ``x`` or return disentangled latent maps.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            If ``True``, return ``{"features": z_pattern, "embedding":
            embedding, "subject_features": z_subject, "cls_token": None}``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Gesture class logits ``(batch, n_outputs)``, or the disentangled
            feature dictionary when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                "HandDisentanglement expects a 3-D input (batch, n_chans, n_times), "
                f"got {x.ndim}-D."
            )
        check_n_chans(x, self.n_chans, "HandDisentanglement")
        if x.size(-1) != self.n_times:
            raise ValueError(
                f"HandDisentanglement expects n_times={self.n_times}, got {x.size(-1)}."
            )

        batch_size = x.size(0)
        # Arrange electrodes into 2-D spatial grid with time/features as channels:
        # (B, n_chans, n_times) -> (B, n_times, H_grid, W_grid)
        grid = x.transpose(1, 2).reshape(
            batch_size,
            self.n_times,
            self.resolved_grid_rows,
            self.resolved_grid_cols,
        )

        # Extract pattern-specific spatial latent map: (B, C_last, H_out, W_out)
        z_pattern = self.encoder_p(grid)
        # Project flattened pattern latent to classifier embedding: (B, head_hidden_dim)
        embedding = self.pattern_projector(z_pattern)

        if return_features:
            # Extract subject-specific spatial latent map: (B, C_last, H_out, W_out)
            z_subject = self.encoder_s(grid)
            out: dict[str, torch.Tensor | None] = {
                "features": z_pattern,
                "embedding": embedding,
                "subject_features": z_subject,
                "cls_token": None,
            }
            return out

        # Project pattern-specific embedding to gesture logits: (B, n_outputs)
        return self.final_layer(embedding)


def _make_activation(
    activation: type[nn.Module],
    leaky_relu_slope: float,
) -> nn.Module:
    """Instantiate an activation class, passing ``negative_slope`` for LeakyReLU."""
    if activation is nn.LeakyReLU:
        return activation(negative_slope=leaky_relu_slope)
    return activation()


class _SpatialConvEncoder(nn.Module):
    """Strided 2-D convolutional encoder branch for HD-sEMG spatial maps.

    Applies ``len(stage_channels)`` sequential stages of
    ``Conv2d -> Dropout -> InstanceNorm2d -> activation`` over the 2-D
    electrode grid.

    Input shape: ``(batch, in_channels, H_grid, W_grid)``.
    Output shape: ``(batch, stage_channels[-1], H_out, W_out)``.
    """

    def __init__(
        self,
        in_channels: int,
        stage_channels: tuple[int, ...],
        kernel_size: int,
        stride: int,
        padding: int,
        drop_prob: float,
        instance_norm_eps: float,
        activation: type[nn.Module],
        leaky_relu_slope: float,
    ) -> None:
        super().__init__()
        stages: list[nn.Module] = []
        prev_channels = in_channels
        for out_channels in stage_channels:
            stages.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=prev_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=padding,
                    ),
                    nn.Dropout(p=drop_prob),
                    nn.InstanceNorm2d(
                        num_features=out_channels,
                        eps=instance_norm_eps,
                    ),
                    _make_activation(activation, leaky_relu_slope),
                )
            )
            prev_channels = out_channels
        self.stages = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode 2-D spatial maps ``(B, C_in, H, W) -> (B, C_out, H_out, W_out)``."""
        # Sequentially downsample and normalize spatial maps: (B, C_out, H_out, W_out)
        return self.stages(x)
