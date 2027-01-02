# Authors: Wei Tao and the ADFCNN authors (original paper)
#          Braindecode developers (independent implementation)
#
# License: BSD-3-Clause

from __future__ import annotations

from typing import Literal

import torch
from pydantic import PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import scaled_dot_product_attention
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_bounds,
)
from braindecode.modules import Conv2dWithConstraint, SafeLog, Square


class ADFCNN(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""ADFCNN from Tao et al. (2024) [tao2024adfcnn]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    :Application: Motor Imagery
    :Modality: EEG
    :Task: Classification
    :Sampling rate: 250 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. figure:: ../_static/model/adfcnn_arch.png
       :align: center
       :alt: ADFCNN architecture
       :width: 100%

       Dual-scale temporal and spatial convolutional branches fused by
       L2-normalized channel self-attention, followed by a linear classifier.

    .. versionadded:: 2.2

    ADFCNN (Attention-Based Dual-Scale Fusion Convolutional Neural Network) is
    an end-to-end convolutional and channel-attention architecture developed
    for motor-imagery EEG decoding on BCI Competition IV 2a, 2b, and OpenBMI
    [tao2024adfcnn]_. This implementation follows the paper and the authors'
    PyTorch reference repository (``UM-Tao/ADFCNN-MI@b4796ca``).

    .. rubric:: Architecture Overview

    Two parallel convolutional streams extract complementary temporal-spatial
    representations from the input EEG window at large and small temporal
    scales, concatenate their pooled sequences along the time axis, fuse
    cross-branch filter channels through L2-normalized channel self-attention,
    and classify the flattened representation. For batch size :math:`B`,
    :math:`C` EEG channels, :math:`T` time samples, :math:`F_1` temporal
    filters, :math:`F_2 = F_1 D` spatial filters, and pooled lengths
    :math:`W_1 = \lfloor (T - P_1) / S_1 \rfloor + 1`,
    :math:`W_2 = \lfloor (T - P_2) / S_2 \rfloor + 1`, and
    :math:`W = W_1 + W_2`:

    .. code-block:: text

        x                                              (B, C, T)
        -> unsqueeze(1)                                (B, 1, C, T)
        -> Branch 1: spectral_1 -> spatial_1           (B, F_2, 1, W_1)
        -> Branch 2: spectral_2 -> spatial_2           (B, F_2, 1, W_2)
        -> cat along time -> tokens                    (B, W, F_2)
        -> L2-normalized channel self-attention + drop (B, F_2, 1, W)
        -> flatten -> final_layer                      (B, n_outputs)

    On the paper's 3 s window at 250 Hz (``n_times=750``) with defaults
    ``F_1 = 8, D = 1``, the two branches produce ``W_1 = 23`` and ``W_2 = 28``
    temporal tokens (``W = 51``, ``408`` flattened features).

    .. rubric:: Macro Components

    - ``ADFCNN.spectral_1``, ``ADFCNN.spectral_2`` **Dual-scale temporal
      convolutions**

      *Operations.* Max-norm-constrained 2D temporal convolutions
      (:class:`~braindecode.modules.Conv2dWithConstraint`, ``padding="same"``)
      of lengths ``kernel_1`` (125 samples, 0.5 s at 250 Hz) and ``kernel_2``
      (30 samples, 0.12 s at 250 Hz), each followed by
      :class:`torch.nn.BatchNorm2d`.

      *Role.* Capture low-frequency / broad temporal dynamics in branch 1 and
      finer higher-frequency temporal structure in branch 2.

    - ``ADFCNN.spatial_1`` **Separable spatial-temporal branch**

      *Operations.* Depthwise spatial :class:`~braindecode.modules.Conv2dWithConstraint`
      of kernel ``(C, 1)`` (``groups=F_1``, ``bias=False``), batch
      normalization, ``activation`` (ELU), dropout, pointwise ``(1, 1)``
      constrained convolution, batch normalization, ``activation``, temporal
      pooling ``(1, pool_size_1)`` with stride ``pool_stride_1`` (32, 32), and
      dropout.

      *Role.* Learns frequency-specific spatial topographies and mixes them
      linearly before non-overlapping temporal downsampling.

    - ``ADFCNN.spatial_2`` **Log-power spatial branch**

      *Operations.* Full spatial :class:`~braindecode.modules.Conv2dWithConstraint`
      of kernel ``(C, 1)``, batch normalization, element-wise squaring
      (:class:`~braindecode.modules.Square`), overlapping temporal pooling
      ``(1, pool_size_2)`` with stride ``pool_stride_2`` (75, 25), clamped
      logarithm (:class:`~braindecode.modules.SafeLog`), and dropout:

      .. math::

          z_2 = \log\!\left(\max\!\left(
              \operatorname{Pool}_{P_2, S_2}\!\left(\operatorname{BN}(W_{\mathrm{sp},2} * x_2)^2\right),
              \epsilon_{\log}
          \right)\right).

      *Role.* Extracts FBCSP/ShallowConvNet-style band-power envelope features
      from the small-scale temporal stream.

    - ``ADFCNN.w_q``, ``ADFCNN.w_k``, ``ADFCNN.w_v``, ``ADFCNN.drop``
      **Dual-scale channel self-attention**

      *Operations.* Projects the concatenated token matrix
      :math:`X \in \mathbb{R}^{B \times W \times F_2}` along the filter-channel
      axis, transposes to :math:`Q, K, V \in \mathbb{R}^{B \times F_2 \times W}`,
      L2-normalizes :math:`Q` and :math:`K` along the temporal dimension
      :math:`W`, and applies scaled dot-product attention across the
      :math:`F_2` channels:

      .. math::

          \hat{Q} = \frac{Q}{\max(\lVert Q \rVert_2, \epsilon_{\mathrm{norm}})},
          \quad
          \hat{K} = \frac{K}{\max(\lVert K \rVert_2, \epsilon_{\mathrm{norm}})},
          \quad
          A = \operatorname{softmax}\!\left(\frac{\hat{Q}\hat{K}^\top}{\sqrt{W}}\right)
          \in \mathbb{R}^{B \times F_2 \times F_2},

      followed by ``reshape(B, W, F_2)`` on :math:`A V`, residual dropout
      addition :math:`X + \operatorname{Dropout}(\operatorname{reshape}(A V))`,
      permutation back to ``(B, F_2, 1, W)``, and readout dropout.

      *Role.* Reweights and fuses filter channels using their joint response
      profile across both temporal scales.

    - ``ADFCNN.final_layer`` **Linear classification head**

      *Operations.* :class:`torch.nn.Linear` mapping the flattened
      ``F_2 * W`` features to ``n_outputs`` logits.

      *Role.* Produces per-window class logits without an internal softmax.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Two parallel ``padding="same"`` kernels (125 and 30
      samples) paired with distinct pooling resolutions (non-overlapping 32/32
      and overlapping 75/25) yield :math:`W = W_1 + W_2` dual-scale tokens.
    - **Spatial:** Branch 1 uses depthwise separable spatial filtering
      (one spatial filter per temporal band when ``D = 1``), whereas branch 2
      uses a full spatial convolution across all :math:`C` electrodes.
    - **Spectral:** Branch 2 explicitly computes log-band-power features via
      ``Square -> Pool -> SafeLog``, complementing branch 1's ELU waveform
      activations.

    .. rubric:: Additional Mechanisms

    - **Input requirements:** ``n_times`` is fixed at construction and must be
      at least ``max(pool_size_1, pool_size_2)`` (75 samples by default). The
      reference pipeline evaluates 3 s windows at 250 Hz (``n_times=750``)
      after 0--40 Hz FIR filtering and exponential moving standardization.
    - **Equivalence with the reference implementation:**
      (1) The reference passes ``F2`` as ``in_channels`` to both spatial
      convolutions, assuming ``D = 1``; here ``in_channels = n_filters_time``
      and ``out_channels = n_filters_time * depth_multiplier`` (``groups =
      n_filters_time`` in ``spatial_1``), which is identical at ``D = 1`` and
      generalizes cleanly to ``depth_multiplier > 1``.
      (2) Line 84 of the reference ``ADFCNN.py`` applies ``.reshape(B, W, F_2)``
      (row-major view) rather than ``.transpose(1, 2)`` to the ``(B, F_2, W)``
      product :math:`A V`; this implementation preserves that exact operation.
      (3) The reference ``classifier`` applies ``Conv2d(F_2, n_outputs, (1, W))``
      followed by ``LogSoftmax``; ``flatten`` + ``Linear(F_2 * W, n_outputs)``
      computes identical pre-softmax logits while satisfying Braindecode's raw-logit
      contract. Unused reference arguments (``P1``, ``P2``,
      ``layer_scale_init_value``, ``nums``) are omitted.
    - **No channel masking:** Fixed ``(C, 1)`` spatial kernels require the
      exact ``n_chans`` electrodes seen at construction; ``ch_mask`` is not
      accepted.

    Parameters
    ----------
    n_filters_time : int, default=8
        Number of temporal convolutional filters :math:`F_1` in each spectral
        branch (``F1`` in the reference).
    depth_multiplier : int, default=1
        Spatial filter multiplier :math:`D` setting ``F_2 = n_filters_time *
        depth_multiplier`` (``D`` in the reference).
    kernel_1 : int, default=125
        Temporal kernel length in samples of the large-scale convolution
        ``spectral_1`` (0.5 s at 250 Hz).
    kernel_2 : int, default=30
        Temporal kernel length in samples of the small-scale convolution
        ``spectral_2`` (0.12 s at 250 Hz).
    pool_size_1 : int, default=32
        Temporal pooling kernel length in ``spatial_1``.
    pool_stride_1 : int, default=32
        Temporal pooling stride in ``spatial_1``.
    pool_size_2 : int, default=75
        Temporal pooling kernel length in ``spatial_2`` (0.3 s at 250 Hz).
    pool_stride_2 : int, default=25
        Temporal pooling stride in ``spatial_2`` (0.1 s at 250 Hz).
    pool_mode : {"mean", "max"}, default="mean"
        Pooling operator used in both spatial branches (``pool_mode`` in the
        reference).
    max_norm : float, default=2.0
        Maximum L2 norm enforced on each output filter of the five constrained
        2D convolutions.
    log_eps : float, default=1e-6
        Lower clamp floor :math:`\epsilon_{\log}` passed to
        :class:`~braindecode.modules.SafeLog` in ``spatial_2`` (``eps`` of
        ``ActLog`` in the reference).
    norm_eps : float, default=1e-12
        Denominator floor :math:`\epsilon_{\mathrm{norm}}` used when
        L2-normalizing ``q`` and ``k`` in channel self-attention.
    drop_prob : float, default=0.25
        Dropout probability used inside ``spatial_1``, ``spatial_2``, the
        attention residual path, and before ``final_layer`` (``drop_out`` in
        the reference).
    activation : type[nn.Module], default=nn.ELU
        Activation class instantiated twice inside ``spatial_1``.

    References
    ----------
    .. [tao2024adfcnn] Tao, W., Wang, Z., Wong, C. M., Jia, Z., Li, C.,
       Chen, X., Chen, C. L. P., & Wan, F. (2024). ADFCNN: Attention-based
       dual-scale fusion convolutional neural network for motor imagery
       brain-computer interface. IEEE Transactions on Neural Systems and
       Rehabilitation Engineering, 32, 154-165.
       https://doi.org/10.1109/TNSRE.2023.3342331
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
        n_filters_time: PositiveInt = 8,
        depth_multiplier: PositiveInt = 1,
        kernel_1: PositiveInt = 125,
        kernel_2: PositiveInt = 30,
        pool_size_1: PositiveInt = 32,
        pool_stride_1: PositiveInt = 32,
        pool_size_2: PositiveInt = 75,
        pool_stride_2: PositiveInt = 25,
        pool_mode: Literal["mean", "max"] = "mean",
        max_norm: PositiveFloat = 2.0,
        log_eps: PositiveFloat = 1e-6,
        norm_eps: PositiveFloat = 1e-12,
        drop_prob: Probability = 0.25,
        activation: type[nn.Module] = nn.ELU,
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

        check_bounds(pool_size_1=pool_size_1, n_times=self.n_times)
        check_bounds(pool_size_2=pool_size_2, n_times=self.n_times)

        self.n_filters_time = n_filters_time
        self.depth_multiplier = depth_multiplier
        self.kernel_1 = kernel_1
        self.kernel_2 = kernel_2
        self.pool_size_1 = pool_size_1
        self.pool_stride_1 = pool_stride_1
        self.pool_size_2 = pool_size_2
        self.pool_stride_2 = pool_stride_2
        self.pool_mode = pool_mode
        self.max_norm = max_norm
        self.log_eps = log_eps
        self.norm_eps = norm_eps
        self.drop_prob = drop_prob
        self.activation = activation

        f1 = n_filters_time
        f2 = f1 * depth_multiplier
        pooling_cls = nn.AvgPool2d if pool_mode == "mean" else nn.MaxPool2d

        # Closed-form pooled temporal token counts for each branch (padding=0, dilation=1).
        w_1 = (self.n_times - pool_size_1) // pool_stride_1 + 1
        w_2 = (self.n_times - pool_size_2) // pool_stride_2 + 1
        w_total = w_1 + w_2

        # Large-scale and small-scale temporal convolutions preserving n_times.
        self.spectral_1 = nn.Sequential(
            Conv2dWithConstraint(
                1,
                f1,
                kernel_size=(1, kernel_1),
                padding="same",
                max_norm=max_norm,
            ),
            nn.BatchNorm2d(f1),
        )
        self.spectral_2 = nn.Sequential(
            Conv2dWithConstraint(
                1,
                f1,
                kernel_size=(1, kernel_2),
                padding="same",
                max_norm=max_norm,
            ),
            nn.BatchNorm2d(f1),
        )

        # Branch 1: depthwise spatial + pointwise conv + activation + temporal pooling.
        self.spatial_1 = nn.Sequential(
            Conv2dWithConstraint(
                f1,
                f2,
                kernel_size=(self.n_chans, 1),
                padding=0,
                groups=f1,
                bias=False,
                max_norm=max_norm,
            ),
            nn.BatchNorm2d(f2),
            activation(),
            nn.Dropout(drop_prob),
            Conv2dWithConstraint(
                f2,
                f2,
                kernel_size=(1, 1),
                padding="valid",
                max_norm=max_norm,
            ),
            nn.BatchNorm2d(f2),
            activation(),
            pooling_cls((1, pool_size_1), stride=(1, pool_stride_1)),
            nn.Dropout(drop_prob),
        )

        # Branch 2: full spatial conv + Square -> Pool -> SafeLog log-power envelope.
        self.spatial_2 = nn.Sequential(
            Conv2dWithConstraint(
                f1,
                f2,
                kernel_size=(self.n_chans, 1),
                padding="valid",
                max_norm=max_norm,
            ),
            nn.BatchNorm2d(f2),
            Square(),
            pooling_cls((1, pool_size_2), stride=(1, pool_stride_2)),
            SafeLog(epsilon=log_eps),
            nn.Dropout(drop_prob),
        )

        # Channel self-attention projections and linear classification head.
        self.w_q = nn.Linear(f2, f2)
        self.w_k = nn.Linear(f2, f2)
        self.w_v = nn.Linear(f2, f2)
        self.drop = nn.Dropout(drop_prob)
        self.flatten = nn.Flatten(start_dim=1)
        self.final_layer = nn.Linear(f2 * w_total, self.n_outputs)

    def _fuse_attention(self, x_fused: torch.Tensor) -> torch.Tensor:
        batch_size, n_filters, height, w_total = x_fused.shape

        # Arrange as temporal tokens with filter channels last -> tokens: (batch, w_total, f2)
        tokens = x_fused.reshape(batch_size, n_filters, height * w_total).permute(
            0, 2, 1
        )
        _, n_tokens, n_channels = tokens.shape

        # Project queries, keys, values and transpose for channel attention -> q, k, v: (batch, f2, w_total)
        q = self.w_q(tokens).permute(0, 2, 1)
        k = self.w_k(tokens).permute(0, 2, 1)
        v = self.w_v(tokens).permute(0, 2, 1)

        # L2-normalize queries and keys along the temporal token axis -> q, k: (batch, f2, w_total)
        q = torch.nn.functional.normalize(q, dim=-1, eps=self.norm_eps)
        k = torch.nn.functional.normalize(k, dim=-1, eps=self.norm_eps)

        # Channel-wise attention (f2 x f2) with reference row-major reshape -> attn_out: (batch, w_total, f2)
        attn_out = scaled_dot_product_attention(q, k, v, exact=True).reshape(
            batch_size, n_tokens, n_channels
        )

        # Residual dropout addition and restore 4D feature map -> x_out: (batch, f2, 1, w_total)
        tokens = tokens + self.drop(attn_out)
        x_out = tokens.reshape(batch_size, height, w_total, n_filters).permute(
            0, 3, 1, 2
        )
        return self.drop(x_out)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Insert singleton input-filter dimension -> x: (batch, 1, n_chans, n_times)
        x = x.unsqueeze(1)

        # Dual-scale temporal convolutions -> x_1, x_2: (batch, f1, n_chans, n_times)
        x_1 = self.spectral_1(x)
        x_2 = self.spectral_2(x)

        # Spatial filtering and temporal pooling -> (batch, f2, 1, w_1) and (batch, f2, 1, w_2)
        x_filter_1 = self.spatial_1(x_1)
        x_filter_2 = self.spatial_2(x_2)

        # Concatenate dual-scale pooled sequences along time -> x_fused: (batch, f2, 1, w_total)
        x_fused = torch.cat((x_filter_1, x_filter_2), dim=3)

        # Fuse dual-scale filter channels via L2-normalized channel attention -> x_out: (batch, f2, 1, w_total)
        x_out = self._fuse_attention(x_fused)

        # Flatten filter-time features and compute class logits -> out: (batch, n_outputs)
        features = self.flatten(x_out)
        return self.final_layer(features)
