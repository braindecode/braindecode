# Authors: Zhengqing Miao <mzq@tju.edu.cn>
#          Bruno Aristimunha <b.aristimunha@gmail.com> (braindecode adaptation)
#
# License: MIT
# Adapted from TorchEEG (https://github.com/torcheeg/torcheeg, MIT License)
# and https://github.com/MiaoZhengQing/LMDA-Code.
"""LMDA-Net: Lightweight Multi-Dimensional Attention Network for EEG decoding."""

from __future__ import annotations

import torch
from pydantic import PositiveFloat, PositiveInt
from torch import Tensor, nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
)


class LMDANet(EEGModuleMixin, nn.Module, license="mit"):
    r"""LMDA-Net from Miao et al. (2023) [miao2023lmda]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-warning:`Interpretability`

    :Application: General
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 250 Hz
    :Inputs: n_chans, n_outputs, n_times

    .. versionadded:: 2.2

    Lightweight Multi-Dimensional Attention Network (LMDA-Net) for general
    EEG-based brain-computer interface decoding across motor imagery (ERD/ERS)
    and event-related potential (P300/ERN) paradigms [miao2023lmda]_. It pairs
    a shallow depthwise-separable spatio-temporal convolutional backbone with a
    front-end channel attention tensor product and an intermediate semi-global
    EEG depth attention gate. Adapted from the MIT-licensed TorchEEG
    implementation (``torcheeg/torcheeg@4fbe88bd34``) and verified against the
    authors' reference code (``MiaoZhengQing/LMDA-Code@c54f209``).

    .. rubric:: Architecture Overview

    .. figure:: ../_static/model/lmdanet_arch.png
       :align: center
       :alt: LMDA-Net architecture
       :width: 100%

       LMDA-Net pipeline from a 3-D EEG window through the channel attention
       tensor product, temporal separable convolution, semi-global EEG depth
       attention, spatial separable convolution, temporal average pooling,
       dropout, and linear classification head.

    The network expands raw electrodes into :math:`D` learned channel-attention
    depth planes before temporal filtering so spatial priors inform early
    temporal feature extraction. An EEG depth attention gate then pools
    spatially across electrodes while preserving every time step to reweight
    temporal feature maps locally before spatial collapse and classification.
    With :math:`B` = batch size, :math:`C` = ``n_chans``, :math:`T` =
    ``n_times``, :math:`D` = ``channel_depth``, :math:`F_1` =
    ``n_time_filters``, :math:`K` = ``time_kernel_size``,
    :math:`T' = T - K + 1`, :math:`F_2` = ``n_space_filters``, :math:`P` =
    ``pool_size``, and :math:`T'' = \lfloor T' / P \rfloor`::

        x (B, C, T)
          -> unsqueeze(1)                                  -> (B, 1, C, T)
          -> channel_weight tensor product (einsum)        -> (B, D, C, T)
          -> time_conv (1x1 + BN, DW 1xK + BN, act)        -> (B, F_1, C, T')
          -> depth_attention (mean over C, kx1 conv, gate) -> (B, F_1, C, T')
          -> channel_conv (1x1 + BN, DW Cx1 + BN, act)     -> (B, F_2, 1, T')
          -> avg_pool (1xP) + dropout                      -> (B, F_2, 1, T'')
          -> flatten + final_layer                         -> (B, n_outputs)

    .. rubric:: Macro Components

    - ``LMDANet.channel_weight`` **Channel attention tensor product**
      (Section 2.2.2, Eq. 2).

      *Operations.* Learnable tensor :math:`\mathbf{c} \in \mathbb{R}^{D \times 1 \times C}`
      contracted with the unsqueezed input :math:`\mathbf{x} \in \mathbb{R}^{B \times 1 \times C \times T}`:

      .. math::

          x'_{b,h,c,t} = \sum_{d=1}^{1} x_{b,d,c,t} \, c_{h,d,c}.

      *Role.* Expands raw electrode channels into :math:`D` differently
      weighted spatial views (:math:`D \cdot C` parameters) before temporal
      convolution rather than deferring all spatial weighting until after
      temporal filtering.

    - ``LMDANet.time_conv`` **Temporal separable convolution**
      (Section 2.2.1).

      *Operations.* Bias-free :math:`1 \times 1` pointwise ``Conv2d``
      (:math:`D \to F_1`) + ``BatchNorm2d``, followed by bias-free depthwise
      temporal ``Conv2d`` of kernel :math:`(1, K)` (``groups=F_1``) +
      ``BatchNorm2d`` + ``activation()``.

      *Role.* Mixes the :math:`D` channel-attention planes into :math:`F_1`
      feature maps and extracts per-channel temporal waveforms over :math:`K`
      samples without cross-channel coupling.

    - ``LMDANet.depth_attention`` **EEG depth attention**
      (Section 2.2.3, Eq. 3; ``depthAttention`` in the reference).

      *Operations.* Semi-global spatial mean over the :math:`C` electrodes
      :math:`\mathbf{P} = \operatorname{mean}_c(\mathbf{F}) \in \mathbb{R}^{B \times F_1 \times 1 \times T'}`,
      transpose to :math:`(B, 1, F_1, T')`, local cross-depth ``Conv2d`` with
      kernel :math:`(k, 1)` and padding :math:`(\lfloor k / 2 \rfloor, 0)`,
      ``Softmax`` along the :math:`F_1` filter axis, transpose back, and
      magnitude-preserving Hadamard scaling by :math:`F_1`:

      .. math::

          \mathbf{M}(\mathbf{F}) = \left(
              \operatorname{Softmax}_{f}\!\left(
                  \operatorname{Conv}_{k \times 1}\!\left(
                      \operatorname{mean}_{c}(\mathbf{F})^{\top}
                  \right)
              \right)
          \right)^{\top},
          \qquad
          \tilde{\mathbf{F}} = F_1 \, \mathbf{M}(\mathbf{F}) \odot \mathbf{F}.

      *Role.* Enables time-resolved local interaction across temporal filters
      using only :math:`k + 1` parameters while keeping feature amplitudes at
      their pre-attention order of magnitude.

    - ``LMDANet.channel_conv`` **Spatial separable convolution**
      (Section 2.2.1; ``chanel_conv`` in the reference).

      *Operations.* Bias-free :math:`1 \times 1` pointwise ``Conv2d``
      (:math:`F_1 \to F_2`) + ``BatchNorm2d``, followed by bias-free depthwise
      spatial ``Conv2d`` of kernel :math:`(C, 1)` (``groups=F_2``) +
      ``BatchNorm2d`` + ``activation()``.

      *Role.* Compresses filter depth from :math:`F_1 = 24` to :math:`F_2 = 9`
      and collapses the :math:`C` electrodes into global spatial projections,
      shrinking the downstream linear head to curb overfitting on small per-user
      BCI datasets.

    - ``LMDANet.avg_pool`` and ``LMDANet.dropout`` **Temporal pooling and
      regularization** (``norm`` in the reference).

      *Operations.* Non-overlapping ``AvgPool2d`` of kernel :math:`(1, P)`
      followed by ``Dropout(p=drop_prob)``.

      *Role.* Downsamples the temporal resolution by :math:`P` before
      flattening to reduce parameter count in ``final_layer``.

    - ``LMDANet.final_layer`` **Classification head**
      (``classifier`` in the reference).

      *Operations.* ``Linear(F_2 * T'', n_outputs)`` applied after
      ``Flatten(start_dim=1)``; returns raw logits without an internal softmax.

      *Role.* Maps the flattened spatio-temporal representations to class
      scores.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** unpadded depthwise convolution of width :math:`K`
      (``time_kernel_size=75``, 300 ms at 250 Hz) and non-overlapping temporal
      average pooling of width :math:`P` (``pool_size=5``). Requires
      ``n_times >= time_kernel_size + pool_size - 1``.
    - **Spatial:** front-end channel tensor product across :math:`D` learned
      electrode weight vectors and full-montage :math:`(C, 1)` depthwise
      spatial filters. Electrode count and ordering are fixed at construction;
      ``chs_info`` coordinates are not read.
    - **Spectral:** no explicit filterbank or Fourier transform inside the
      network. In [miao2023lmda]_ (Section 2.3.1), signals are band-pass
      filtered beforehand with a 200-order Blackman window (4--38 Hz plus
      channel normalization and Euclidean alignment for motor imagery; 1--40 Hz
      plus 1 s pre-cue baseline subtraction for P300/ERN).

    .. rubric:: Additional Mechanisms

    - **Equivalence with reference:** ``depth_attention`` averages the
      electrode axis with ``.mean(dim=2, keepdim=True)`` instead of
      ``AdaptiveAvgPool2d((1, T'))`` and temporal pooling uses
      ``AvgPool2d((1, P))`` instead of ``AvgPool3d((1, 1, P))``. Both compute
      the same values (within float64 rounding, ``< 1e-15`` against TorchEEG's
      ``LMDA``) while avoiding dummy forwards in ``__init__`` and keeping
      TorchScript, ``torch.export``, and ONNX graphs free of hardcoded sequence
      widths.
    - **Reference options and initialization:** ``lmda_model.py`` stores an
      unused ``ave_depth=1`` attribute (omitted here, as in TorchEEG) and fixes
      ``avepool=5`` in place of Eq. (1)'s heuristic
      :math:`k_{\mathrm{pooling}} = \max(1, \lfloor f / (10 \max(1, \lfloor N_t / 200 \rfloor)) \rfloor)`,
      which callers can supply via ``pool_size``. All ``channel_weight``,
      ``Conv2d``, and ``Linear`` weights use Xavier uniform initialization with
      zero biases and unit/zero ``BatchNorm2d`` affine parameters, matching the
      corrected ``lmda_model.py`` and TorchEEG (whereas ``model_paper.py``
      re-created an uninitialized depth-attention convolution in ``forward``).
      External post-step ``torch.renorm`` clamping in the authors' training
      loop is not applied inside the module.
    - **Interpretability and weights:** [miao2023lmda]_ (Section 3.3,
      Algorithms 1--2) computes class-specific temporal and spatial maps
      externally by applying Eigen-CAM to ``time_conv`` and ``channel_conv``;
      no CAM helper, ``ch_mask``, or released pretrained checkpoint is part of
      this class.

    Parameters
    ----------
    channel_depth : int, default=9
        Number of channel-attention depth planes :math:`D` (``depth`` in
        TorchEEG and ``lmda_model.py``).
    n_time_filters : int, default=24
        Number of temporal convolutional feature maps :math:`F_1`
        (``hid_channels_1`` in TorchEEG, ``channel_depth1`` in
        ``lmda_model.py``).
    time_kernel_size : int, default=75
        Temporal depthwise kernel length :math:`K` in samples (``kernel`` in
        TorchEEG and ``lmda_model.py``; 300 ms at 250 Hz).
    depth_kernel_size : int, default=7
        Odd kernel size :math:`k` of the cross-depth convolution in
        ``depth_attention`` (``k`` in ``EEGDepthAttention``).
    n_space_filters : int, default=9
        Number of spatial convolutional feature maps :math:`F_2`
        (``hid_channels_2`` in TorchEEG, ``channel_depth2`` in
        ``lmda_model.py``).
    pool_size : int, default=5
        Kernel width and stride :math:`P` of temporal average pooling
        (``pool_size`` in TorchEEG, ``avepool`` in ``lmda_model.py``).
    drop_prob : float, default=0.65
        Dropout probability before flattening (fixed at ``0.65`` inside
        ``norm`` in TorchEEG and ``lmda_model.py``).
    batch_norm_eps : float, default=1e-5
        Numerical stability constant ``eps`` of every ``BatchNorm2d`` layer.
    activation : type[nn.Module], default=nn.GELU
        Activation class applied after the temporal and spatial convolution
        blocks (``nn.GELU`` in TorchEEG and ``lmda_model.py``).

    References
    ----------
    .. [miao2023lmda] Miao, Z., Zhao, M., Zhang, X., & Ming, D. (2023).
        LMDA-Net: A lightweight multi-dimensional attention network for general
        EEG-based brain-computer interfaces and interpretability.
        NeuroImage, 276, 120209.
        https://doi.org/10.1016/j.neuroimage.2023.120209
    """

    _time_axis = "fixed"  # fixed: final_layer.weight depends on n_times
    _channel_axis = "fixed"  # fixed: channel_weight and channel_conv.2.weight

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
        channel_depth: PositiveInt = 9,
        n_time_filters: PositiveInt = 24,
        time_kernel_size: PositiveInt = 75,
        depth_kernel_size: OddInt = 7,
        n_space_filters: PositiveInt = 9,
        pool_size: PositiveInt = 5,
        drop_prob: Probability = 0.65,
        batch_norm_eps: PositiveFloat = 1e-5,
        activation: type[nn.Module] = nn.GELU,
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

        # Shortest window leaving at least one pooled step: (T - K + 1) // P >= 1.
        min_n_times = time_kernel_size + pool_size - 1
        self._min_n_times = min_n_times
        if self.n_times < min_n_times:
            raise ValueError(
                f"n_times ({self.n_times}) must be >= time_kernel_size + pool_size - 1 "
                f"({min_n_times}) so temporal convolution and pooling leave at least "
                f"one time step (time_kernel_size={time_kernel_size}, "
                f"pool_size={pool_size})."
            )

        conv_times = self.n_times - time_kernel_size + 1
        pooled_times = conv_times // pool_size

        self.channel_weight = nn.Parameter(torch.empty(channel_depth, 1, self.n_chans))

        self.time_conv = nn.Sequential(
            nn.Conv2d(
                channel_depth,
                n_time_filters,
                kernel_size=(1, 1),
                bias=False,
            ),
            nn.BatchNorm2d(n_time_filters, eps=batch_norm_eps),
            nn.Conv2d(
                n_time_filters,
                n_time_filters,
                kernel_size=(1, time_kernel_size),
                groups=n_time_filters,
                bias=False,
            ),
            nn.BatchNorm2d(n_time_filters, eps=batch_norm_eps),
            activation(),
        )

        self.depth_attention = _DepthPoolingGate(
            n_filters=n_time_filters,
            kernel_size=depth_kernel_size,
        )

        self.channel_conv = nn.Sequential(
            nn.Conv2d(
                n_time_filters,
                n_space_filters,
                kernel_size=(1, 1),
                bias=False,
            ),
            nn.BatchNorm2d(n_space_filters, eps=batch_norm_eps),
            nn.Conv2d(
                n_space_filters,
                n_space_filters,
                kernel_size=(self.n_chans, 1),
                groups=n_space_filters,
                bias=False,
            ),
            nn.BatchNorm2d(n_space_filters, eps=batch_norm_eps),
            activation(),
        )

        self.avg_pool = nn.AvgPool2d(kernel_size=(1, pool_size))
        self.dropout = nn.Dropout(p=drop_prob)
        self.flatten = nn.Flatten(start_dim=1)
        self.final_layer = nn.Linear(n_space_filters * pooled_times, self.n_outputs)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Xavier-uniform weights, zero biases, and unit/zero BatchNorm2d."""
        nn.init.xavier_uniform_(self.channel_weight)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: Tensor) -> Tensor:
        """Classify a batch of EEG windows.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch_size, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Output logits of shape ``(batch_size, n_outputs)``.
        """
        # Add singleton depth plane for 2-D spatio-temporal convolutions: (B, 1, C, T).
        x = x.unsqueeze(1)
        # Channel attention tensor product across D learned views: (B, D, C, T).
        x = torch.einsum("bdcw,hdc->bhcw", x, self.channel_weight)
        # Pointwise depth mixing and depthwise temporal filtering: (B, F_1, C, T').
        x = self.time_conv(x)
        # Semi-global spatial mean and cross-depth softmax gating: (B, F_1, C, T').
        x = self.depth_attention(x)
        # Pointwise filter compression and depthwise spatial collapse: (B, F_2, 1, T').
        x = self.channel_conv(x)
        # Non-overlapping temporal average pooling: (B, F_2, 1, T'').
        x = self.avg_pool(x)
        # Feature regularization before the linear head: (B, F_2, 1, T'').
        x = self.dropout(x)
        # Flatten spatial-temporal feature maps: (B, F_2 * T'').
        x = self.flatten(x)
        # Project to output logits: (B, n_outputs).
        return self.final_layer(x)


class _DepthPoolingGate(nn.Module):
    """Semi-global EEG depth attention gate from Miao et al. (2023), Eq. (3).

    Unlike :class:`~braindecode.modules.ECA` (which pools both space and time
    and gates with a sigmoid), this module averages only the electrode axis so
    every time step keeps its own cross-depth softmax distribution, then scales
    by ``n_filters`` to preserve feature amplitude.

    Steps:
        1. Mean-pool across the electrode axis: ``(B, F, C, T') -> (B, F, 1, T')``.
        2. Transpose filter and spatial axes: ``(B, F, 1, T') -> (B, 1, F, T')``.
        3. Apply ``(kernel_size, 1)`` convolution with ``(kernel_size // 2, 0)``
           padding and ``Softmax`` along the filter axis ``dim=2``.
        4. Transpose back to ``(B, F, 1, T')`` and return ``attn * F * x``.

    Input shape: ``(batch_size, n_filters, n_chans, conv_times)``.
    Output shape: ``(batch_size, n_filters, n_chans, conv_times)``.
    """

    def __init__(self, n_filters: int, kernel_size: int) -> None:
        super().__init__()
        self.n_filters = n_filters
        # "same" padding along the filter-depth axis for odd kernel_size.
        padding = (kernel_size // 2, 0)
        self.conv = nn.Conv2d(
            1,
            1,
            kernel_size=(kernel_size, 1),
            padding=padding,
            bias=True,
        )
        self.softmax = nn.Softmax(dim=2)

    def forward(self, x: Tensor) -> Tensor:
        # Semi-global average over electrodes while keeping time intact: (B, F, 1, T').
        x_pool = x.mean(dim=2, keepdim=True)
        # Move filter depth into height for local 2-D cross-depth conv: (B, 1, F, T').
        x_transposed = x_pool.transpose(1, 2)
        # Local cross-depth interaction at each time step: (B, 1, F, T').
        attn = self.conv(x_transposed)
        # Normalize depth weights into a probability distribution over F: (B, 1, F, T').
        attn = self.softmax(attn)
        # Restore filter axis and apply F-scaled Hadamard gating: (B, F, C, T').
        attn = attn.transpose(1, 2)
        return attn * self.n_filters * x
