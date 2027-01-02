# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""SACM dilated convolutional neural encoder for sEEG speech decoding."""

from __future__ import annotations

from typing import Annotated

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_n_chans,
)


class SACM(EEGModuleMixin, nn.Module):
    r"""SACM from Wang et al (2026) [wang2026sacm]_.

    :bdg-success:`Convolution`

    :Application: Speech Decoding
    :Modality: iEEG
    :Task: Prediction, Embedding
    :Sampling rate: 200 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/sacm_arch.png
       :align: center
       :alt: SACM Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of the neural sEEG speech encoder from
    **SACM** (*SEEG-Audio Contrastive Matching*) for Mandarin Chinese and
    VocalMind intracranial speech decoding by Wang et al. (*IEEE Transactions
    on Biomedical Engineering*, 2026) [wang2026sacm]_. The encoder maps
    multi-channel sEEG envelopes to dense temporal speech embeddings and adds a
    temporal mean-pooling linear head for supervised classification; the
    training-time HuBERT audio projector and contrastive loss are outside this
    module.

    .. rubric:: Architecture Overview

    ``SACM`` projects the ``n_chans`` intracranial electrodes into a shared
    spatial latent space with three pointwise convolutions, processes the
    resulting sequence through ``n_blocks`` dilated, GLU-gated 1-D
    convolutional stages whose dilation factors cycle periodically as
    :math:`d_{k,1} = 2^{(2k) \bmod P}` and :math:`d_{k,2} = 2^{(2k + 1) \bmod P}`
    (with period :math:`P = \text{dilation\_period}`), projects to
    ``embed_dim`` temporal features, and pools across time before linear
    classification::

        (batch, n_chans, n_times)
          -> channel_proj: Conv1d(1) -> Dropout(drop_prob) -> Conv1d(1) -> Conv1d(1)
               -> (batch, spatial_dim, n_times)
          -> stem_stage (k=0): Conv1d(d=1)+BN+act -> Conv1d(d=2)+BN+act -> Conv1d(2H)+GLU
               -> (batch, hidden_dim, n_times)
          -> dilated_stages (k=1..n_blocks-1):
               [Conv1d(d1)+BN+act -> Conv1d(d2)+BN -> +skip -> act -> Conv1d(2H)+GLU]
               -> (batch, hidden_dim, n_times)
          -> output_proj: Conv1d(1, 2H) -> act -> Conv1d(1, embed_dim)
               -> (batch, embed_dim, n_times)   [returned as "features" when return_features=True]
          -> temporal mean pool -> (batch, embed_dim)
          -> final_layer (Linear) -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``SACM.channel_proj`` **(Pointwise Spatial Projection Stem)**

      - *Operations:* Three ``kernel_size=1`` :class:`torch.nn.Conv1d` layers
        mapping ``n_chans -> spatial_dim -> spatial_dim -> spatial_dim`` with
        :class:`torch.nn.Dropout` (``drop_prob``) applied after the first
        projection (``init_layer`` in the reference).
      - *Role:* Mixes subject-specific sEEG electrode channels at each time step
        into a fixed-width spatial latent representation while regularizing
        electrode co-adaptation.

    - ``SACM.stem_stage`` **(Initial Non-Residual Dilated Gated Stage)**

      - *Operations:* Two ``"same"``-padded dilated temporal convolutions
        (``d1 = 2**(0 % dilation_period)``, ``d2 = 2**(1 % dilation_period)``),
        each followed by :class:`torch.nn.BatchNorm1d` and ``activation``, then
        a temporal convolution doubling channels to ``2 * hidden_dim`` followed
        by :class:`torch.nn.GLU` along the channel axis (``conv_block_1`` in
        the reference).
      - *Role:* Transitions from ``spatial_dim`` to ``hidden_dim`` and begins
        multi-scale temporal context aggregation.

    - ``SACM.dilated_stages`` **(Periodic Dilated Skip + GLU Backbone)**

      - *Operations:* ``n_blocks - 1`` sequential :class:`_DilatedGatedStage`
        modules (``conv_block_2`` .. ``conv_block_5`` in the reference). Stage
        ``k`` uses dilations :math:`d_{k,1} = 2^{(2k) \bmod P}` and
        :math:`d_{k,2} = 2^{(2k+1) \bmod P}` (for ``P=5``: ``(4, 8)``,
        ``(16, 1)``, ``(2, 4)``, ``(8, 16)``), a residual skip sum before the
        second activation, and a ``Conv1d(hidden_dim, 2 * hidden_dim) + GLU``
        gating layer.
      - *Role:* Expands the temporal receptive field across syllable and word
        durations without downsampling the time axis.

    - ``SACM.output_proj`` **(Dense Speech Embedding Projector)**

      - *Operations:* Pointwise ``Conv1d(hidden_dim, 2 * hidden_dim, 1)``,
        ``activation``, and ``Conv1d(2 * hidden_dim, embed_dim, 1)``
        (``output_block`` in the reference).
      - *Role:* Maps hidden neural trajectories to frame-wise ``embed_dim``
        representations aligned with self-supervised audio features (e.g.,
        768-D HuBERT layer-8 embeddings).

    - ``SACM.final_layer`` **(Temporal-Mean Classification Head)**

      - *Operations:* Global temporal mean pooling across ``n_times`` followed
        by :class:`torch.nn.Linear` from ``embed_dim`` to ``n_outputs``.
      - *Role:* Produces segment-level speech class logits for supervised
        decoding while preserving length-agnostic ``_time_axis = "free"``.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Same-padded 1-D convolutions with a periodic exponential
      dilation schedule preserve temporal resolution while spanning local
      phoneme transitions and multi-hundred-millisecond syllable envelopes
      (200 Hz high-gamma sEEG envelopes in [wang2026sacm]_).
    - **Spatial:** Three stacked ``1x1`` channel convolutions mix all
      ``n_chans`` intracranial contacts at every time point without assuming a
      fixed scalp montage.
    - **Spectral:** The reference preprocessing extracts 70--170 Hz high-gamma
      envelopes at 200 Hz; within the network, stacked multi-dilation temporal
      kernels and GLU gates act as learned temporal modulation filters.

    .. rubric:: Additional Mechanisms

    - **Dense contrastive features and pooled embeddings:** Calling
      ``model(x, return_features=True)`` returns
      ``{"features": encoded, "embedding": encoded.mean(-1), "cls_token": None}``
      where ``encoded`` has shape ``(batch, embed_dim, n_times)``, matching the
      reference sEEG encoder output directly (the reference audio projector
      ``Audio_Proj`` and CLIP/MSE training losses are not part of this class).
    - **1-D equivalence to the reference 2-D layout:** The reference wraps
      inputs as ``(batch, n_chans, 1, n_times)`` with ``(1, k)`` 2-D
      convolutions and ``BatchNorm2d``; this implementation uses mathematically
      equivalent 1-D convolutions and ``BatchNorm1d`` directly on
      ``(batch, n_chans, n_times)``.
    - **Batch-size-1 training safety and initialization:** ``forward`` uses
      ``_disable_batch_norm_training_if_batch_size_one`` for BatchNorm layers
      during single-sample training, and ``_init_parameters`` applies Xavier
      normal weight initialization with zero biases to convolutions and linear
      layers and unit-scale / zero-shift initialization to BatchNorm layers.

    Parameters
    ----------
    spatial_dim : int, default=270
        Channel width of the three pointwise spatial projection layers
        (``270`` in ``init_layer`` of [wang2026sacm]_).
    hidden_dim : int, default=320
        Hidden channel width of all dilated convolutional and GLU-gated stages
        (``320`` in [wang2026sacm]_).
    embed_dim : int, default=768
        Output feature width of ``output_proj`` (``out_channels`` in the
        reference; ``768`` for HuBERT-8 audio alignment, ``120`` for Mel,
        ``1024`` for XLSR).
    n_blocks : int, default=5
        Total number of dilated GLU stages: 1 initial non-residual stem stage
        plus ``n_blocks - 1`` residual dilated stages (``5`` in
        [wang2026sacm]_).
    kernel_size : int, default=3
        Odd temporal convolution kernel size used across all dilated and GLU
        convolutions (``(1, 3)`` in the reference).
    dilation_period : int, default=5
        Modular exponent period :math:`P` for the dilation schedule
        :math:`2^{(2k) \bmod P}` and :math:`2^{(2k+1) \bmod P}` (``5`` in
        ``Residual`` of the reference).
    drop_prob : float, default=0.5
        Dropout probability after the first spatial ``1x1`` convolution
        (``p=0.5`` in ``init_layer`` of the reference).
    bn_eps : float, default=1e-5
        Numerical epsilon for :class:`torch.nn.BatchNorm1d`.
    bn_momentum : float, default=0.1
        Running-statistics momentum for :class:`torch.nn.BatchNorm1d`.
    activation : type[nn.Module], default=nn.GELU
        Activation class used after BatchNorm layers, residual sums, and the
        first pointwise output projection (``nn.GELU`` in the reference).

    References
    ----------
    .. [wang2026sacm] Wang, H., Jia, Z., Shen, Y., Wang, Z., Li, S., Tang, Z.,
       Shu, K., Hu, F., & Wu, D. (2026). SACM: SEEG-Audio Contrastive Matching
       for Chinese Speech Decoding. IEEE Transactions on Biomedical
       Engineering. https://doi.org/10.1109/TBME.2026.3678858
    """

    _time_axis = "free"
    _channel_axis = "fixed"
    _feature_axis = 1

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
        spatial_dim: PositiveInt = 270,
        hidden_dim: PositiveInt = 320,
        embed_dim: PositiveInt = 768,
        n_blocks: PositiveInt = 5,
        kernel_size: OddInt = 3,
        dilation_period: PositiveInt = 5,
        drop_prob: Probability = 0.5,
        bn_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        bn_momentum: Probability = 0.1,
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

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )

        self.spatial_dim = int(spatial_dim)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.n_blocks = int(n_blocks)
        self.kernel_size = int(kernel_size)
        self.dilation_period = int(dilation_period)
        self.drop_prob = float(drop_prob)
        self.bn_eps = float(bn_eps)
        self.bn_momentum = float(bn_momentum)
        self.activation = activation
        self._min_n_times = 1

        self.channel_proj = nn.Sequential(
            nn.Conv1d(self.n_chans, self.spatial_dim, kernel_size=1),
            nn.Dropout(p=self.drop_prob),
            nn.Conv1d(self.spatial_dim, self.spatial_dim, kernel_size=1),
            nn.Conv1d(self.spatial_dim, self.spatial_dim, kernel_size=1),
        )

        # Stage k=0 (non-residual stem): dilations 2^(0 mod P) and 2^(1 mod P)
        stem_d1 = 1 << (0 % self.dilation_period)
        stem_d2 = 1 << (1 % self.dilation_period)
        half_k = (self.kernel_size - 1) // 2
        self.stem_stage = nn.Sequential(
            nn.Conv1d(
                self.spatial_dim,
                self.hidden_dim,
                kernel_size=self.kernel_size,
                padding=stem_d1 * half_k,
                dilation=stem_d1,
            ),
            nn.BatchNorm1d(self.hidden_dim, eps=self.bn_eps, momentum=self.bn_momentum),
            self.activation(),
            nn.Conv1d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=self.kernel_size,
                padding=stem_d2 * half_k,
                dilation=stem_d2,
            ),
            nn.BatchNorm1d(self.hidden_dim, eps=self.bn_eps, momentum=self.bn_momentum),
            self.activation(),
            nn.Conv1d(
                self.hidden_dim,
                2 * self.hidden_dim,
                kernel_size=self.kernel_size,
                padding=half_k,
            ),
            nn.GLU(dim=1),
        )

        self.dilated_stages = nn.ModuleList(
            [
                _DilatedGatedStage(
                    hidden_dim=self.hidden_dim,
                    kernel_size=self.kernel_size,
                    dilation_1=1 << ((2 * stage_idx) % self.dilation_period),
                    dilation_2=1 << ((2 * stage_idx + 1) % self.dilation_period),
                    bn_eps=self.bn_eps,
                    bn_momentum=self.bn_momentum,
                    activation=self.activation,
                )
                for stage_idx in range(1, self.n_blocks)
            ]
        )

        self.output_proj = nn.Sequential(
            nn.Conv1d(self.hidden_dim, 2 * self.hidden_dim, kernel_size=1),
            self.activation(),
            nn.Conv1d(2 * self.hidden_dim, self.embed_dim, kernel_size=1),
        )
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Apply Xavier normal weights to conv/linear layers and unit/zero BN."""
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode sEEG speech windows and classify segments with ``SACM``.

        Parameters
        ----------
        x : torch.Tensor
            Input sEEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": encoded, "cls_token": None}``
            where ``encoded`` has shape ``(batch, embed_dim, n_times)`` (and
            ``EEGModuleMixin`` adds the temporally pooled ``"embedding"``).

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits ``(batch, n_outputs)``, or the dense encoder feature
            dictionary when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError("SACM expects 3-D input (batch, n_chans, n_times).")
        check_n_chans(x, self.n_chans, "SACM")

        # Pointwise 3-layer spatial projection with dropout: (batch, spatial_dim, n_times)
        h = self.channel_proj(x)
        # Initial non-residual dilated + GLU stage: (batch, hidden_dim, n_times)
        h = self.stem_stage(h)
        # Periodic dilated skip + GLU stages: (batch, hidden_dim, n_times)
        for stage in self.dilated_stages:
            h = stage(h)
        # Pointwise temporal feature projection: (batch, embed_dim, n_times)
        encoded = self.output_proj(h)
        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": encoded,
                "cls_token": None,
            }
            return out
        # Global temporal mean pooling and linear readout: (batch, n_outputs)
        return self.final_layer(encoded.mean(dim=-1))


class _DilatedGatedStage(nn.Module):
    """One periodic dilated skip convolution unit followed by a GLU gate.

    Steps: ``Conv1d(H, H, k, d1) -> BatchNorm1d -> activation`` ->
    ``Conv1d(H, H, k, d2) -> BatchNorm1d`` -> skip sum ``x + h`` ->
    ``activation`` -> ``Conv1d(H, 2H, k) -> GLU(dim=1)``.
    Input shape: ``(batch, hidden_dim, n_times)``.
    Output shape: ``(batch, hidden_dim, n_times)``.
    """

    def __init__(
        self,
        hidden_dim: int,
        kernel_size: int,
        dilation_1: int,
        dilation_2: int,
        bn_eps: float,
        bn_momentum: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        half_k = (kernel_size - 1) // 2
        self.branch_1 = nn.Sequential(
            nn.Conv1d(
                hidden_dim,
                hidden_dim,
                kernel_size=kernel_size,
                padding=dilation_1 * half_k,
                dilation=dilation_1,
            ),
            nn.BatchNorm1d(hidden_dim, eps=bn_eps, momentum=bn_momentum),
            activation(),
        )
        self.branch_2 = nn.Sequential(
            nn.Conv1d(
                hidden_dim,
                hidden_dim,
                kernel_size=kernel_size,
                padding=dilation_2 * half_k,
                dilation=dilation_2,
            ),
            nn.BatchNorm1d(hidden_dim, eps=bn_eps, momentum=bn_momentum),
        )
        self.post_act = activation()
        self.gated_conv = nn.Sequential(
            nn.Conv1d(
                hidden_dim,
                2 * hidden_dim,
                kernel_size=kernel_size,
                padding=half_k,
            ),
            nn.GLU(dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # First dilated temporal convolution + BN + activation: (batch, hidden_dim, n_times)
        h = self.branch_1(x)
        # Second dilated temporal convolution + BN: (batch, hidden_dim, n_times)
        h = self.branch_2(h)
        # Residual skip addition and activation: (batch, hidden_dim, n_times)
        h = self.post_act(x + h)
        # Gated temporal convolution halving channels via GLU: (batch, hidden_dim, n_times)
        return self.gated_conv(h)
