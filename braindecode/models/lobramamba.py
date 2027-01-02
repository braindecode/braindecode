# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: Apache-2.0
# Adapted from https://github.com/wzhlearning/LoBrAFrame (Apache-2.0); selective
# state-space layer rewritten in PyTorch after https://github.com/state-spaces/mamba
# (Apache-2.0).
"""LoBrAMamba: Unified fNIRS Classification Framework with Selective State Spaces."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt
from torch import nn

from braindecode.functional import check_n_chans
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_bounds,
    check_divisible,
    fnirs_channel_order,
    fnirs_split_hbo_hbr,
)
from braindecode.modules import DepthwiseConv2d


class LoBrAMamba(EEGModuleMixin, nn.Module, license="apache-2.0"):
    r"""LoBrAMamba from Wang and Du (2026) [wang2026lobramamba]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent`

    :Application: General
    :Modality: fNIRS
    :Task: Prediction
    :Sampling rate: 10 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``LoBrAMamba(n_chans=72, n_outputs=2, n_times=30)``

    .. figure:: ../_static/model/lobramamba_arch.png
       :align: center
       :alt: LoBrAMamba architecture
       :width: 640px

       ``fig/LoBrAFrame_and_LoBrAMamba.png`` of ``wzhlearning/LoBrAFrame``
       (``9f03bdd``, Apache-2.0).

    .. versionadded:: 2.2

    LoBrAMamba [wang2026lobramamba]_ instantiates the Local Brain Activation
    Framework (*LoBrAFrame*) for functional near-infrared spectroscopy (fNIRS)
    classification with a selective state-space (Mamba [gu2023mamba]_)
    hypersignal learner alongside an fNIRSNet-style [wang2023fnirsnet]_ shared
    branch.

    .. rubric:: Architecture Overview

    With :math:`C` = ``n_optodes`` source-detector pairs (:math:`2C` input
    HbO/HbR channels when ``compute_hypersignals=True``, or :math:`4C`
    precomputed ``[HbO, HbR, HbT, HbD]`` channels when
    ``compute_hypersignals=False``), :math:`S` = ``n_times`` samples,
    :math:`D` = ``embed_dim`` filters, and :math:`N` = ``n_layers`` Mamba
    blocks::

        x                                         (batch, n_chans, S)
        -> hemoglobin hypersignals [HbO, HbR, HbT, HbD]
                                                  (batch, 4, C, S)
        -> sba (shared Conv 1xS)                  x_shared: (batch, D, 4C, 1)
           -> per-group IN, Conv 1x1, Dropout2d   x_hyper:  (batch, 4C, D)
        -> shared_branch (fNIRSNet-style DWSConv) x_branch: (batch, D)
        -> hl (N x [Mamba, Dropout1d, +, LN], mean over D)
                                                  x_hl:     (batch, 4C)
        -> cat([x_hl, x_branch])                  (batch, 4C + D)
        -> final_layer                            (batch, n_outputs)

    .. rubric:: Macro Components

    - ``LoBrAMamba.sba`` **(Shared Brain Activation — SBA)**

      - *Operations:* Applies one weight-shared full-window convolution
        ``Conv2d(1, embed_dim, (1, n_times))`` independently to each of the
        four hemoglobin groups (HbO, HbR, HbT, HbD) to form ``x_shared`` of
        shape ``(batch, embed_dim, 4 * n_optodes, 1)``. Each group is then
        normalized independently with :class:`torch.nn.InstanceNorm2d`,
        reassembled along the optode axis, mixed by a :math:`1 \times 1`
        convolution with ``Dropout2d(sba_drop_prob)``, and transposed into
        ``4 * n_optodes`` hypersignal tokens of width ``embed_dim``.
      - *Role:* Captures local hemodynamic activation patterns using shared
        temporal filters across all four hemoglobin representations while
        preserving group-specific normalization statistics.

    - ``LoBrAMamba.shared_branch`` **(Shared Branch)**

      - *Operations:* Applies ``BatchNorm2d -> branch_activation -> DWSConv``
        (:class:`~braindecode.modules.DepthwiseConv2d` with kernel
        ``(4 * n_optodes, 1)`` followed by pointwise ``Conv2d(1, 1)``)
        ``-> BatchNorm2d -> branch_activation -> flatten`` to ``x_shared``,
        yielding ``(batch, embed_dim)``.
      - *Role:* Provides the compact global spatial readout of
        :class:`~braindecode.models.FNIRSNet` [wang2023fnirsnet]_ directly
        from the unnormalized shared activation maps.

    - ``LoBrAMamba.hl`` **(Mamba-Based Hypersignal Learning — HL)**

      - *Operations:* Runs ``n_layers`` residual selective state-space blocks
        (pure-PyTorch Mamba-1 [gu2023mamba]_ -> ``Dropout1d(drop_prob)`` ->
        residual addition -> post-residual ``LayerNorm(4 * n_optodes)`` over
        the transposed hypersignal axis), then transposes to
        ``(batch, embed_dim, 4 * n_optodes)`` and averages across the
        ``embed_dim`` axis to produce ``(batch, 4 * n_optodes)``.
      - *Role:* Models long-range dependencies across the ``4 * n_optodes``
        hypersignal channels with input-selective state transitions:

        .. math::

           h_t = \exp(\Delta_t A) \, h_{t-1} + \Delta_t B_t x_t, \qquad
           y_t = C_t^\top h_t + D x_t,

        gated by ``activation(z)`` and projected back to ``embed_dim``.

    - ``LoBrAMamba.final_layer`` **(Classifier)**

      - *Operations:* Single :class:`torch.nn.Linear` mapping the concatenated
        ``4 * n_optodes + embed_dim`` features to ``n_outputs`` logits.
      - *Role:* Task readout compatible with :meth:`reset_head`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Single sliding window of ``n_times`` samples (3 s in
      [wang2026lobramamba]_: 40 samples at 13.3 Hz for UFFT; 30 samples at
      10 Hz for MA and WG). ``conv_1xs`` spans the full window of each optode,
      so the Mamba layers scan across the ``4 * n_optodes`` hypersignal axis
      rather than across time. Kernels count samples, so no ``sfreq`` argument
      is required.
    - **Spatial:** No optode coordinates or montage geometry are used;
      ``shared_branch`` and ``hl.norms`` bind fixed weights to the
      ``4 * n_optodes`` hypersignal order.
    - **Spectral:** None inside the model; signals are filtered and windowed
      beforehand as in [wang2026lobramamba]_ and [wang2023fnirsnet]_.
    - **Chromophores:** Forms total hemoglobin
      :math:`\mathrm{HbT} = \mathrm{HbO} + \mathrm{HbR}` and hemoglobin
      difference :math:`\mathrm{HbD} = \mathrm{HbO} - \mathrm{HbR}` from
      paired HbO/HbR inputs when ``compute_hypersignals=True``.

    .. rubric:: Additional Mechanisms

    - **Hemoglobin hypersignals and z-scoring:** The authors' ``dataloader.py``
      concatenates ``[HbO, HbR, HbT, HbD]`` before applying dataset-wide
      z-score normalization (which shifts ``HbT`` by the global mean). To
      reproduce that exact preprocessing pipeline, pass precomputed
      ``(batch, 4 * n_optodes, n_times)`` arrays with
      ``compute_hypersignals=False``, or pass ``(batch, 4, n_optodes, n_times)``
      directly to :meth:`forward_hypersignals`.
    - **Pure-PyTorch selective scan:** Replaces ``mamba_ssm.Mamba``'s fused
      extension with an equivalent pure-PyTorch selective state-space
      recurrence matching the reference Mamba-1 equations in float64 without
      external dependencies, enabling CPU/accelerator portability,
      ``torch.jit.script``, ``torch.export``, and ONNX export.
    - **Pretrained weights:** None; the authors release training code only,
      and the model does not accept ``ch_mask``.

    Parameters
    ----------
    embed_dim : int, default=40
        Hidden width of SBA filters, shared branch, and Mamba layers
        (``d_model`` in the reference).
    n_layers : int, default=2
        Number of Mamba selective state-space blocks in the HL module
        (``HL_layers`` in the reference).
    d_state : int, default=16
        State expansion dimension of each selective state-space layer
        (``d_state`` in the reference ``Mamba``).
    d_conv : int, default=1
        Causal depthwise convolution kernel width inside each Mamba layer
        (``d_conv=1`` in ``LoBrAFrame.py``).
    expand : int, default=2
        Inner channel expansion factor of each Mamba layer
        (``d_inner = expand * embed_dim``).
    dt_rank : int or None, default=None
        Rank of the step-size projection ``dt_proj``. ``None`` uses
        ``math.ceil(embed_dim / 16)`` (``dt_rank="auto"`` in ``Mamba``).
    dt_min : float, default=0.001
        Lower bound of the log-uniform initial range for step sizes
        :math:`\Delta`.
    dt_max : float, default=0.1
        Upper bound of the log-uniform initial range for step sizes
        :math:`\Delta`; must be at least ``dt_min``.
    dt_scale : float, default=1.0
        Scale factor for uniform initialization of ``dt_proj.weight``.
    dt_init_floor : float, default=1e-4
        Lower clamp applied to initial step sizes before inverse softplus.
    conv_bias : bool, default=True
        Whether the causal depthwise ``Conv1d`` in each Mamba layer has a bias.
    proj_bias : bool, default=False
        Whether ``in_proj`` and ``out_proj`` in each Mamba layer have a bias.
    sba_drop_prob : float, default=0.2
        ``Dropout2d`` probability inside the SBA module (hard-coded to ``0.2``
        in ``LoBrAFrame.py``).
    drop_prob : float, default=0.8
        ``Dropout1d`` probability after each Mamba layer in the HL module
        (``HL_dropout`` in the reference).
    compute_hypersignals : bool, default=True
        When ``True``, expect ``n_chans = 2 * n_optodes`` paired HbO/HbR
        channels and derive ``HbT = HbO + HbR`` and ``HbD = HbO - HbR``
        internally. When ``False``, expect ``n_chans = 4 * n_optodes``
        precomputed ``[HbO, HbR, HbT, HbD]`` channels.
    channel_order : {"stacked", "interleaved"} or None, default=None
        Layout of HbO/HbR rows when ``compute_hypersignals=True``:
        ``"stacked"`` (``[HbO..., HbR...]``) or ``"interleaved"``
        (MNE's ``[HbO_1, HbR_1, ...]``). ``None`` infers the order from
        ``chs_info`` when supplied, else assumes ``"stacked"``.
    activation : type[nn.Module], default=nn.SiLU
        Activation class used inside the Mamba layers (after depthwise
        convolution and for the multiplicative gate).
    branch_activation : type[nn.Module], default=nn.Sigmoid
        Activation class used after each ``BatchNorm2d`` in the shared branch.

    References
    ----------
    .. [wang2026lobramamba] Wang, Z., & Du, S. (2026). A Unified fNIRS
       Classification Framework Informed by Local Brain Activation Patterns.
       IEEE Transactions on Industrial Informatics, 22(3), 1871-1881.
       https://doi.org/10.1109/TII.2025.3632147
    .. [wang2023fnirsnet] Wang, Z., Fang, J., & Zhang, J. (2023). Rethinking
       Delayed Hemodynamic Responses for fNIRS Classification. IEEE
       Transactions on Neural Systems and Rehabilitation Engineering, 31,
       4528-4538. https://doi.org/10.1109/TNSRE.2023.3330911
    .. [gu2023mamba] Gu, A., & Dao, T. (2023). Mamba: Linear-Time Sequence
       Modeling with Selective State Spaces. arXiv:2312.00752.
    """

    _time_axis = "fixed"  # fixed: sba.conv_1xs.weight is sized by n_times
    _channel_axis = (
        "fixed"  # fixed: shared_branch, hl.norms, final_layer depend on n_chans
    )

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        embed_dim: PositiveInt = 40,
        n_layers: PositiveInt = 2,
        d_state: PositiveInt = 16,
        d_conv: PositiveInt = 1,
        expand: PositiveInt = 2,
        dt_rank: PositiveInt | None = None,
        dt_min: PositiveFloat = 0.001,
        dt_max: PositiveFloat = 0.1,
        dt_scale: PositiveFloat = 1.0,
        dt_init_floor: NonNegativeFloat = 1e-4,
        conv_bias: bool = True,
        proj_bias: bool = False,
        sba_drop_prob: Probability = 0.2,
        drop_prob: Probability = 0.8,
        compute_hypersignals: bool = True,
        channel_order: Literal["stacked", "interleaved"] | None = None,
        activation: type[nn.Module] = nn.SiLU,
        branch_activation: type[nn.Module] = nn.Sigmoid,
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

        for name, act_cls in (
            ("activation", activation),
            ("branch_activation", branch_activation),
        ):
            if not isinstance(act_cls, type) or not issubclass(act_cls, nn.Module):
                raise ValueError(
                    f"{name} must be an nn.Module subclass, got {act_cls!r}."
                )
        check_bounds(dt_min=dt_min, dt_max=dt_max)

        if compute_hypersignals:
            # Paired HbO/HbR input: n_chans = 2 * n_optodes
            check_divisible(n_chans=self.n_chans, chromophores=2)
            n_optodes = self.n_chans // 2
            pairs_info = self._chs_info
        else:
            # Precomputed [HbO, HbR, HbT, HbD] input: n_chans = 4 * n_optodes
            check_divisible(n_chans=self.n_chans, chromophores=4)
            n_optodes = self.n_chans // 4
            pairs_info = None

        # InstanceNorm2d over each (n_optodes, 1) hemoglobin map needs >= 2 optodes
        check_bounds(min_n_optodes=2, n_optodes=n_optodes)
        self.channel_order = fnirs_channel_order(pairs_info, channel_order)

        self.n_optodes = n_optodes
        self.embed_dim = embed_dim
        self.compute_hypersignals = compute_hypersignals

        # 4 hemoglobin groups: HbO, HbR, HbT, HbD
        n_hyper_chans = 4 * n_optodes
        # Automatic dt_rank follows mamba_ssm.Mamba: ceil(d_model / 16)
        resolved_dt_rank = math.ceil(embed_dim / 16) if dt_rank is None else dt_rank

        # Shared Brain Activation (SBA) module
        self.sba = _SharedBrainActivation(
            n_optodes=n_optodes,
            n_times=self.n_times,
            embed_dim=embed_dim,
            drop_prob=sba_drop_prob,
        )

        # fNIRSNet-style shared branch
        self.shared_branch = _SharedBranch(
            n_hyper_chans=n_hyper_chans,
            embed_dim=embed_dim,
            activation=branch_activation,
        )

        # Mamba-based hypersignal learning (HL) module
        self.hl = _HypersignalLearning(
            n_hyper_chans=n_hyper_chans,
            n_layers=n_layers,
            embed_dim=embed_dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dt_rank=resolved_dt_rank,
            dt_min=dt_min,
            dt_max=dt_max,
            dt_scale=dt_scale,
            dt_init_floor=dt_init_floor,
            conv_bias=conv_bias,
            proj_bias=proj_bias,
            drop_prob=drop_prob,
            activation=activation,
        )

        # Final linear classification layer on [x_hl, x_branch]
        self.final_layer = nn.Linear(
            in_features=n_hyper_chans + embed_dim,
            out_features=self.n_outputs,
        )

    def _decode_hypersignals(
        self,
        hypersignals: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Run SBA, shared branch, HL Mamba stack, and readout on 4-stream hypersignals."""
        # Shared Brain Activation:
        # x_shared: (batch, D, 4 * C_opt, 1), x_hyper: (batch, 4 * C_opt, D)
        x_shared, x_hyper = self.sba(hypersignals)

        # fNIRSNet-style shared branch: (batch, D, 4 * C_opt, 1) -> (batch, D)
        x_branch = self.shared_branch(x_shared)

        # Mamba-based hypersignal learning: (batch, 4 * C_opt, D) -> (batch, 4 * C_opt)
        x_hl = self.hl(x_hyper)

        # Concatenate hypersignal and shared-branch features: (batch, 4 * C_opt + D)
        features = torch.cat((x_hl, x_branch), dim=-1)
        if return_features:
            return {"features": features, "cls_token": None}

        # Linear classifier readout: (batch, n_outputs)
        return self.final_layer(features)

    @_disable_batch_norm_training_if_batch_size_one
    def forward_hypersignals(
        self,
        hypersignals: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Run ``LoBrAMamba`` directly on precomputed 4-stream hemoglobin hypersignals.

        Parameters
        ----------
        hypersignals : torch.Tensor
            Four-stream tensor of shape ``(batch, 4, n_optodes, n_times)``
            containing ``[HbO, HbR, HbT, HbD]`` along dimension 1.
        return_features : bool, default=False
            If ``True``, return ``{"features": Tensor, "cls_token": None}``
            with the concatenated ``(batch, 4 * n_optodes + embed_dim)``
            representation fed into ``final_layer``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits of shape ``(batch, n_outputs)``, or the feature dictionary
            when ``return_features=True``.
        """
        if (
            hypersignals.ndim != 4
            or hypersignals.shape[1] != 4
            or hypersignals.shape[2] != self.n_optodes
            or hypersignals.shape[3] != self.n_times
        ):
            raise ValueError(
                "Expected hypersignals with shape "
                f"(batch, 4, {self.n_optodes}, {self.n_times}), "
                f"got {hypersignals.shape}."
            )
        return self._decode_hypersignals(hypersignals, return_features=return_features)

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Forward pass of ``LoBrAMamba``.

        Parameters
        ----------
        x : torch.Tensor
            Input fNIRS tensor of shape ``(batch, n_chans, n_times)``: paired
            HbO/HbR channels when ``compute_hypersignals=True``, or stacked
            ``[HbO, HbR, HbT, HbD]`` channels when
            ``compute_hypersignals=False``.
        return_features : bool, default=False
            If ``True``, return ``{"features": Tensor, "cls_token": None}``
            with the ``(batch, 4 * n_optodes + embed_dim)`` feature vector
            before ``final_layer``.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Logits of shape ``(batch, n_outputs)``, or the feature dictionary
            when ``return_features=True``.
        """
        if torch.jit.is_scripting():
            check_n_chans(x, self.n_chans, "LoBrAMamba")

        # Form 4-stream hemoglobin hypersignals: (batch, 4, C_opt, T)
        if self.compute_hypersignals:
            # Split HbO and HbR pairs: each (batch, C_opt, T)
            hbo, hbr = fnirs_split_hbo_hbr(x, self.channel_order)
            # Total hemoglobin HbT and hemoglobin difference HbD: each (batch, C_opt, T)
            hbt = hbo + hbr
            hbd = hbo - hbr
            hypersignals = torch.stack((hbo, hbr, hbt, hbd), dim=1)
        else:
            # Reshape precomputed [HbO, HbR, HbT, HbD]: (batch, 4, C_opt, T)
            hypersignals = x.unflatten(1, (4, self.n_optodes))

        return self._decode_hypersignals(hypersignals, return_features=return_features)


# -----------------------------------------------------------------------------
# Private blocks of LoBrAMamba, below the model class
# -----------------------------------------------------------------------------


class _SharedBrainActivation(nn.Module):
    """Shared brain activation (SBA) module of LoBrAFrame.

    Steps: weight-shared ``Conv2d(1, embed_dim, (1, n_times))`` on each of the
    4 hemoglobin groups -> unnormalized ``x_shared`` ``(batch, embed_dim,
    4 * n_optodes, 1)`` -> per-group ``InstanceNorm2d`` -> ``Conv2d(1, 1)`` ->
    ``Dropout2d`` -> transpose to ``(batch, 4 * n_optodes, embed_dim)``.

    Input shape: ``(batch, 4, n_optodes, n_times)``.
    Output shapes: ``x_shared (batch, embed_dim, 4 * n_optodes, 1)`` and
    ``hypersignals (batch, 4 * n_optodes, embed_dim)``.
    """

    def __init__(
        self,
        n_optodes: int,
        n_times: int,
        embed_dim: int,
        drop_prob: float,
    ) -> None:
        super().__init__()
        self.n_optodes = n_optodes
        self.embed_dim = embed_dim
        self.conv_1xs = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=(1, n_times),
        )
        self.in_layer = nn.InstanceNorm2d(embed_dim)
        self.conv_1x1 = nn.Conv2d(
            in_channels=embed_dim,
            out_channels=embed_dim,
            kernel_size=(1, 1),
            stride=(1, 1),
        )
        self.dropout = nn.Dropout2d(drop_prob)

    def forward(self, hypersignals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract shared activation maps and normalized hypersignal tokens."""
        batch_size = hypersignals.shape[0]
        n_times = hypersignals.shape[3]
        # Fold 4 hemoglobin groups into batch so conv_1xs and InstanceNorm2d act
        # per group with shared weights: (4 * batch, 1, C_opt, T)
        grouped = hypersignals.reshape(batch_size * 4, 1, self.n_optodes, n_times)
        # Full-window temporal convolution per optode: (4 * batch, D, C_opt, 1)
        conv_out = self.conv_1xs(grouped)
        # Unnormalized shared activation maps: (batch, D, 4 * C_opt, 1)
        x_shared = (
            conv_out.unflatten(0, (batch_size, 4))
            .transpose(1, 2)
            .reshape(batch_size, self.embed_dim, 4 * self.n_optodes, 1)
        )
        # Independent InstanceNorm2d per hemoglobin group: (4 * batch, D, C_opt, 1)
        normed = self.in_layer(conv_out)
        # Reassemble normalized groups along channel axis: (batch, D, 4 * C_opt, 1)
        hyper = (
            normed.unflatten(0, (batch_size, 4))
            .transpose(1, 2)
            .reshape(batch_size, self.embed_dim, 4 * self.n_optodes, 1)
        )
        # Pointwise filter mixing and 2-D map dropout: (batch, D, 4 * C_opt, 1)
        hyper = self.dropout(self.conv_1x1(hyper))
        # Reshape into token sequence for HL: (batch, 4 * C_opt, D)
        hyper = hyper.squeeze(-1).transpose(1, 2)
        return x_shared, hyper


class _SharedBranch(nn.Module):
    """fNIRSNet-style shared branch operating on SBA activation maps.

    Steps: ``BatchNorm2d`` -> ``activation`` -> depthwise-separable
    ``Conv2d`` (kernel ``(4 * n_optodes, 1)`` depthwise + ``1 x 1`` pointwise)
    -> ``BatchNorm2d`` -> ``activation`` -> flatten.

    Input shape: ``(batch, embed_dim, 4 * n_optodes, 1)``.
    Output shape: ``(batch, embed_dim)``.
    """

    def __init__(
        self,
        n_hyper_chans: int,
        embed_dim: int,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(embed_dim)
        self.act1 = activation()
        self.conv2 = nn.Sequential(
            OrderedDict(
                depth_conv=DepthwiseConv2d(
                    in_channels=embed_dim,
                    depth_multiplier=1,
                    kernel_size=(n_hyper_chans, 1),
                ),
                point_conv=nn.Conv2d(
                    in_channels=embed_dim,
                    out_channels=embed_dim,
                    kernel_size=1,
                ),
            )
        )
        self.bn2 = nn.BatchNorm2d(embed_dim)
        self.act2 = activation()

    def forward(self, x_shared: torch.Tensor) -> torch.Tensor:
        """Collapse spatial hypersignal maps to ``(batch, embed_dim)`` features."""
        # Normalize and activate SBA maps: (batch, D, 4 * C_opt, 1)
        x_branch = self.act1(self.bn1(x_shared))
        # Global spatial DWSConv over all 4 * C_opt rows: (batch, D, 1, 1)
        x_branch = self.act2(self.bn2(self.conv2(x_branch)))
        # Flatten spatial singletons: (batch, D)
        return x_branch.flatten(1)


class _HypersignalLearning(nn.Module):
    """Mamba-based hypersignal learning (HL) module of LoBrAMamba.

    Steps: ``n_layers`` rounds of ``_SelectiveSSM`` -> ``Dropout1d`` ->
    residual addition -> ``LayerNorm(n_hyper_chans)`` across the hypersignal
    axis, followed by mean pooling across ``embed_dim``.

    Input shape: ``(batch, n_hyper_chans, embed_dim)``.
    Output shape: ``(batch, n_hyper_chans)``.
    """

    def __init__(
        self,
        n_hyper_chans: int,
        n_layers: int,
        embed_dim: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank: int,
        dt_min: float,
        dt_max: float,
        dt_scale: float,
        dt_init_floor: float,
        conv_bias: bool,
        proj_bias: bool,
        drop_prob: float,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        self.ssm_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        for _ in range(n_layers):
            self.ssm_layers.append(
                _SelectiveSSM(
                    d_model=embed_dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dt_rank=dt_rank,
                    dt_min=dt_min,
                    dt_max=dt_max,
                    dt_scale=dt_scale,
                    dt_init_floor=dt_init_floor,
                    conv_bias=conv_bias,
                    proj_bias=proj_bias,
                    activation=activation,
                )
            )
            self.norms.append(nn.LayerNorm(n_hyper_chans))
            self.dropouts.append(nn.Dropout1d(drop_prob))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode hypersignal sequence ``(batch, 4 * C_opt, D) -> (batch, 4 * C_opt)``."""
        for layer, norm, dropout in zip(self.ssm_layers, self.norms, self.dropouts):
            # Selective state-space layer along 4 * C_opt tokens: (batch, 4 * C_opt, D)
            z = layer(x)
            # Channel-wise 1-D dropout over hypersignal positions: (batch, 4 * C_opt, D)
            z = dropout(z)
            # Residual connection: (batch, 4 * C_opt, D)
            x = z + x
            # Post-residual LayerNorm over 4 * C_opt axis: (batch, 4 * C_opt, D)
            x = norm(x.transpose(-1, -2)).transpose(-1, -2)

        # Transpose to (batch, D, 4 * C_opt) and mean-pool over D: (batch, 4 * C_opt)
        return x.transpose(-1, -2).mean(dim=1)


class _SelectiveSSM(nn.Module):
    """Pure-PyTorch Mamba-1 selective state-space layer (Gu & Dao, 2023).

    Steps: ``in_proj`` splits input into ``(x, z)`` -> causal depthwise
    ``conv1d`` + ``activation`` on ``x`` -> ``x_proj`` produces ``(dt_raw, B, C)``
    -> ``dt_proj`` + ``softplus`` produces step sizes ``delta`` -> sequential
    selective scan ``h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * x_t``,
    ``y_t = sum_n(h_t * C_t)`` -> skip ``D * x`` -> gate by ``activation(z)``
    -> ``out_proj``.

    Input shape: ``(batch, seq_len, d_model)``.
    Output shape: ``(batch, seq_len, d_model)``.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank: int,
        dt_min: float,
        dt_max: float,
        dt_scale: float,
        dt_init_floor: float,
        conv_bias: bool,
        proj_bias: bool,
        activation: type[nn.Module],
    ) -> None:
        super().__init__()
        d_inner = expand * d_model
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_inner
        self.dt_rank = dt_rank
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.dt_scale = dt_scale
        self.dt_init_floor = dt_init_floor

        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=proj_bias)
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            groups=d_inner,
            padding=d_conv - 1,
            bias=conv_bias,
        )
        self.act = activation()
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        # Diagonal S4D-Real state decay A = -exp(A_log): (d_inner, d_state)
        self.A_log = nn.Parameter(torch.empty(d_inner, d_state))
        # Direct feedthrough skip D: (d_inner,)
        self.D = nn.Parameter(torch.empty(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=proj_bias)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize ``dt_proj``, ``A_log``, and ``D`` following ``mamba_ssm.Mamba``."""
        dt_init_std = self.dt_rank**-0.5 * self.dt_scale
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        with torch.no_grad():
            # Step sizes log-uniform in [dt_min, dt_max], floored at dt_init_floor;
            # store inverse softplus so softplus(dt_proj.bias) starts at dt.
            log_dt = torch.empty_like(self.dt_proj.bias).uniform_(
                math.log(self.dt_min), math.log(self.dt_max)
            )
            dt = log_dt.exp().clamp(min=self.dt_init_floor)
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            # S4D-Real: A_log[d, n] = log(n + 1)
            a_vals = torch.arange(
                1,
                self.d_state + 1,
                device=self.A_log.device,
                dtype=self.A_log.dtype,
            ).log()
            self.A_log.copy_(a_vals.unsqueeze(0).expand(self.d_inner, -1))
            self.D.fill_(1.0)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Selective state-space scan: ``(batch, L, d_model) -> (batch, L, d_model)``."""
        batch_size, seq_len, _ = u.shape

        # Split input projection into state-space branch x and gate z: each (batch, L, d_inner)
        x, z = self.in_proj(u).chunk(2, dim=-1)

        # Causal depthwise Conv1d + activation along the sequence axis: (batch, L, d_inner)
        x_conv = self.conv1d(x.transpose(1, 2))[..., :seq_len]
        x_act = self.act(x_conv).transpose(1, 2)

        # Input-dependent step-size logits and state matrices B, C
        # x_dbl: (batch, L, dt_rank + 2 * d_state)
        x_dbl = self.x_proj(x_act)
        dt_raw, b_ssm, c_ssm = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        # Project low-rank step sizes to d_inner: (batch, L, d_inner)
        dt_logits = self.dt_proj(dt_raw)

        # Accumulate state recurrence in at least float32 (preserving float64)
        scan_dtype = torch.promote_types(u.dtype, torch.float32)
        delta = F.softplus(dt_logits.to(scan_dtype))
        a = -torch.exp(self.A_log.to(scan_dtype))
        u_scan = x_act.to(scan_dtype)
        b_scan = b_ssm.to(scan_dtype)
        c_scan = c_ssm.to(scan_dtype)

        # Discretized transition exp(delta * A) and input drive delta * B * x
        # delta_a, delta_b_u: (batch, L, d_inner, d_state)
        delta_a = torch.exp(delta.unsqueeze(-1) * a)
        delta_b_u = (delta * u_scan).unsqueeze(-1) * b_scan.unsqueeze(2)

        # Sequential selective scan over the L hypersignal positions
        # state: (batch, d_inner, d_state)
        state = u_scan.new_zeros((batch_size, self.d_inner, self.d_state))
        ys: list[torch.Tensor] = []
        for t in range(seq_len):
            state = delta_a[:, t] * state + delta_b_u[:, t]
            # Step output: (batch, d_inner)
            ys.append((state * c_scan[:, t].unsqueeze(1)).sum(dim=-1))

        # Combine scan output with skip D * x, apply gate act(z), and project out
        # y: (batch, L, d_inner) -> (batch, L, d_model)
        y = (torch.stack(ys, dim=1) + u_scan * self.D.to(scan_dtype)).to(u.dtype)
        y = y * self.act(z)
        return self.out_proj(y)
