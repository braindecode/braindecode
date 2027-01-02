# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""ConvDip 2-D scalp-grid convolutional network for EEG source imaging."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Annotated

import mne
import numpy as np
import torch
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    OddInt,
    Probability,
    Sizes,
    _disable_batch_norm_training_if_batch_size_one,
    check_n_chans,
    extract_channel_locations_from_chs_info,
)
from braindecode.util import resolve_montage_name


class ConvDip(EEGModuleMixin, nn.Module):
    r"""ConvDip from Hecker et al (2021) [hecker2021convdip]_.

    :bdg-success:`Convolution` :bdg-dark-line:`Channel`

    :Application: Source Imaging
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs

    .. figure:: ../_static/model/convdip_arch.png
       :align: center
       :alt: ConvDip Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch port of **ConvDip** introduced by Hecker et al.
    (Frontiers in Neuroscience, 2021) [hecker2021convdip]_ and implemented in
    the MIT-licensed ``esinet`` package (``esinet/net.py::_build_convdip_model``)
    for EEG source imaging and scalp-topography decoding.

    .. rubric:: Architecture Overview

    ``ConvDip`` summarizes a multi-channel EEG window into a scalp potential
    vector, interpolates electrode readings onto a regular 2-D azimuthal scalp
    grid, extracts spatial features with 2-D convolutions, and maps the
    flattened topography through hidden dense layers to cortical dipole or class
    outputs::

        (batch, n_chans, n_times)
          ├──> temporal mean -> (batch, n_chans)
          ├──> optional spatial CAR + std scaling (scale_individually)
          ├──> topomap_proj (azimuthal-equidistant IDW) -> (batch, 1, H, W)
          ├──> conv_layers (len(conv_channels) x [Conv2d -> opt BN2d -> act -> Dropout])
          │      -> (batch, conv_channels[-1], H_out, W_out)
          ├──> flatten -> (batch, conv_channels[-1] * H_out * W_out)
          ├──> dense_layers (len(dense_units) x [Linear -> opt BN1d -> act -> Dropout])
          │      -> (batch, dense_units[-1])
          └──> final_layer (Linear) -> (batch, n_outputs)

    .. rubric:: Macro Components

    - ``ConvDip.conv_layers`` **(2-D Spatial Topography Encoder)**

      - *Operations:* Stack of ``len(conv_channels)`` 2-D convolutions
        (:class:`torch.nn.Conv2d`) with square kernel ``conv_kernel_size`` and
        zero-padding ``conv_padding``, each optionally followed by
        :class:`torch.nn.BatchNorm2d`, ``activation``, and
        :class:`torch.nn.Dropout` with rate ``drop_prob``. With defaults
        ``grid_size=(9, 9)``, ``conv_channels=(64, 64)``, ``conv_kernel_size=3``,
        and ``conv_padding=0``, the spatial map contracts
        :math:`9 \times 9 \to 7 \times 7 \to 5 \times 5` before flattening to
        ``1600`` features.
      - *Role:* Captures local spatial gradients and dipolar scalp topography
        patterns on the interpolated 2-D electrode grid.

    - ``ConvDip.dense_layers`` **(Fully Connected Source-Mapping Hidden Stack)**

      - *Operations:* Stack of ``len(dense_units)`` dense blocks
        (:class:`torch.nn.Linear`, optional :class:`torch.nn.BatchNorm1d`,
        ``activation``, and :class:`torch.nn.Dropout`).
      - *Role:* Projects global scalp-grid feature maps into a latent cortical
        source representation (``200`` units in ``esinet``; ``512`` in
        [hecker2021convdip]_).

    - ``ConvDip.final_layer`` **(Dipole / Classification Output Head)**

      - *Operations:* Linear projection (:class:`torch.nn.Linear`) from
        ``dense_units[-1]`` to ``n_outputs`` without a trailing nonlinearity.
      - *Role:* Predicts unnormalized cortical dipole activations or class
        logits (matching ``Dense(n_dipoles, activation='linear')`` in
        ``esinet``).

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** :meth:`forward` averages the input window across the
      ``n_times`` axis (exact identity for single-timepoint ``n_times=1``
      evoked scalp maps). :meth:`forward_grid` also accepts 5-D
      ``(batch, n_times, 1, H, W)`` sequences to apply the 2-D CNN + MLP
      independently per time point, matching ``esinet``'s ``TimeDistributed``
      mode.
    - **Spatial:** Precomputed non-persistent buffer ``topomap_proj`` of shape
      ``(H * W, n_chans)`` projects 3-D sensor coordinates from ``chs_info``
      (with MNE ``standard_1005`` fallback by channel name, or a deterministic
      golden-angle sunflower disk when coordinates are absent) via azimuthal
      equidistant projection
      :math:`(\rho \cos\varphi, \rho \sin\varphi)` with
      :math:`\rho = \frac{\pi}{2} - \text{elev}` onto a ``grid_size`` 2-D grid
      using row-normalized inverse-distance weights
      :math:`w_{p,c} \propto (\|g_p - e_c\|_2 + \epsilon)^{-p}`.
    - **Spectral:** No explicit frequency filterbank; ConvDip operates directly
      on broadband scalp-potential topographies.

    .. rubric:: Additional Mechanisms

    - **Equivalence with ``esinet`` and [hecker2021convdip]_:** The defaults
      match ``esinet/net.py::_build_convdip_model`` (``9x9`` grid, two ``3x3``
      valid convolutions with ``64`` filters, ``200``-unit hidden dense layer,
      ``tanh`` activation, ``0.2`` dropout, no BatchNorm, per-sample spatial
      standardization). The Frontiers 2021 paper configuration is reproduced by
      setting ``grid_size=(7, 11)``, ``conv_channels=(8,)``,
      ``conv_padding=1``, ``dense_units=(512,)``, ``use_batch_norm=True``,
      ``drop_prob=0.0``, and ``activation=nn.ReLU``.
    - **Direct grid inference:** :meth:`forward_grid` bypasses temporal
      averaging and IDW interpolation to accept pre-interpolated 4-D
      ``(batch, 1, H, W)`` or 5-D ``(batch, n_times, 1, H, W)`` scalp grids
      directly.
    - **Spatial standardization safety:** When ``scale_individually=True`` and
      ``n_chans > 1``, each scalp vector is common-average referenced and
      divided by :math:`\sqrt{\operatorname{Var}(x) + \text{stat\_eps}}` so
      silent inputs stay finite; single-channel inputs bypass CAR.

    Parameters
    ----------
    grid_size : tuple of (int, int), default=(9, 9)
        Height and width ``(H, W)`` of the 2-D scalp topography grid
        (``interp_channel_shape=(9, 9)`` in ``esinet``; ``(7, 11)`` in
        [hecker2021convdip]_).
    conv_channels : sequence of int, default=(64, 64)
        Output channel count for each 2-D spatial convolution layer
        (``n_lstm_layers=2`` layers of ``n_filters=64`` in ``esinet``; ``(8,)``
        in [hecker2021convdip]_).
    conv_kernel_size : int, default=3
        Odd square kernel size of every 2-D spatial convolution
        (``kernel_size=(3, 3)`` in ``esinet`` and [hecker2021convdip]_).
    conv_padding : int, default=0
        Zero-padding applied to each 2-D spatial convolution (``0`` for
        ``padding='valid'`` in ``esinet``; ``1`` for ``padding='same'`` with
        ``3x3`` kernels in [hecker2021convdip]_).
    dense_units : sequence of int, default=(200,)
        Hidden neuron count for each fully connected layer after flattening
        (``n_dense_layers=1``, ``n_dense_units=200`` in ``esinet``; ``(512,)``
        in [hecker2021convdip]_).
    use_batch_norm : bool, default=False
        If ``True``, insert :class:`torch.nn.BatchNorm2d` after each
        convolution and :class:`torch.nn.BatchNorm1d` after each hidden dense
        layer (matching [hecker2021convdip]_; ``False`` matches ``esinet``).
    scale_individually : bool, default=True
        If ``True`` (matching ``esinet``'s ``scale_individually=True``), apply
        per-sample common average reference and channel standard-deviation
        scaling before 2-D scalp interpolation.
    idw_power : float, default=2.0
        Inverse-distance exponent used to interpolate electrode locations onto
        the ``grid_size`` scalp grid.
    idw_eps : float, default=1e-3
        Distance smoothing constant for ``topomap_proj``.
    norm_eps : float, default=1e-5
        Numerical ``eps`` passed to BatchNorm layers when
        ``use_batch_norm=True``.
    stat_eps : float, default=1e-6
        Variance floor used during per-sample spatial standardization.
    drop_prob : float, default=0.2
        Dropout probability applied after every convolutional and hidden dense
        layer (``dropout=0.2`` in ``esinet``).
    activation : type[nn.Module], default=nn.Tanh
        Activation class used in convolutional and hidden dense layers
        (``activation_function='tanh'`` in ``esinet``; :class:`torch.nn.ReLU`
        in [hecker2021convdip]_).

    References
    ----------
    .. [hecker2021convdip] Hecker, L., Rupprecht, R., Tebartz van Elst, L., &
       Kornmeier, J. (2021). ConvDip: A Convolutional Neural Network for Better
       EEG Source Imaging. Frontiers in Neuroscience, 15, 569918.
       https://doi.org/10.3389/fnins.2021.569918
    """

    _time_axis = "free"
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
        grid_size: tuple[PositiveInt, PositiveInt] = (9, 9),
        conv_channels: Sizes = (64, 64),
        conv_kernel_size: OddInt = 3,
        conv_padding: NonNegativeInt = 0,
        dense_units: Sizes = (200,),
        use_batch_norm: bool = False,
        scale_individually: bool = True,
        idw_power: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 2.0,
        idw_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-3,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        stat_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-6,
        drop_prob: Probability = 0.2,
        activation: type[nn.Module] = nn.Tanh,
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

        grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
        conv_ch_tuple = tuple(int(c) for c in conv_channels)
        dense_tuple = tuple(int(u) for u in dense_units)
        kernel = int(conv_kernel_size)
        padding = int(conv_padding)

        # Closed-form spatial dimensions after the 2-D convolution stack.
        out_h, out_w = grid_h, grid_w
        for layer_idx in range(len(conv_ch_tuple)):
            out_h = out_h + 2 * padding - kernel + 1
            out_w = out_w + 2 * padding - kernel + 1
            if out_h < 1 or out_w < 1:
                raise ValueError(
                    f"grid_size={grid_size} collapses below 1x1 at conv layer "
                    f"{layer_idx} (got {out_h}x{out_w}) with "
                    f"conv_kernel_size={kernel}, conv_padding={padding}, and "
                    f"{len(conv_ch_tuple)} conv layers."
                )

        self.grid_size = (grid_h, grid_w)
        self.grid_height = grid_h
        self.grid_width = grid_w
        self.conv_channels = conv_ch_tuple
        self.conv_kernel_size = kernel
        self.conv_padding = padding
        self.dense_units = dense_tuple
        self.use_batch_norm = bool(use_batch_norm)
        self.scale_individually = bool(scale_individually)
        self._scale_spatial = bool(self.scale_individually and self.n_chans > 1)
        self.idw_power = float(idw_power)
        self.idw_eps = float(idw_eps)
        self.norm_eps = float(norm_eps)
        self.stat_eps = float(stat_eps)
        self.drop_prob = float(drop_prob)
        self.activation = activation
        # Single time-instance scalp maps (n_times >= 1) are valid.
        self._min_n_times = 1

        # Precomputed (grid_h * grid_w, n_chans) azimuthal-equidistant IDW matrix.
        self.register_buffer(
            "topomap_proj",
            _build_azimuthal_idw_projection(
                n_chans=self.n_chans,
                chs_info=self._signal_param("chs_info"),
                grid_size=self.grid_size,
                power=self.idw_power,
                eps=self.idw_eps,
            ),
            persistent=False,
        )

        # 2-D spatial convolution blocks over the interpolated scalp grid.
        conv_blocks: list[nn.Module] = []
        in_ch = 1
        for out_ch in self.conv_channels:
            block_layers: list[nn.Module] = [
                nn.Conv2d(
                    in_ch,
                    out_ch,
                    kernel_size=self.conv_kernel_size,
                    padding=self.conv_padding,
                    bias=not self.use_batch_norm,
                )
            ]
            if self.use_batch_norm:
                block_layers.append(nn.BatchNorm2d(out_ch, eps=self.norm_eps))
            block_layers.append(self.activation())
            block_layers.append(nn.Dropout(self.drop_prob))
            conv_blocks.append(nn.Sequential(*block_layers))
            in_ch = out_ch
        self.conv_layers = nn.Sequential(*conv_blocks)

        # Hidden fully connected layers mapping flattened spatial features to latent space.
        flat_dim = self.conv_channels[-1] * out_h * out_w
        dense_blocks: list[nn.Module] = []
        in_features = flat_dim
        for units in self.dense_units:
            fc_layers: list[nn.Module] = [
                nn.Linear(in_features, units, bias=not self.use_batch_norm)
            ]
            if self.use_batch_norm:
                fc_layers.append(nn.BatchNorm1d(units, eps=self.norm_eps))
            fc_layers.append(self.activation())
            fc_layers.append(nn.Dropout(self.drop_prob))
            dense_blocks.append(nn.Sequential(*fc_layers))
            in_features = units
        self.dense_layers = nn.Sequential(*dense_blocks)

        # Linear output head predicting n_outputs cortical dipoles or class logits.
        self.final_layer = nn.Linear(in_features, self.n_outputs)

        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Apply Glorot/Xavier uniform initialization matching ``esinet``/Keras."""
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.reset_parameters()

    def _project_to_grid(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``(batch, n_chans, n_times)`` EEG to ``(batch, 1, H, W)`` scalp grids."""
        # Window-mean scalp topography (identity for n_times == 1): (batch, n_chans)
        scalp = x.mean(dim=-1)
        if self._scale_spatial:
            # Common average reference + spatial std scaling: (batch, n_chans)
            centered = scalp - scalp.mean(dim=1, keepdim=True)
            std = torch.sqrt(
                centered.square().mean(dim=1, keepdim=True) + self.stat_eps
            )
            scalp = centered / std
        # Azimuthal IDW projection onto 2-D scalp grid: (batch, 1, grid_height, grid_width)
        proj = self.topomap_proj.to(dtype=scalp.dtype, device=scalp.device)
        return torch.matmul(scalp, proj.transpose(0, 1)).reshape(
            scalp.size(0), 1, self.grid_height, self.grid_width
        )

    def _encode_grid(self, grid: torch.Tensor) -> torch.Tensor:
        """Encode 4-D scalp grid ``(N, 1, H, W)`` into latent features ``(N, D)``."""
        # 2-D spatial convolutions over scalp grid: (N, conv_channels[-1], H_out, W_out)
        conv_out = self.conv_layers(grid)
        # Flatten spatial feature maps: (N, conv_channels[-1] * H_out * W_out)
        flat = conv_out.flatten(start_dim=1)
        # Hidden fully connected projection: (N, dense_units[-1])
        return self.dense_layers(flat)

    @_disable_batch_norm_training_if_batch_size_one
    def forward_grid(
        self,
        grid: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Run ConvDip directly on pre-interpolated 2-D scalp topographies.

        Parameters
        ----------
        grid : torch.Tensor
            Pre-interpolated 2-D scalp grid of shape ``(batch, 1, H, W)``
            (single time instance) or ``(batch, n_times, 1, H, W)``
            (time-distributed sequence matching ``esinet``).
        return_features : bool, default=False
            If ``True``, return ``{"features": ..., "embedding": ...,
            "cls_token": None}`` instead of output predictions.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Output tensor of shape ``(batch, n_outputs)`` for 4-D input or
            ``(batch, n_times, n_outputs)`` for 5-D input, or the feature
            dictionary when ``return_features=True``.
        """
        if grid.ndim == 4:
            if (
                grid.size(1) != 1
                or grid.size(2) != self.grid_height
                or grid.size(3) != self.grid_width
            ):
                raise ValueError(
                    f"Expected 4-D grid shape (batch, 1, {self.grid_height}, "
                    f"{self.grid_width}), got {grid.shape}."
                )
            # Encode single-frame scalp grids: (batch, dense_units[-1])
            feat = self._encode_grid(grid)
            if return_features:
                return {
                    "features": feat,
                    "embedding": feat,
                    "cls_token": None,
                }
            # Linear dipole / classification head: (batch, n_outputs)
            return self.final_layer(feat)

        if grid.ndim == 5:
            if (
                grid.size(2) != 1
                or grid.size(3) != self.grid_height
                or grid.size(4) != self.grid_width
            ):
                raise ValueError(
                    f"Expected 5-D grid shape (batch, n_times, 1, "
                    f"{self.grid_height}, {self.grid_width}), got {grid.shape}."
                )
            batch_size, n_times = grid.size(0), grid.size(1)
            # Flatten batch and time for TimeDistributed 2-D ConvDip: (B * T, 1, H, W)
            flat_grid = grid.reshape(
                batch_size * n_times, 1, self.grid_height, self.grid_width
            )
            # Encode each time frame independently: (B, T, dense_units[-1])
            feat = self._encode_grid(flat_grid).reshape(batch_size, n_times, -1)
            if return_features:
                return {
                    "features": feat,
                    "embedding": feat.mean(dim=1),
                    "cls_token": None,
                }
            # Linear output per time frame: (B, T, n_outputs)
            return self.final_layer(feat)

        raise ValueError(
            f"ConvDip.forward_grid expects 4-D or 5-D input, got {grid.shape}."
        )

    @_disable_batch_norm_training_if_batch_size_one
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict cortical source / class outputs from multi-channel EEG.

        Parameters
        ----------
        x : torch.Tensor
            Input EEG tensor of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(batch, n_outputs)``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"ConvDip expects 3-D input (batch, n_chans, n_times), got {x.shape}."
            )
        check_n_chans(x, self.n_chans, "ConvDip")
        # Project multi-channel EEG onto 2-D azimuthal scalp grid: (batch, 1, H, W)
        grid = self._project_to_grid(x)
        # 2-D spatial convolutions and hidden dense layers: (batch, dense_units[-1])
        feat = self._encode_grid(grid)
        # Linear dipole / classification output head: (batch, n_outputs)
        return self.final_layer(feat)


@lru_cache(maxsize=1)
def _standard_1005_positions() -> dict[str, np.ndarray]:
    """Case-insensitive MNE ``standard_1005`` channel-name -> head 3-D coordinates."""
    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    return {
        name.lower(): np.asarray(pos, dtype=np.float64)
        for name, pos in montage.get_positions()["ch_pos"].items()
    }


def _azimuthal_equidistant_2d(pos3: np.ndarray) -> np.ndarray:
    """Azimuthal equidistant projection of 3-D head coordinates to 2-D scalp plane."""
    x, y, z = pos3[:, 0], pos3[:, 1], pos3[:, 2]
    elev = np.arctan2(z, np.hypot(x, y))
    az = np.arctan2(y, x)
    rho = 0.5 * math.pi - elev
    return np.stack((rho * np.cos(az), rho * np.sin(az)), axis=-1)


def _build_azimuthal_idw_projection(
    n_chans: int,
    chs_info: list[dict] | None,
    grid_size: tuple[int, int],
    power: float,
    eps: float,
) -> torch.Tensor:
    """Build row-normalized ``(H * W, n_chans)`` azimuthal scalp IDW weights."""
    grid_height, grid_width = grid_size
    xy: np.ndarray | None = None
    extracted = extract_channel_locations_from_chs_info(
        chs_info, num_channels=n_chans, fill_missing=True
    )
    if (
        extracted is not None
        and isinstance(chs_info, (list, tuple))
        and len(chs_info) >= n_chans
    ):
        pos3 = np.full((n_chans, 3), np.nan, dtype=np.float64)
        given = np.isfinite(extracted).all(axis=1) & (
            np.abs(extracted).max(axis=1) >= 1e-8
        )
        for idx in np.flatnonzero(given):
            pos3[int(idx)] = np.asarray(chs_info[int(idx)]["loc"][:3], dtype=np.float64)
        if (~given).any():
            std_map = _standard_1005_positions()
            for idx in np.flatnonzero(~given):
                ch = chs_info[int(idx)]
                ch_name = ch.get("ch_name") if isinstance(ch, dict) else None
                if isinstance(ch_name, str) and ch_name.lower() in std_map:
                    pos3[int(idx)] = std_map[ch_name.lower()]
        if np.isfinite(pos3).all() and (np.abs(pos3).max(axis=1).min() >= 1e-8):
            xy = _azimuthal_equidistant_2d(pos3)

    if xy is None:
        if n_chans == 1:
            xy = np.zeros((1, 2), dtype=np.float64)
        else:
            idx = np.arange(n_chans, dtype=np.float64) + 0.5
            r = np.sqrt(idx / n_chans)
            theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
            xy = np.stack((r * np.cos(theta), r * np.sin(theta)), axis=-1)
    else:
        span = np.ptp(xy, axis=0)
        center = 0.5 * (xy.max(axis=0) + xy.min(axis=0))
        scale = max(float(span.max()) * 0.5, 1e-6)
        xy = (xy - center) / scale

    gy = (
        np.zeros(1, dtype=np.float64)
        if grid_height == 1
        else np.linspace(1.0, -1.0, grid_height, dtype=np.float64)
    )
    gx = (
        np.zeros(1, dtype=np.float64)
        if grid_width == 1
        else np.linspace(-1.0, 1.0, grid_width, dtype=np.float64)
    )
    mesh_y, mesh_x = np.meshgrid(gy, gx, indexing="ij")
    grid_pts = np.stack((mesh_x.ravel(), mesh_y.ravel()), axis=-1)

    dists = np.linalg.norm(grid_pts[:, None, :] - xy[None, :, :], axis=-1)
    weights = 1.0 / np.power(dists + eps, power)
    weights /= weights.sum(axis=-1, keepdims=True)
    return torch.tensor(weights, dtype=torch.float32)
