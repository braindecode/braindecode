# Authors: Robin Schirrmeister <robintibor@gmail.com>
#          Hubert Banville <hubert.jbanville@gmail.com>
#          Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
"""Channel geometry, electrode positions, sensor-type, and resampling helpers."""

from __future__ import annotations

import math
import warnings
from functools import lru_cache
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, cast

import numpy as np
import torch
from torch import nn

#: MNE channel types recorded from inside the skull.
INTRACRANIAL_CH_TYPES = frozenset({"seeg", "dbs", "ecog"})


def _extract_xyz_row(loc: Any) -> Optional[np.ndarray]:
    if isinstance(loc, np.ndarray):
        if loc.ndim == 1 and loc.size >= 3 and loc.dtype.kind in "iuf":
            return np.asarray(loc[:3], dtype=np.float32)
        return None
    if isinstance(loc, (list, tuple)) and len(loc) >= 3:
        head = loc[:3]
        if all(
            isinstance(v, (int, float, np.number))
            and not isinstance(v, (bool, np.bool_))
            for v in head
        ):
            return np.asarray(head, dtype=np.float32)
    return None


def extract_channel_locations_from_chs_info(
    chs_info: Optional[Sequence[Dict[str, Any]]],
    num_channels: Optional[int] = None,
    fill_missing: bool = False,
) -> Optional[np.ndarray]:
    """Extract 3D channel locations from MNE-style channel information.

    This function provides a unified approach to extract 3D channel locations
    from MNE channel information. It's compatible with models like SignalJEPA
    and LUNA that need to work with channel spatial information.

    Parameters
    ----------
    chs_info : list of dict or None
        Channel information, typically from ``mne.Info.chs``. Each dict should
        contain a 'loc' key with a 12-element array (MNE format) where indices 0:3
        represent the 3D cartesian coordinates.
    num_channels : int or None
        If specified, only extract the first ``num_channels`` channel locations.
        If None, extract all available channels.
    fill_missing : bool
        If False (default), extraction stops at the first channel whose location
        is missing or malformed, so the result may be shorter than requested,
        and an all-zero montage yields None. If True, each such channel
        contributes a row of ``NaN`` instead, an all-zero montage yields all
        ``NaN``, and the result always has one row per requested channel.

    Returns
    -------
    channel_locations : np.ndarray of shape (n_channels, 3) or None
        Array of 3D channel locations in cartesian coordinates. Returns None if
        no valid locations are found, unless ``fill_missing=True``, in which
        case missing locations are reported as ``NaN`` rows and None is only
        returned when ``chs_info`` is None or no channel was requested.

    Notes
    -----
    - This function handles both 12-element MNE location format (using indices 0:3)
      and 3-element location format (using directly).
    - Invalid or missing locations cause extraction to stop at that point, unless
      ``fill_missing=True``.
    - An all-zero montage is treated as no montage at all, which is also how
      :func:`has_valid_locations` reads it.
    - Returns None if no valid locations can be extracted, except with
      ``fill_missing=True`` as described above.
    - This is a unified utility compatible with models like SignalJEPA and LUNA.

    Examples
    --------
    >>> import mne
    >>> from braindecode.models.util import extract_channel_locations_from_chs_info
    >>> raw = mne.io.read_raw_edf("sample.edf")
    >>> locs = extract_channel_locations_from_chs_info(raw.info['chs'], num_channels=22)
    >>> print(locs.shape)
    (22, 3)
    """
    if chs_info is None:
        return None

    locations = []
    n_to_extract = num_channels if num_channels is not None else len(chs_info)

    for i in range(n_to_extract):
        ch_info = chs_info[i] if i < len(chs_info) else None
        loc = ch_info.get("loc") if isinstance(ch_info, dict) else None
        row = _extract_xyz_row(loc)
        if row is not None:
            coordinates = row
        elif fill_missing:
            coordinates = np.full(3, np.nan, dtype=np.float32)
        else:
            break

        locations.append(coordinates)

    if len(locations) == 0:
        return None

    result = np.stack(locations, axis=0)

    # Check positions are not all zero / degenerate
    if np.allclose(result, 0):
        if not fill_missing:
            return None
        # An all-zero montage carries no position, just like an absent one
        result = np.full_like(result, np.nan)

    return result


def resolve_channel_indices(
    chs_info: Sequence[Dict[str, Any]],
    channel_names: Sequence[str],
    *,
    montage: Optional[str] = None,
    metric: str | Callable = "cosine",
) -> Optional[list[int]]:
    """Resolve input channels into an ordered, case-insensitive vocabulary.

    Exact names take precedence over positions, as in the pretrained channel
    embeddings of SignalJEPA and LaBraM. Optionally, map unknown names to the
    nearest angular standard-montage site. This selects embedding indices; it
    does not interpolate signals or change the supplied channel information.

    Parameters
    ----------
    chs_info : sequence of dict
        MNE channel metadata. Positional fallback requires finite, nonzero
        ``loc[:3]`` in metres in the head frame. Missing ``coord_frame`` means
        head coordinates (for hand-built dictionaries); explicit non-head
        frames are rejected because channel dictionaries lack fiducials needed
        to transform them. Known names do not require valid positions.
    channel_names : sequence of str
        Ordered embedding vocabulary. Multiple inputs may select the same slot.
    montage : str | None
        Standard MNE montage supplying reference sites for unknown names.
        Native montage coordinates are transformed to head coordinates with
        MNE's public fiducial transform. None enables name-only resolution.
    metric : str | callable
        Distance metric accepted by :func:`sklearn.metrics.pairwise_distances`.
        Applied to sphere-centred unit directions, not raw electrode positions.
        The default, "cosine", preserves nearest-angular-site matching. A
        callable takes two direction vectors and returns their distance.
        Used only for positional fallback; exact names always take precedence.

    Returns
    -------
    list of int | None
        One index per input channel, or None if any channel cannot be resolved.
        The caller chooses whether to raise or use a model-specific fallback.

    Notes
    -----
    Angular distances are measured about a least-squares sphere centre fitted
    to the full reference montage, not the selected vocabulary or input subset.
    This removes radius dependence without making the mapping depend on which
    input channels are present. Nearest-site assignment is a heuristic, not an
    exact correspondence to a pretrained sensor layout.
    """
    name_to_index = {name.upper(): i for i, name in enumerate(channel_names)}
    names = (ch.get("ch_name") for ch in chs_info)
    indices = [
        name_to_index.get(name.upper()) if isinstance(name, str) else None
        for name in names
    ]
    unresolved = [i for i, index in enumerate(indices) if index is None]
    if not unresolved:
        return cast(list[int], indices)
    if montage is None:
        return None

    import mne
    from mne.io.constants import FIFF

    from braindecode.util import resolve_montage_name

    unknown = [chs_info[i] for i in unresolved]
    if any(
        ch.get("coord_frame", FIFF.FIFFV_COORD_HEAD)
        not in (FIFF.FIFFV_COORD_HEAD, "head")
        for ch in unknown
    ):
        return None
    locations = extract_channel_locations_from_chs_info(unknown)
    if (
        locations is None
        or len(locations) != len(unknown)
        or not np.isfinite(locations).all()
        or np.any(np.linalg.norm(locations, axis=1) == 0)
    ):
        return None

    standard = mne.channels.make_standard_montage(resolve_montage_name(montage))
    standard.apply_trans(
        mne.channels.compute_native_head_t(standard, on_missing="raise")
    )
    positions = {
        name.upper(): xyz for name, xyz in standard.get_positions()["ch_pos"].items()
    }
    site_indices = [
        i for i, name in enumerate(channel_names) if name.upper() in positions
    ]
    if not site_indices:
        return None
    sites = np.array([positions[channel_names[i].upper()] for i in site_indices])
    points = np.array(list(positions.values()))
    design = np.c_[2 * points, np.ones(len(points))]
    solution, *_ = np.linalg.lstsq(design, (points**2).sum(axis=1), rcond=None)
    centre = solution[:3]
    radial = np.concatenate([locations, sites]) - centre
    norms = np.linalg.norm(radial, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-7):
        return None
    directions = radial / norms
    from sklearn.metrics import pairwise_distances_argmin

    nearest = pairwise_distances_argmin(
        directions[: len(locations)], directions[len(locations) :], metric=metric
    )
    for i, j in zip(unresolved, nearest):
        indices[i] = site_indices[int(j)]
    return cast(list[int], indices)


def _positions_from_tensor(chs_info: torch.Tensor) -> torch.Tensor:
    xy = chs_info[:, :2]
    # Preserve the floor and backward intermediates at small half spans.
    if xy.dtype == torch.float16 or xy.dtype == torch.bfloat16:
        xy = xy.float()
    mn, mx = xy.amin(dim=0), xy.amax(dim=0)
    return ((xy - mn) / (mx - mn).clamp_min(1e-9)).to(chs_info.dtype)


def positions_from_chs_info(
    chs_info: list[dict] | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """``(n_chans, 2)`` electrode xy normalized to ``[0, 1]`` per axis.

    Takes the raw 3D sensor coordinates ``ch["loc"][:3]``, keeps ``xy`` and
    min-max normalizes each axis to ``[0, 1]`` -- the upstream brainmagick/DANCE
    convention (``dance/example/data.py``). This is **not** MNE's
    ``_find_topomap_coords`` projection (which returns an interpolated scalp grid
    and would change the merger softmax). The ``1e-9`` floor avoids a
    divide-by-zero on a degenerate (constant) axis.

    Parameters
    ----------
    chs_info : list of dict or torch.Tensor
        MNE-style channel info dicts, each with a ``"loc"`` array whose first
        three entries are the head-frame ``x, y, z`` coordinates, or a floating
        coordinate tensor of shape ``(n_chans, 3)`` in consistent units.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        ``(n_chans, 2)`` float positions in ``[0, 1]``. Dictionary inputs retain
        the NumPy float64 result. Tensor inputs preserve device and dtype and
        support autograd and TorchScript. This does not return raw xyz or
        convert metres to millimetres.
    """
    if isinstance(chs_info, torch.Tensor):
        return _positions_from_tensor(chs_info)
    xyz = np.array([ch["loc"][:3] for ch in chs_info], dtype=float)
    xy = xyz[:, :2]
    mn, mx = xy.min(axis=0), xy.max(axis=0)
    return (xy - mn) / np.maximum(mx - mn, 1e-9)


# TorchScript accepts tensor inputs only; eager callers can also pass MNE metadata.
positions_from_chs_info.__prepare_scriptable__ = lambda: _positions_from_tensor


def has_valid_locations(chs_info: list[dict] | torch.Tensor) -> bool:
    """Whether a montage has finite, not approximately all-zero locations.

    ``chs_info`` accepts MNE channel dictionaries or a coordinate tensor of
    shape ``(n_chans, 3)``. Coordinates retain their input units. The result is
    a montage-wide Python bool, not a per-channel mask; zero rows are allowed
    when another row is nonzero. The all-zero tolerance is ``1e-8``.
    For a TorchScript-compatible per-row check, use :func:`valid_location_mask`.
    """
    if isinstance(chs_info, torch.Tensor):
        return bool(
            chs_info.numel() > 0
            and torch.isfinite(chs_info).all()
            and chs_info.abs().max().item() > 1e-8
        )
    if not isinstance(chs_info, (list, tuple)) or len(chs_info) == 0:
        return False
    rows = []
    for ch in chs_info:
        if not isinstance(ch, dict):
            return False
        row = _extract_xyz_row(ch.get("loc"))
        if row is None:
            return False
        rows.append(row.astype(float))
    xyz = np.stack(rows, axis=0)
    if xyz.size == 0 or not np.isfinite(xyz).all():
        return False
    if np.allclose(xyz, 0.0):
        return False
    return True


def valid_location_mask(locations: torch.Tensor) -> torch.Tensor:
    """Flag finite, exactly nonzero coordinate rows without changing their units.

    Parameters
    ----------
    locations : torch.Tensor
        Coordinates of shape ``(..., 3)``, in any consistent coordinate frame
        and units (e.g. xyz in metres or millimetres, not normalized xy).

    Returns
    -------
    torch.Tensor
        Boolean mask of shape ``(..., 1)`` on the input device. Unlike
        :func:`has_valid_locations`, this tests each row against exact zero,
        not an approximate montage-wide zero. Supports TorchScript.
    """
    return torch.isfinite(locations).all(dim=-1, keepdim=True) & (locations != 0).any(
        dim=-1, keepdim=True
    )


def chs_info_positions(chs_info: list[dict], model_name: str) -> Optional[torch.Tensor]:
    """``(n_chans, 3)`` positions of ``chs_info``, or None when it has none.

    A ``chs_info`` with positions for some channels only raises, naming the
    others: a model must neither invent their positions nor ignore the given ones.
    """
    if chs_info is None:
        return None
    locations = torch.as_tensor(
        extract_channel_locations_from_chs_info(chs_info, fill_missing=True),
        dtype=torch.float32,
        device="cpu",
    )
    placed = valid_location_mask(locations)[:, 0].tolist()
    if not any(placed):
        return None
    if not all(placed):
        names = [ch["ch_name"] for ch, ok in zip(chs_info, placed) if not ok]
        raise ValueError(
            f"{model_name} needs the 3D position of each channel, but chs_info has "
            f"none for {names}; drop these channels, or pass the positions at each "
            "call."
        )
    return locations.to(torch.get_default_device())


def warn_if_sfreq_differs(
    model_name: str, sfreq: Optional[float], pretrained_sfreq: float
) -> None:
    """Warn when ``sfreq`` differs from the rate the released weights expect.

    A randomly initialised model may run at any rate, so this warns instead of
    raising. ``sfreq=None`` (not given) does not warn.
    """
    if sfreq is not None and abs(float(sfreq) - pretrained_sfreq) > 1e-6:
        warnings.warn(
            f"{model_name} was pretrained at {pretrained_sfreq:g} Hz, got "
            f"sfreq={sfreq}. Resample the data to {pretrained_sfreq:g} Hz to use "
            "the pretrained weights.",
            UserWarning,
            stacklevel=3,
        )


def _in_model_resample(
    model_name: str, sfreq: float, model_sfreq: int, n_times: int
) -> tuple[nn.Module, int]:
    """A :class:`torchaudio.transforms.Resample` from the integer ``sfreq`` to
    ``model_sfreq``, with a warning, and the resampled length of ``n_times``.

    The kernel follows from the two rates, so it stays out of the state dict and
    pretrained weights load into a resampling model unchanged.
    """
    if sfreq != round(sfreq):
        raise ValueError(f"{model_name} resamples integer rates only, got {sfreq}.")
    warnings.warn(
        f"{model_name} was trained at {model_sfreq} Hz; the {sfreq:g} Hz input is "
        "resampled inside the model.",
        UserWarning,
    )
    from torchaudio.transforms import Resample

    resample = Resample(int(sfreq), model_sfreq)
    resample.register_buffer("kernel", resample.kernel, persistent=False)
    return resample, math.ceil(n_times * model_sfreq / sfreq)  # torchaudio's length


def channel_types_from_chs_info(
    chs_info: Optional[Sequence[Dict[str, Any]]],
    num_channels: Optional[int] = None,
) -> list[str]:
    """Canonical MNE channel-type name for each channel of ``chs_info``.

    Parameters
    ----------
    chs_info : list of dict or None
        MNE-style channel info dicts, typically from ``mne.Info.chs``. Each
        ``"kind"`` entry may be an MNE FIFF integer code or a plain type string.
    num_channels : int or None
        Number of channels to report. Channels beyond ``chs_info`` yield
        ``"unknown"``, so the returned list always has this length. If None, one
        entry per ``chs_info`` channel is returned (empty when it is None).

    Returns
    -------
    list of str
        Lowercase channel-type names such as ``"eeg"``, ``"seeg"``, ``"ecog"`` or
        ``"dbs"``, and ``"unknown"`` where the kind is missing or is not one of
        the electrode kinds resolved here.

    Notes
    -----
    Only electrode kinds are resolved. An MNE ``"kind"`` code does not identify
    every channel type on its own: code 2 is shared by ``"eeg"`` and ``"csd"``,
    code 1 by ``"grad"`` and ``"mag"``, because MNE disambiguates those with
    ``"unit"`` and ``"coil_type"``. Use :func:`mne.channel_type` with a full
    :class:`mne.Info` when those channel types matter.
    """
    if num_channels is None:
        num_channels = len(chs_info) if chs_info is not None else 0

    types = []
    for i in range(num_channels):
        ch_info = chs_info[i] if chs_info is not None and i < len(chs_info) else None
        kind = ch_info.get("kind") if isinstance(ch_info, dict) else None
        if isinstance(kind, str):
            types.append(kind.lower())
        elif isinstance(kind, int):
            from mne.io.constants import FIFF

            kind_to_ch_type = {
                FIFF.FIFFV_EEG_CH: "eeg",
                FIFF.FIFFV_SEEG_CH: "seeg",
                FIFF.FIFFV_DBS_CH: "dbs",
                FIFF.FIFFV_ECOG_CH: "ecog",
            }
            types.append(kind_to_ch_type.get(kind, "unknown"))
        else:
            types.append("unknown")
    return types


def fnirs_chromophores_from_chs_info(chs_info: Sequence[Dict[str, Any]]) -> list[str]:
    """``"hbo"``, ``"hbr"`` or ``"unknown"`` per channel, from MNE's
    ``coil_type`` (``FIFFV_COIL_FNIRS_HBO`` / ``_HBR``), else from the
    ``" hbo"`` / ``" hbr"`` suffix of its name (MNE names them ``"S1_D1 hbo"``)."""
    from mne.io.constants import FIFF

    coils = {FIFF.FIFFV_COIL_FNIRS_HBO: "hbo", FIFF.FIFFV_COIL_FNIRS_HBR: "hbr"}
    out = []
    for ch in chs_info:
        suffix = str(ch.get("ch_name", "")).lower().rsplit(" ", 1)[-1]
        by_name = suffix if suffix in ("hbo", "hbr") else "unknown"
        out.append(coils.get(int(ch.get("coil_type") or 0), by_name))
    return out


def fnirs_channel_order(
    chs_info: Optional[Sequence[Dict[str, Any]]], channel_order: Optional[str] = None
) -> str:
    """HbO/HbR pair layout of an fNIRS montage: ``"stacked"``
    (``[HbO_1..HbO_C, HbR_1..HbR_C]``) or ``"interleaved"`` (MNE's
    ``[HbO_1, HbR_1, ...]``).

    Without ``chs_info`` it returns ``channel_order``, or ``"stacked"``. With
    ``chs_info`` every channel must be HbO or HbR, in equal numbers, and the
    ``i``-th HbO and HbR channels must share their name up to the chromophore
    suffix (``"S1_D1 hbo"`` / ``"S1_D1 hbr"``); the layout is read from it, and
    an explicit ``channel_order`` must agree.

    Raises ``ValueError`` for an unknown ``channel_order``, a ``chs_info``
    that is not paired HbO/HbR, or a ``channel_order`` it contradicts.
    """
    if channel_order not in (None, "stacked", "interleaved"):
        raise ValueError(
            "channel_order must be 'stacked', 'interleaved' or None, "
            f"got {channel_order!r}."
        )
    if not chs_info:
        return channel_order or "stacked"
    chromophores = fnirs_chromophores_from_chs_info(chs_info)
    names = [str(ch.get("ch_name", "")).rsplit(" ", 1)[0] for ch in chs_info]
    n = len(chs_info) // 2
    layouts = {"stacked": (slice(0, n), slice(n, None))}
    layouts["interleaved"] = (slice(0, None, 2), slice(1, None, 2))
    found = [
        order
        for order, (hbo, hbr) in layouts.items()
        if chromophores[hbo] == ["hbo"] * n
        and chromophores[hbr] == ["hbr"] * n
        and names[hbo] == names[hbr]
    ]
    if not found:
        raise ValueError(
            "chs_info must list paired HbO/HbR channels, stacked or interleaved, "
            "with matching names (see mne's reorder_channels); got "
            f"{list(zip(names, chromophores))}."
        )
    if channel_order is not None and channel_order not in found:
        raise ValueError(
            f"channel_order={channel_order!r} contradicts chs_info, which is "
            f"{found[0]}."
        )
    return channel_order or found[0]


def fnirs_split_hbo_hbr(
    x: torch.Tensor, channel_order: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split fNIRS channels into their HbO and HbR halves.

    The one HbO/HbR split of the fNIRS models: ``x`` is
    ``(batch, n_chans, ...)`` with an even ``n_chans`` in the ``channel_order``
    given by :func:`fnirs_channel_order`. Returns ``(hbo, hbr)``, each
    ``(batch, n_chans // 2, ...)``, where ``hbo[:, i]`` and ``hbr[:, i]`` are
    the two chromophores of pair ``i``.
    """
    if channel_order == "interleaved":  # [HbO_1, HbR_1, HbO_2, HbR_2, ...]
        return x[:, 0::2], x[:, 1::2]
    if channel_order == "stacked":  # [HbO_1, ..., HbO_C, HbR_1, ..., HbR_C]
        n_pairs = x.shape[1] // 2
        return x[:, :n_pairs], x[:, n_pairs:]
    raise ValueError("channel_order must be 'stacked' or 'interleaved'.")


_SENSOR_CODE = {"eeg": 0, "mag": 1, "grad": 2}


@lru_cache(maxsize=1)
def _coil_names() -> dict[int, str]:
    from mne.io.constants import FIFF

    return {
        int(value): name
        for name, value in FIFF.items()
        if name.startswith("FIFFV_COIL_")
    }


def sensor_type_of(chs_info: list[dict], index: int) -> str:
    """EEG, MAG or GRAD as released: an MEG coil is MAG iff its name has "MAG".

    So CTF/KIT axial gradiometers are GRAD although MNE types them ``mag``.
    """
    import mne
    from mne.io.constants import FIFF

    ch = chs_info[index]
    kind = ch.get("kind")
    if kind is not None and not isinstance(kind, str):
        if int(kind) == FIFF.FIFFV_EEG_CH:
            return "eeg"
        if int(kind) == FIFF.FIFFV_MEG_CH and "coil_type" in ch:
            coil_name = _coil_names().get(int(ch.get("coil_type", 0)), "")
            return "mag" if "MAG" in coil_name else "grad"
        return mne.channel_type({"chs": chs_info}, index)
    resolved_type = ch.get("ch_type", kind)
    if resolved_type is None:
        resolved_type = mne.channel_type({"chs": chs_info}, index)
    return str(resolved_type).lower()


def geometry_from_chs_info(chs_info: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """``(pos (n_chans, 6) float32, sensor_type (n_chans,) int64)``, as released.

    Positions are centred and scaled per modality (EEG, MEG); the orientation
    is the coil x-axis for planar gradiometers, the coil normal for other MEG
    coils and zero for EEG.
    """
    types = [sensor_type_of(chs_info, index) for index in range(len(chs_info))]
    xyz = extract_channel_locations_from_chs_info(chs_info)
    if xyz is None or len(xyz) != len(chs_info) or not np.isfinite(xyz).all():
        raise ValueError(
            "chs_info lacks finite sensor positions; call raw.set_montage(...)."
        )
    unsupported = set(types) - set(_SENSOR_CODE)
    if unsupported:
        raise ValueError(
            f"Unsupported channel type(s) {sorted(unsupported)}; pass only EEG/MEG."
        )
    sensor_type = np.array([_SENSOR_CODE[t] for t in types], dtype=np.int64)

    coil_names = _coil_names()
    ori = np.zeros((len(chs_info), 3))
    for index in np.flatnonzero(sensor_type > 0):
        planar = "PLANAR" in coil_names.get(
            int(chs_info[index].get("coil_type", 0)), ""
        )
        axis = np.asarray(chs_info[index]["loc"], dtype=np.float64)
        axis = axis[3:6] if sensor_type[index] == 2 and planar else axis[9:12]
        if axis.shape != (3,) or not np.isfinite(axis).all():
            raise ValueError("chs_info lacks a finite MEG coil orientation.")
        ori[index] = axis

    pos = np.concatenate([xyz, ori], axis=1).astype(np.float32)
    for mask in (sensor_type == 0, sensor_type > 0):
        if mask.any():
            centred = pos[mask, :3] - pos[mask, :3].mean(axis=0, keepdims=True)
            scale = np.sqrt(3 * np.mean(np.sum(centred**2, axis=1)))
            pos[mask, :3] = centred / (scale if scale > 0 else 1.0)
    return pos, sensor_type
