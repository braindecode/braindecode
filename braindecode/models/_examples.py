# Authors: Robin Schirrmeister <robintibor@gmail.com>
#          Hubert Banville <hubert.jbanville@gmail.com>
#          Julien Gadonneix <juliengado.2001@gmail.com>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Example channel generators and mandatory parameter registry for Braindecode models."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from braindecode.models.util import SigArgName


@lru_cache(maxsize=1)
def _fixture_montage_chs() -> tuple[tuple[str, tuple[float, ...]], ...]:
    """Read the distinct EEG positions of the 10-05 montage for model examples.

    Each entry pairs a channel name with a 12-value MNE location. The first
    three values are head coordinates in metres, and the remaining values
    are zero. The first name at each position takes precedence over its
    legacy aliases (T3, T4, T5 and T6).

    The montage is ``colin27_1005``, named ``standard_1005`` before MNE 1.13
    (see :func:`braindecode.util.resolve_montage_name`). It is loaded on the
    first call and cached, so that importing ``braindecode`` never reads the
    montage file nor risks a montage-name deprecation warning.

    Returns
    -------
    tuple of (str, tuple of float)
        ``(ch_name, loc)`` for the 339 distinct channels of the montage.
    """
    import mne

    from braindecode.util import resolve_montage_name

    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    info = mne.create_info(montage.ch_names, 1.0, "eeg")
    info.set_montage(montage)
    chs = []
    seen = set()
    for ch in info["chs"]:
        position = tuple(np.round(ch["loc"][:3], 6).tolist())
        if position in seen:  # legacy alias of a channel listed before
            continue
        seen.add(position)
        loc = np.zeros(12)
        loc[:3] = ch["loc"][:3]
        chs.append((ch["ch_name"], tuple(loc.tolist())))
    return tuple(chs)


def _draw_chs_info(n_chans: int, rng: np.random.Generator) -> list[dict]:
    """Sample EEG channel names and their head positions without replacement."""
    montage_chs = _fixture_montage_chs()
    if n_chans > len(montage_chs):
        raise ValueError(
            f"Cannot draw {n_chans} distinct channels from a montage of "
            f"{len(montage_chs)} channels; pass chs_info explicitly."
        )
    return [
        {
            "ch_name": montage_chs[i][0],
            "kind": "eeg",
            "loc": np.array(montage_chs[i][1]),
        }
        for i in rng.choice(len(montage_chs), size=n_chans, replace=False)
    ]


def _canonical_example_channels(channels) -> list[dict]:
    """Give canonical model channels the 12-value location used in the public examples."""
    result = []
    for ch in channels:
        loc = np.zeros(12)
        loc[:3] = ch["loc"][:3]
        result.append(
            {"ch_name": ch["ch_name"], "kind": ch["kind"], "loc": loc.tolist()}
        )
    return result


# FreeSurfer's left-hemisphere Desikan-Killiany cortical gyri occupy the
# contiguous id block 1000-1035 of its bundled colour table (the right
# hemisphere mirrors it 1000 ids higher). DKT drops five of these 36 ids:
# 1000 (``unknown``) and 1004 (``corpuscallosum``) are not cortical parcels,
# and 1001 (``bankssts``), 1032 (``frontalpole``), 1033 (``temporalpole``) are
# the three gyri whose boundaries the DKT protocol could not define reliably,
# so they were folded into their neighbours.
_DK_LH_CORTICAL_IDS = range(1000, 1036)
_DKT_EXCLUDED_IDS = frozenset({1000, 1001, 1004, 1032, 1033})
_ASEG_LH_IDS = range(10, 19)
_ASEG_SLOT_PERMUTATION: tuple[int, ...] = (2, 0, 1, 4, 3, 5)


def dkt_region_slots() -> tuple[str, ...]:
    """FreeSurfer DKT region names in MAPA's released embedding slot order."""
    import mne

    lut, _ = mne.read_freesurfer_lut()
    cortical = sorted(
        name.removeprefix("ctx-lh-")
        for name, id_ in lut.items()
        if id_ in _DK_LH_CORTICAL_IDS and id_ not in _DKT_EXCLUDED_IDS
    )
    aseg_lh_alpha = sorted(
        name.removeprefix("Left-")
        for name, id_ in lut.items()
        if id_ in _ASEG_LH_IDS
        and name.startswith("Left-")
        and f"Right-{name.removeprefix('Left-')}" in lut
    )
    aseg = tuple(aseg_lh_alpha[i] for i in _ASEG_SLOT_PERMUTATION)
    return (
        tuple(f"ctx-lh-{parcel}" for parcel in cortical)
        + tuple(f"ctx-rh-{parcel}" for parcel in cortical)
        + tuple(f"Left-{structure}" for structure in aseg)
        + tuple(f"Right-{structure}" for structure in aseg)
    )


def _fnirs_chs_info(n_pairs: int, interleaved: bool = False) -> list[dict]:
    """Stacked HbO then HbR channels of ``n_pairs`` source-detector pairs 3 cm
    apart on an 8 cm ring (metres), named as MNE names them (``"S1_D1 hbo"``),
    with the source and detector in ``loc[3:9]`` as MNE stores them;
    ``interleaved=True`` gives MNE's ``[HbO_1, HbR_1, ...]`` order."""
    chs = []
    for kind in ("hbo", "hbr"):
        for i in range(n_pairs):
            src = np.array([0.08 * np.cos(i), 0.08 * np.sin(i), 0.05])
            det = src + np.array([0.03, 0.0, 0.0])
            loc = np.concatenate([(src + det) / 2, src, det, np.zeros(3)])
            chs.append({"ch_name": f"S{i + 1}_D{i + 1} {kind}", "loc": loc})
    if interleaved:
        chs = [ch for pair in zip(chs[:n_pairs], chs[n_pairs:]) for ch in pair]
    return chs


_barista_rng = np.random.default_rng(12)

# Small training fixtures can differ from the full-size catalogue examples.
_SIGNAL_PARAMS: dict[str, dict[str, Any] | Callable[[], dict[str, Any]]] = {
    "AXON": {"sfreq": 200.0, "n_times": 1000, "depth": 2},
    "Pratibha2": {"sfreq": 200.0, "n_times": 1000, "depth": 2},  # 2 of 22 blocks
    "BaRISTA": {
        "n_times": 6144,
        "sfreq": 2048.0,
        "chs_info": [
            {
                "ch_name": f"E{i + 1}",
                "kind": "seeg",
                "loc": np.concatenate(
                    [0.06 * (2 * _barista_rng.random(3) - 1), np.zeros(9)]
                ),
            }
            for i in range(8)
        ],
    },
    "SleepStagerBlanco2020": {"n_chans": 4},  # n_chans dividable by n_groups=2
    "SleepFM": {"n_chans": 3, "n_times": 640, "sfreq": 128.0},
    "SleepFMStager": {"n_chans": 3, "n_times": 640, "sfreq": 128.0},
    "AttnSleep": {
        "sfreq": 100.0,
        "n_times": 3000,
        "chs_info": [{"ch_name": "C1", "kind": "eeg"}],
    },
    "USleep": {"sfreq": 128.0},
    "BrainBERT": {
        "n_times": 2048,
        "sfreq": 2048.0,
    },  # the pretraining rate, 1 s windows
    "DuIN": {"n_times": 3000, "sfreq": 1000.0},  # the downstream 3 s windows at 1 kHz
    "Labram": lambda: {
        "chs_info": _canonical_example_channels(
            __import__(
                "braindecode.models.labram", fromlist=["LABRAM_TARGET_CHS_INFO"]
            ).LABRAM_TARGET_CHS_INFO
        )
    },
    "ContraWR": {"sfreq": 200.0},
    "EEGX": lambda: {
        "chs_info": [
            {"ch_name": name, "kind": "eeg"}
            for name in __import__(
                "braindecode.models.util", fromlist=["_get_model_class"]
            )
            ._get_model_class("EEGX")
            .EPOC_CHANNELS
        ],
        "n_times": 256,
        "sfreq": 128.0,
    },
    # 2 of the 8 blocks (42.0M -> 10.6M parameters); the pretraining montage.
    "NSP": lambda: {
        "chs_info": [
            {"ch_name": name, "kind": "eeg"}
            for name in __import__(
                "braindecode.models.nsp", fromlist=["NSP"]
            ).NSP._channel_target
        ],
        "n_times": 400,
        "sfreq": 200.0,
        "n_layers": 2,
    },
    "TSception": {"sfreq": 200.0},
    "TCCNet": {"n_chans": 10, "n_times": 300, "sfreq": 100.0},
    "CareSleepNet": {"n_times": 6000, "sfreq": 100.0},
    "EEGMiner": {"sfreq": 200.0},
    "SincShallowNet": {"sfreq": 250.0},
    "SCCNet": {"sfreq": 200.0},
    "FBCNet": {"sfreq": 200.0},
    "FBMSNet": {"sfreq": 200.0},
    "MetaNeuromotorHand": {
        "n_chans": 16,
        "n_times": 32000,
        "sfreq": 2000.0,
        "input_window_seconds": 16.0,
        "n_outputs": 100,
    },
    "EMG2QwertyNet": {
        "n_chans": 32,
        "n_times": 8000,
        "sfreq": 2000.0,
        "input_window_seconds": 4.0,
        "n_outputs": 99,
    },
    "VEMG2Pose": {
        "n_chans": 16,
        "n_times": 11790,
        "sfreq": 2000.0,
        "input_window_seconds": 5.895,
        "n_outputs": 20,
    },
    "NeuroPose": {
        "n_chans": 16,
        "n_times": 10000,
        "sfreq": 2000.0,
        "input_window_seconds": 5.0,
        "n_outputs": 20,
    },
    "SensingDynamics": {
        "n_chans": 16,
        "n_times": 480,
        "sfreq": 2000.0,
        "input_window_seconds": 480 / 2000.0,
        "n_outputs": 20,
    },
    "TinyMyo": {
        "n_chans": 8,
        "n_times": 1000,
        "sfreq": 2000.0,
        "input_window_seconds": 0.5,
        "depth": 2,
        "num_heads": 2,
    },
    "FBLightConvNet": {"sfreq": 200.0},
    "IFNet": {"sfreq": 200.0},
    "EpiNT": {"n_times": 3072, "sfreq": 256.0},
    "BENDR": lambda: {
        "chs_info": _canonical_example_channels(
            __import__(
                "braindecode.models.bendr", fromlist=["BENDR_TARGET_CHS_INFO"]
            ).BENDR_TARGET_CHS_INFO
        ),
        "encoder_h": 64,
        "contextualizer_hidden": 128,
        "transformer_layers": 2,
    },
    "MAPA": {
        "n_times": 2048,
        "sfreq": 2048.0,
        "chs_info": [
            {"ch_name": name, "kind": "seeg"}
            for name in ("LA1", "LA2", "LA5", "LB3", "LB7")
        ],
    },
    "SAMBA": {"n_times": 128, "sfreq": 128.0},
    "TFMTokenizer": {"sfreq": 200.0, "n_times": 1000},
    "CORTEG": {"n_times": 128, "sfreq": 128.0, "depth": 2, "n_merge_blocks": 1},
    "MVPFormer": {"sfreq": 100.0, "n_times": 2000},
    "REVE": {
        "sfreq": 200.0,
        "n_chans": 19,
        "n_times": 1_000,
        "depth": 2,
        "chs_info": [{"ch_name": f"E{i + 1}", "kind": "eeg"} for i in range(19)],
    },
    "CBraMod": {"n_chans": 3, "n_times": 1000},
    "CSBrain": {"n_chans": 3, "n_times": 1000, "head_hidden_dim": 800},
    "CodeBrain": {"n_chans": 19, "n_times": 1000},
    "BrainOF": {"n_chans": 19, "n_times": 2000, "sfreq": 200.0},
    "BBL": {"n_times": 125, "sfreq": 250.0},
    "MEGXL": {"sfreq": 50.0, "n_times": 500, "n_layers": 2},
    "DIVER1": {"sfreq": 500.0},
    "NeuroRVQ": {
        "n_chans": 3,
        "n_times": 600,
        "sfreq": 200.0,
        "chs_info": [{"ch_name": name, "kind": "eeg"} for name in ("F3", "F4", "Cz")],
    },
    "NeuroRVQTokenizer": {
        "n_chans": 3,
        "n_times": 200,
        "sfreq": 200.0,
        "encoder_depth": 2,
        "decoder_depth": 2,
        "chs_info": [{"ch_name": name, "kind": "eeg"} for name in ("F3", "F4", "Cz")],
    },
    "DANCE": lambda: {
        "n_chans": 19,
        "n_times": 200,
        "sfreq": 200.0,
        "input_window_seconds": 1.0,
        "n_outputs": 4,
        "chs_info": _draw_chs_info(19, np.random.default_rng(19)),
        "conv_depth": 6,
        "perceiver_depth": 1,
        "decoder_depth": 1,
    },
    "ZUNA": {
        "n_times": 256,
        "sfreq": 256.0,
        "input_window_seconds": 1.0,
        "dim": 128,
        "n_layers": 2,
        "n_heads": 2,
    },
    "SeizureTransformer": {
        "n_chans": 19,
        "n_times": 1024,
        "sfreq": 256.0,
        "n_layers": 2,
    },
    "DeepSOZ": {"n_chans": 19, "n_times": 2560, "sfreq": 256.0},
    "UniversalBrainModel": {"sfreq": 200.0, "n_layers": 1},
    "Guetschel2026": {"sfreq": 200.0},
    "FNIRSNet": {"n_chans": 4, "n_times": 60, "sfreq": 5.0},
    "FNIRSCNN1D": {"n_chans": 4, "n_times": 60, "sfreq": 5.0},
    "FNIRS4D": lambda: {"chs_info": _fnirs_chs_info(2), "n_times": 60, "sfreq": 5.0},
    "FNIRST": lambda: {"chs_info": _fnirs_chs_info(5), "n_times": 60, "sfreq": 5.0},
    "FNIRSPreT": lambda: {"chs_info": _fnirs_chs_info(5), "n_times": 60, "sfreq": 5.0},
    "GeoNIRS": lambda: {"chs_info": _fnirs_chs_info(2), "n_times": 150, "sfreq": 5.0},
    "MtReNIRS": lambda: {"chs_info": _fnirs_chs_info(2), "n_times": 100, "sfreq": 10.0},
    "JungMAE": lambda: {"chs_info": _fnirs_chs_info(2), "n_times": 150, "sfreq": 5.0},
}


def _model_cases() -> list[
    tuple[str, list[SigArgName], dict[str, Any] | Callable[[], dict[str, Any]] | None]
]:
    # Read the generated inputs without importing all models or pandas.
    from csv import DictReader
    from importlib.resources import files

    with files(__package__).joinpath("summary.csv").open(encoding="utf-8") as f:
        return [
            (
                row["Model"],
                row["Hyperparameters"].split(", "),
                _SIGNAL_PARAMS.get(row["Model"]),
            )
            for row in DictReader(f)
        ]
