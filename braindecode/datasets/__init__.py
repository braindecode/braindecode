"""Loader code for some datasets."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import (
        BaseConcatDataset,
        EEGWindowsDataset,
        RawDataset,
        RecordDataset,
        WindowsDataset,
    )
    from .bcicomp import BCICompetitionIVDataset4
    from .bids import BIDSDataset, BIDSEpochsDataset
    from .chb_mit import CHBMIT
    from .collate import pad_channels_collate
    from .mne import create_from_mne_epochs, create_from_mne_raw
    from .moabb import BNCI2014_001, HGD, MOABBDataset
    from .nmt import NMT
    from .siena import SIENA
    from .sleep_physio_challe_18 import SleepPhysionetChallenge2018
    from .sleep_physionet import SleepPhysionet
    from .splits import create_grouped_folds, validate_group_disjointness
    from .tuh import TUH, TUHAbnormal, TUHEvents
    from .xy import create_from_X_y
else:
    from braindecode._lazy import lazy_getattr, type_checking_imports

    _LAZY = type_checking_imports(__name__, __spec__)
    __all__ = list(_LAZY)

    def __getattr__(name):
        return lazy_getattr(__name__, name, _LAZY, globals())

    def __dir__():
        return sorted(set(globals()) | set(__all__))
