"""Utilities for data manipulation."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .channel_utils import (
        division_channels_idx,
        match_hemisphere_chans,
    )
    from .serialization import (
        _check_save_dir_empty,
        load_concat_dataset,
        save_concat_dataset,
    )
    from .util import infer_signal_properties
else:
    import importlib
    from warnings import warn

    from braindecode._lazy import lazy_getattr, type_checking_imports

    _LAZY = type_checking_imports(__name__, __spec__)
    __all__ = list(_LAZY)

    _MOVED = {
        "create_from_X_y": ("datasets", "..datasets.xy"),
        "create_from_mne_raw": ("datasets", "..datasets.mne"),
        "create_from_mne_epochs": ("datasets", "..datasets.mne"),
        "exponential_moving_demean": ("preprocessing", "..preprocessing.preprocess"),
        "exponential_moving_standardize": (
            "preprocessing",
            "..preprocessing.preprocess",
        ),
        "filterbank": ("preprocessing", "..preprocessing.preprocess"),
        "preprocess": ("preprocessing", "..preprocessing.preprocess"),
        "Preprocessor": ("preprocessing", "..preprocessing.preprocess"),
        "create_windows_from_events": ("preprocessing", "..preprocessing.windowers"),
        "create_fixed_length_windows": ("preprocessing", "..preprocessing.windowers"),
    }

    def __getattr__(name):
        if name in _MOVED:
            pkg, mod = _MOVED[name]
            warn(
                f"{name} has been moved to {pkg}, please use "
                f"from braindecode.{pkg} import {name}"
            )
            return getattr(importlib.import_module(mod, __package__), name)
        return lazy_getattr(__name__, name, _LAZY, globals())

    def __dir__():
        return sorted(set(globals()) | set(__all__))
