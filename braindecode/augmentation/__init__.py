"""Utilities for data augmentation."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import functional
    from .base import AugmentedDataLoader, Compose, IdentityTransform, Transform
    from .transforms import (
        AmplitudeScale,
        BandRotation,
        BandstopFilter,
        ChannelsDropout,
        ChannelsReref,
        ChannelsShuffle,
        ChannelsSymmetry,
        CutMix,
        FrequencyShift,
        FTSurrogate,
        GaussianNoise,
        LabelSmoothing,
        MaskEncoding,
        Mixup,
        SegmentationReconstruction,
        SensorsRotation,
        SensorsXRotation,
        SensorsYRotation,
        SensorsZRotation,
        SignFlip,
        SmoothTimeMask,
        TimeReverse,
        TrivialAugment,
    )
else:
    from braindecode._lazy import lazy_getattr, type_checking_imports

    _LAZY = type_checking_imports(__name__, __spec__)
    __all__ = list(_LAZY)

    def __getattr__(name):
        return lazy_getattr(__name__, name, _LAZY, globals())

    def __dir__():
        return sorted(set(globals()) | set(__all__))
