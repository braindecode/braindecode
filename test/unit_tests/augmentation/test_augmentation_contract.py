# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Catalog-wide runtime and reproducibility contracts for ``braindecode.augmentation``."""

from __future__ import annotations

import inspect

import pytest
import torch
from pydantic import PositiveInt

from braindecode import augmentation
from braindecode._validation import Probability, validate_ranges
from braindecode.augmentation.base import Transform

_CH_NAMES = ("Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2")
_POS_MATRIX = torch.randn(3, len(_CH_NAMES), generator=torch.Generator().manual_seed(0))

# Minimal valid constructor kwargs for every Transform in braindecode.augmentation.
_TRANSFORM_CASES = [
    ("AmplitudeScale", {"probability": 1.0}),
    ("BandRotation", {"probability": 1.0, "num_bands": 2, "electrodes_per_band": 4}),
    ("BandstopFilter", {"probability": 1.0, "sfreq": 100.0}),
    ("ChannelsDropout", {"probability": 1.0}),
    ("ChannelsReref", {"probability": 1.0}),
    ("ChannelsShuffle", {"probability": 1.0}),
    ("ChannelsSymmetry", {"probability": 1.0, "ordered_ch_names": _CH_NAMES}),
    ("Compose", {"transforms": [augmentation.IdentityTransform()]}),
    ("CutMix", {"alpha": 0.5}),
    ("FTSurrogate", {"probability": 1.0}),
    ("FrequencyShift", {"probability": 1.0, "sfreq": 100.0}),
    ("GaussianNoise", {"probability": 1.0}),
    ("IdentityTransform", {"probability": 1.0}),
    ("LabelSmoothing", {"epsilon": 0.1, "num_classes": 3}),
    ("MaskEncoding", {"probability": 1.0}),
    ("Mixup", {"alpha": 0.5}),
    ("SegmentationReconstruction", {"probability": 1.0, "n_segments": 4}),
    (
        "SensorsRotation",
        {"probability": 1.0, "sensors_positions_matrix": _POS_MATRIX},
    ),
    ("SensorsXRotation", {"probability": 1.0, "ordered_ch_names": _CH_NAMES}),
    ("SensorsYRotation", {"probability": 1.0, "ordered_ch_names": _CH_NAMES}),
    ("SensorsZRotation", {"probability": 1.0, "ordered_ch_names": _CH_NAMES}),
    ("SignFlip", {"probability": 1.0}),
    ("SmoothTimeMask", {"probability": 1.0, "mask_len_samples": 10}),
    ("TimeReverse", {"probability": 1.0}),
    ("TrivialAugment", {"probability": 1.0, "sfreq": 100.0}),
]


def test_all_public_transforms_are_covered():
    public = {
        name
        for name in augmentation.__all__
        if inspect.isclass(obj := getattr(augmentation, name))
        and issubclass(obj, Transform)
        and obj is not Transform
    }
    covered = {name for name, _ in _TRANSFORM_CASES}
    assert public == covered


@pytest.mark.parametrize(
    ("name", "kwargs"), _TRANSFORM_CASES, ids=[name for name, _ in _TRANSFORM_CASES]
)
def test_transform_runtime_and_reproducibility_contract(name, kwargs):
    cls = getattr(augmentation, name)
    sig = inspect.signature(cls.__init__).parameters
    x = torch.randn(4, len(_CH_NAMES), 200)
    y = torch.tensor([0, 1, 2, 0])

    # 1. p=0 is exact identity when transform accepts probability.
    if "probability" in sig:
        t0 = cls(**{**kwargs, "probability": 0.0})
        x0, y0 = t0(x.clone(), y.clone())
        assert torch.equal(x0, x)
        assert torch.equal(y0, y)

    # 2. Runs finite, preserves X shape/dtype/device on batch and batch_size=1.
    kw = {**kwargs, "random_state": 42} if "random_state" in sig else kwargs
    t1 = cls(**kw)
    x_out, y_out = t1(x.clone(), y.clone())
    assert x_out.shape == x.shape
    assert x_out.dtype == x.dtype
    assert x_out.device == x.device
    assert torch.isfinite(x_out).all()

    if name not in {"CutMix", "Mixup"}:
        x1, _ = t1(x[:1].clone(), y[:1].clone())
        assert x1.shape == x[:1].shape
        assert torch.isfinite(x1).all()

    # 3. Seeded reproducibility: two instances with same random_state match.
    if "random_state" in sig:
        t_a = cls(**{**kwargs, "random_state": 7})
        t_b = cls(**{**kwargs, "random_state": 7})
        xa, ya = t_a(x.clone(), y.clone())
        xb, yb = t_b(x.clone(), y.clone())
        assert torch.equal(xa, xb)
        if isinstance(ya, torch.Tensor):
            assert torch.equal(ya, yb)


def test_validate_ranges_decorator_and_transform_subclass():
    @validate_ranges
    def _fn(n: PositiveInt, p: Probability = 0.5):
        return n, p

    assert _fn(4, 0.2) == (4, 0.2)
    with pytest.raises(ValueError, match="invalid n=0"):
        _fn(0)
    with pytest.raises(ValueError, match="invalid p=1.5"):
        _fn(4, 1.5)

    class _CustomTransform(Transform):
        def __init__(self, probability: Probability = 1.0, width: PositiveInt = 4):
            super().__init__(probability=probability)
            self.width = width

        operation = staticmethod(lambda X, y: (X, y))

    assert _CustomTransform(0.5, 8).width == 8
    with pytest.raises(ValueError, match="_CustomTransform: invalid width=0"):
        _CustomTransform(0.5, 0)
    with pytest.raises(ValueError, match="_CustomTransform: invalid probability=2.0"):
        _CustomTransform(2.0, 4)
