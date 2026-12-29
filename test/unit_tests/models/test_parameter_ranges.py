# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Every model declares the range of its parameters in their annotations, and
``track_model_init_kwargs`` refuses a value outside it before ``__init__`` runs."""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Annotated, Any, Literal, get_args, get_origin

import numpy as np
import pytest
from pydantic import PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    _EEG_PARAMS,
    OddInt,
    Probability,
    _range_validators,
    check_bounds,
    check_divisible,
    check_same_length,
    models_dict,
)
from test.unit_tests.models._fixtures import PARAMS, _get_signal_params


@PARAMS
def test_every_model_refuses_a_value_outside_its_range(
    model_name, required_params, signal_params
):
    def invalid_for(annotation: Any) -> Any:
        origin, args = get_origin(annotation), get_args(annotation)
        if origin is Literal:
            return "not-a-choice"
        if origin is Annotated:
            return math.nan if args[0] is float else -1
        bad = next((b for b in map(invalid_for, args) if b is not None), None)
        is_seq = isinstance(origin, type) and issubclass(origin, Sequence)
        return [bad] if is_seq and bad is not None else bad

    init = inspect.unwrap(models_dict[model_name].__init__)
    params = inspect.signature(init, eval_str=True).parameters
    validated = _range_validators(init)
    kwargs = _get_signal_params(signal_params, required_params)

    for name in validated:
        if name in _EEG_PARAMS:
            continue
        bad = invalid_for(params[name].annotation)
        assert bad is not None, f"{model_name}.{name} has a validator but no bad value"
        with pytest.raises(ValueError, match=f"{model_name}: invalid {name}="):
            models_dict[model_name](**{**kwargs, name: bad})


if TYPE_CHECKING:
    from nowhere import OnlyForTypeCheckers


class _Ranged(EEGModuleMixin, nn.Module):
    """Minimal model exercising every supported range annotation kind."""

    def __init__(
        self,
        n_outputs=None,
        n_chans=None,
        chs_info=None,
        n_times=None,
        input_window_seconds=None,
        sfreq=None,
        *,
        width: PositiveInt = 8,
        kernel_size: OddInt = 3,
        drop_prob: Probability = 0.0,
        strides: tuple[PositiveInt, ...] = (2, 1),
        dilations: Sequence[PositiveInt] = (1, 2),
        pooling: Literal["mean", "max"] = "mean",
        n_groups: PositiveInt | None = None,
    ):
        super().__init__(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times)
        self.strides = strides


class _Forwards(_Ranged):
    """Subclass forwarding kwargs to verify parent-class validation still runs."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class _UnresolvedAnnotation(EEGModuleMixin, nn.Module):
    """User model whose annotation is only defined under ``TYPE_CHECKING``."""

    def __init__(self, width: OnlyForTypeCheckers = 1):
        super().__init__()


@pytest.mark.parametrize("model_class", [_Ranged, _Forwards])
@pytest.mark.parametrize(
    "bad",
    [
        {"width": 0},
        {"width": 2.5},
        {"width": 8.0},
        {"width": True},
        {"width": "8"},
        {"width": None},
        {"kernel_size": 4},
        {"kernel_size": -1},
        {"drop_prob": 1.5},
        {"drop_prob": math.nan},
        {"strides": (2, 0)},
        {"dilations": np.array([1, 0])},
        {"pooling": "avg"},
        {"n_groups": 0},
        {"n_times": 0},
        {"n_chans": -1},
    ],
    ids=str,
)
def test_value_outside_its_range_is_refused(model_class, bad):
    param = next(iter(bad))
    with pytest.raises(ValueError, match=f"{model_class.__name__}: .*{param}="):
        model_class(**bad)


@pytest.mark.parametrize(
    "good",
    [
        {"width": np.int64(4)},
        {"n_times": 100.0},  # e.g. 4 * sfreq
        {"drop_prob": 1},
        {"drop_prob": np.float32(0.5)},
        {"strides": [2, 1]},
        {"dilations": np.array([1, 2])},
        {"n_groups": None},
    ],
    ids=str,
)
def test_value_inside_its_range_is_accepted(good):
    _Ranged(**good)


def test_value_reaches_the_model_unchanged():
    strides = [2, 1]
    assert _Ranged(strides=strides).strides is strides


def test_unresolved_annotation_does_not_break_a_model():
    _UnresolvedAnnotation(width=0)


@pytest.mark.parametrize(
    ("check", "kwargs", "expected"),
    [
        pytest.param(
            check_divisible,
            {"embed_dim": 64, "num_heads": 8, "factor": 2},
            nullcontext(),
            id="divisible-ok",
        ),
        pytest.param(
            check_divisible,
            {"embed_dim": 65, "num_heads": 8},
            pytest.raises(ValueError, match=r"embed_dim \(65\).*num_heads \(8\)"),
            id="divisible-fail",
        ),
        pytest.param(
            check_divisible,
            {"embed_dim": 24, "num_heads": 8, "factor": 2},
            pytest.raises(ValueError, match=r"embed_dim \(24\).*2 \* num_heads \(16\)"),
            id="divisible-factor-fail",
        ),
        pytest.param(
            check_same_length,
            {"widths": (1, 2), "strides": [1, 1]},
            nullcontext(),
            id="same-length-ok",
        ),
        pytest.param(
            check_same_length,
            {"widths": (1, 2), "strides": (1,)},
            pytest.raises(ValueError, match=r"widths \(2\), strides \(1\)"),
            id="same-length-fail",
        ),
        pytest.param(
            check_bounds,
            {"patch_size": 8, "n_times": 8},
            nullcontext(),
            id="bounds-le-ok",
        ),
        pytest.param(
            check_bounds,
            {"overlap": 7, "patch_size": 8, "strict": True},
            nullcontext(),
            id="bounds-lt-ok",
        ),
        pytest.param(
            check_bounds,
            {"patch_size": 9, "n_times": 8},
            pytest.raises(
                ValueError, match=r"patch_size \(9\) must be <= n_times \(8\)"
            ),
            id="bounds-le-fail",
        ),
        pytest.param(
            check_bounds,
            {"overlap": 8, "patch_size": 8, "strict": True},
            pytest.raises(
                ValueError, match=r"overlap \(8\) must be < patch_size \(8\)"
            ),
            id="bounds-lt-fail",
        ),
    ],
)
def test_relation_helpers(check, kwargs, expected):
    with expected:
        check(**kwargs)
