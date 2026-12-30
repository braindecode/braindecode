# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Shared parameter-range and relation validation for Braindecode."""

from __future__ import annotations

import inspect
from collections.abc import Collection, Sequence
from functools import wraps
from typing import Annotated, Any, Callable, Literal, get_args, get_origin

import numpy as np
import pydantic


def _check_odd(value: int) -> int:
    if value % 2 == 0:
        raise ValueError("Input should be odd")
    return value


# Ranges for parameter annotations, next to those of pydantic
# (PositiveInt, NonNegativeInt, PositiveFloat, NonNegativeFloat).
Probability = Annotated[float, pydantic.Field(ge=0, le=1)]
Fraction = Annotated[float, pydantic.Field(ge=0, lt=1)]
OddInt = Annotated[pydantic.PositiveInt, pydantic.AfterValidator(_check_odd)]
# One size per stage: a non-empty sequence of positive integers.
Sizes = Annotated[Sequence[pydantic.PositiveInt], pydantic.Field(min_length=1)]

_ADAPTER_CONFIG = pydantic.ConfigDict(arbitrary_types_allowed=True)
_ADAPTER_CACHE: dict[Any, pydantic.TypeAdapter] = {}
_RANGE_VALIDATORS: dict[Callable, dict[str, pydantic.TypeAdapter]] = {}


def _get_adapter(annotation: Any) -> pydantic.TypeAdapter:
    try:
        adapter = _ADAPTER_CACHE.get(annotation)
    except TypeError:
        return pydantic.TypeAdapter(annotation, config=_ADAPTER_CONFIG)
    if adapter is None:
        adapter = _ADAPTER_CACHE[annotation] = pydantic.TypeAdapter(
            annotation, config=_ADAPTER_CONFIG
        )
    return adapter


def _has_range(annotation: Any) -> bool:
    return get_origin(annotation) in (Annotated, Literal) or any(
        _has_range(arg) for arg in get_args(annotation)
    )


def check_ranges(
    init: Callable,
    arguments: dict[str, Any],
    owner: str,
    *,
    allow_whole_float: Collection[str] = (),
) -> None:
    """Raise a ``ValueError`` for an argument outside the range ``init`` declares."""
    validators = _RANGE_VALIDATORS.get(init)
    if validators is None:
        try:
            parameters = inspect.signature(init, eval_str=True).parameters
        except (NameError, AttributeError):
            # A user subclass may import annotations for type checkers only.
            parameters = {}

        validators = _RANGE_VALIDATORS[init] = {
            name: _get_adapter(param.annotation)
            for name, param in parameters.items()
            if _has_range(param.annotation)
        }

    for name, validator in validators.items():
        value = arguments[name]
        try:
            valid = validator.validate_python(
                value.tolist() if isinstance(value, np.ndarray) else value
            )
        except pydantic.ValidationError as error:
            reasons = "; ".join(dict.fromkeys(e["msg"] for e in error.errors()))
        else:
            # pydantic reads True, "8" and 8.0 as the integer 8. Only parameters
            # listed in ``allow_whole_float`` accept a whole float (e.g. 4 * sfreq).
            coerced: tuple[type, ...] = (bool, str)
            if type(valid) is int and name not in allow_whole_float:
                coerced = (bool, str, float)
            if type(valid) not in (int, float) or not isinstance(value, coerced):
                continue
            reasons = f"Input should be a number of type {type(valid).__name__}"
        raise ValueError(f"{owner}: invalid {name}={value!r}. {reasons}.")


def validate_ranges(fn: Callable) -> Callable:
    """Wrap a function or ``__init__`` so annotated parameter ranges are checked."""
    sig = inspect.signature(fn)

    @wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        owner = (
            type(bound.arguments["self"]).__name__
            if "self" in bound.arguments
            else fn.__qualname__
        )
        check_ranges(fn, bound.arguments, owner)
        return fn(*args, **kwargs)

    return wrapped


def check_divisible(*, factor: int = 1, **sizes: int) -> None:
    """Raise a ``ValueError`` unless the first size is a multiple of ``factor``
    times the second: ``check_divisible(embed_dim=embed_dim, num_heads=num_heads)``."""
    (name, size), (divisor_name, divisor) = sizes.items()
    if size % (factor * divisor):
        prefix = f"{factor} * " if factor != 1 else ""
        raise ValueError(
            f"{name} ({size}) must be divisible by "
            f"{prefix}{divisor_name} ({factor * divisor})."
        )


def check_same_length(**sequences: Sequence) -> None:
    """Raise a ``ValueError`` unless all the sequences have the same length."""
    if len({len(sequence) for sequence in sequences.values()}) > 1:
        lengths = ", ".join(f"{name} ({len(s)})" for name, s in sequences.items())
        raise ValueError(f"These must have the same length: {lengths}.")


def check_bounds(*, strict: bool = False, **pair: float) -> None:
    """Raise a ``ValueError`` unless the first value is <= (or <) the second:
    ``check_bounds(patch_size=patch_size, n_times=self.n_times)``."""
    (low_name, low), (high_name, high) = pair.items()
    if (low >= high) if strict else (low > high):
        op = "<" if strict else "<="
        raise ValueError(f"{low_name} ({low}) must be {op} {high_name} ({high}).")


def check_random_state(
    seed: int | np.integer | np.random.RandomState | None,
) -> np.random.RandomState:
    """Turn *seed* into a ``np.random.RandomState`` without importing ``sklearn``."""
    if seed is None or seed is np.random:
        return np.random.mtrand._rand  # type: ignore[attr-defined]
    if isinstance(seed, (int, np.integer)) and not isinstance(seed, bool):
        return np.random.RandomState(seed)
    if isinstance(seed, np.random.RandomState):
        return seed
    raise ValueError(
        f"{seed!r} cannot be used to seed a numpy.random.RandomState instance"
    )
