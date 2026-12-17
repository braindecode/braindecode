"""Physical channel-derivation compatibility for pretrained EEG inputs.

Channel names and tensor shapes do not establish that two EEG channels measure
the same voltage contrast. This module provides a conservative, metadata-only
preflight: it proves an exact rational linear mapping only when both manifests
declare the same acquisition, sample timebase, sampling rate, physical units,
and electrode-potential derivations.

It does not infer missing metadata, interpolate, resample, or establish
statistical equivalence of real recordings.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import torch
from torch import Tensor

ChannelStatus = Literal["EXACT", "TRANSFORMABLE", "INCOMPATIBLE", "UNKNOWN"]
VoltageUnit = Literal["V", "mV", "uV"]

_UNIT_IN_VOLTS = {
    "V": Fraction(1),
    "mV": Fraction(1, 1_000),
    "uV": Fraction(1, 1_000_000),
}


def _as_fraction(value: int | str | Fraction, name: str) -> Fraction:
    """Parse exact rational metadata without silently accepting binary floats."""
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{name} must be an int, decimal string, or Fraction")
    try:
        result = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"{name} must be a finite rational value") from exc
    return result


@dataclass(frozen=True)
class ChannelContrast:
    """One channel as a reference-invariant linear contrast of electrode potentials.

    terms=None means the physical derivation is undocumented. A known
    derivation must have non-empty electrode identifiers and coefficients that
    sum to zero, e.g. A-B is ((A, 1), (B, -1)).
    """

    name: str
    terms: tuple[tuple[str, int | str | Fraction], ...] | None

    def coefficients(self) -> dict[str, Fraction] | None:
        if not self.name:
            raise ValueError("channel names must be non-empty")
        if self.terms is None:
            return None
        if not self.terms:
            raise ValueError(f"channel {self.name!r} must declare at least one electrode term")
        result: dict[str, Fraction] = {}
        for electrode, coefficient in self.terms:
            if not isinstance(electrode, str) or not electrode.strip():
                raise ValueError("electrode identifiers must be non-empty strings")
            value = _as_fraction(coefficient, f"coefficient for {self.name}")
            result[electrode] = result.get(electrode, Fraction()) + value
        result = {key: value for key, value in result.items() if value}
        if not result or sum(result.values(), Fraction()) != 0:
            raise ValueError(
                f"channel {self.name!r} must be a non-zero reference-invariant voltage contrast"
            )
        return result

    @classmethod
    def difference(cls, name: str, positive: str, negative: str) -> ChannelContrast:
        """Create the explicit derivation V(positive) - V(negative)."""
        if not positive or not negative or positive == negative:
            raise ValueError("a voltage difference needs distinct non-empty electrodes")
        return cls(name, ((positive, 1), (negative, -1)))

    @classmethod
    def unknown(cls, name: str) -> ChannelContrast:
        """Declare a channel whose name is known but physical derivation is not."""
        return cls(name, None)


@dataclass(frozen=True)
class ChannelDerivationManifest:
    """Acquisition-side provenance needed to compare physical channel semantics."""

    channels: tuple[ChannelContrast, ...]
    acquisition_id: str | None
    timebase_id: str | None
    sampling_rate_hz: int | str | Fraction | None
    unit: VoltageUnit | None

    def __post_init__(self) -> None:
        if not self.channels:
            raise ValueError("a channel manifest must contain at least one channel")
        names = [channel.name for channel in self.channels]
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("channel names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError("channel names must be unique")
        for field_name in ("acquisition_id", "timebase_id"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field_name} must be a non-empty string when provided")
        for channel in self.channels:
            channel.coefficients()
        if self.sampling_rate_hz is not None:
            rate = _as_fraction(self.sampling_rate_hz, "sampling_rate_hz")
            if rate <= 0:
                raise ValueError("sampling_rate_hz must be positive")
        if self.unit is not None and self.unit not in _UNIT_IN_VOLTS:
            raise ValueError(f"unsupported voltage unit: {self.unit!r}")


@dataclass(frozen=True)
class ChannelCompatibility:
    """Result of an exact physical channel-derivation preflight.

    matrix has shape (target_channels, source_channels). Its entries are exact
    fractions.Fraction values. It is populated only for EXACT or TRANSFORMABLE.
    """

    status: ChannelStatus
    reason: str
    matrix: tuple[tuple[Fraction, ...], ...] | None


def _source_basis(
    rows: list[list[Fraction]],
) -> dict[int, tuple[list[Fraction], list[Fraction]]]:
    """Build one exact row-echelon basis and retain recipes in source-row space."""
    basis: dict[int, tuple[list[Fraction], list[Fraction]]] = {}
    n_source = len(rows)
    for source_index, row in enumerate(rows):
        residual = list(row)
        recipe = [Fraction(int(index == source_index)) for index in range(n_source)]
        for pivot in sorted(basis):
            factor = residual[pivot]
            if factor:
                basis_row, basis_recipe = basis[pivot]
                residual = [
                    left - factor * right
                    for left, right in zip(residual, basis_row, strict=True)
                ]
                recipe = [
                    left - factor * right
                    for left, right in zip(recipe, basis_recipe, strict=True)
                ]
        pivot = next((index for index, value in enumerate(residual) if value), None)
        if pivot is not None:
            scale = residual[pivot]
            basis[pivot] = (
                [value / scale for value in residual],
                [value / scale for value in recipe],
            )
    return basis


def _solve_in_basis(
    basis: dict[int, tuple[list[Fraction], list[Fraction]]],
    target: list[Fraction],
    n_source: int,
) -> list[Fraction] | None:
    """Express a target contrast in the precomputed source basis, if possible."""
    residual = list(target)
    recipe = [Fraction() for _ in range(n_source)]
    for pivot in sorted(basis):
        factor = residual[pivot]
        if factor:
            basis_row, basis_recipe = basis[pivot]
            residual = [
                left - factor * right
                for left, right in zip(residual, basis_row, strict=True)
            ]
            recipe = [
                left + factor * right
                for left, right in zip(recipe, basis_recipe, strict=True)
            ]
    return recipe if not any(residual) else None


def check_channel_derivation(
    source: ChannelDerivationManifest,
    target: ChannelDerivationManifest,
) -> ChannelCompatibility:
    """Check whether target channels are exactly reconstructible from source channels.

    Names are never parsed to infer electrode identity. Only explicit
    ChannelContrast.terms are used. A mapping is authorized only when both
    manifests share acquisition ID, sample-timebase ID, exact sampling rate,
    and known voltage units. Different sample rates require an explicit
    resampling operation outside this function.
    """
    provenance = (
        source.acquisition_id,
        target.acquisition_id,
        source.timebase_id,
        target.timebase_id,
        source.sampling_rate_hz,
        target.sampling_rate_hz,
        source.unit,
        target.unit,
    )
    if any(value is None for value in provenance):
        return ChannelCompatibility(
            "UNKNOWN",
            "acquisition, timebase, sampling-rate, and unit provenance are required",
            None,
        )
    if source.acquisition_id != target.acquisition_id or source.timebase_id != target.timebase_id:
        return ChannelCompatibility("INCOMPATIBLE", "acquisition or sample timebase differs", None)
    if _as_fraction(source.sampling_rate_hz, "source sampling rate") != _as_fraction(
        target.sampling_rate_hz, "target sampling rate"
    ):
        return ChannelCompatibility(
            "INCOMPATIBLE", "sampling rates differ; no implicit resampling", None
        )

    source_rows = [channel.coefficients() for channel in source.channels]
    target_rows = [channel.coefficients() for channel in target.channels]
    if any(row is None for row in (*source_rows, *target_rows)):
        return ChannelCompatibility(
            "UNKNOWN", "at least one physical channel derivation is undocumented", None
        )

    source_maps = [row for row in source_rows if row is not None]
    target_maps = [row for row in target_rows if row is not None]
    electrodes = sorted({electrode for row in (*source_maps, *target_maps) for electrode in row})
    source_matrix = [
        [row.get(electrode, Fraction()) for electrode in electrodes] for row in source_maps
    ]
    target_matrix = [
        [row.get(electrode, Fraction()) for electrode in electrodes] for row in target_maps
    ]

    unit_scale = _UNIT_IN_VOLTS[source.unit] / _UNIT_IN_VOLTS[target.unit]
    basis = _source_basis(source_matrix)
    transform: list[tuple[Fraction, ...]] = []
    for target_row in target_matrix:
        coefficients = _solve_in_basis(basis, target_row, len(source_maps))
        if coefficients is None:
            return ChannelCompatibility(
                "INCOMPATIBLE",
                "at least one target voltage contrast is outside the source signal span",
                None,
            )
        transform.append(tuple(value * unit_scale for value in coefficients))

    identity = (
        source.unit == target.unit
        and len(source.channels) == len(target.channels)
        and all(
            left.name == right.name and left.coefficients() == right.coefficients()
            for left, right in zip(source.channels, target.channels, strict=True)
        )
    )
    return ChannelCompatibility(
        "EXACT" if identity else "TRANSFORMABLE",
        "identity" if identity else "explicit exact rational voltage-contrast mapping",
        tuple(transform),
    )


def apply_channel_derivation(
    matrix: tuple[tuple[Fraction, ...], ...], samples: Tensor
) -> Tensor:
    """Apply an explicit mapping to (..., source_channels, time) EEG samples.

    The operation preserves autograd and the input tensor's device/dtype. It
    accepts 2-D (C, T) or 3-D (B, C, T) samples.
    """
    if not samples.is_floating_point():
        raise ValueError("samples must use a floating-point dtype")
    if samples.ndim not in (2, 3):
        raise ValueError(
            f"samples must have shape (C, T) or (B, C, T), got {tuple(samples.shape)}"
        )
    if samples.shape[-1] == 0:
        raise ValueError("samples must contain at least one time point")
    if not matrix or not matrix[0]:
        raise ValueError("the channel transform must be non-empty")
    n_source = len(matrix[0])
    if any(len(row) != n_source for row in matrix):
        raise ValueError("the channel transform must be rectangular")
    if samples.shape[-2] != n_source:
        raise ValueError(
            f"transform expects {n_source} source channels, got {samples.shape[-2]}"
        )
    weights = torch.tensor(
        [[float(value) for value in row] for row in matrix],
        dtype=samples.dtype,
        device=samples.device,
    )
    return torch.matmul(weights, samples)
