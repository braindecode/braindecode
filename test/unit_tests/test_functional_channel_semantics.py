from fractions import Fraction

import mne
import numpy as np
import pytest
import torch

from braindecode.functional.channel_semantics import (
    ChannelContrast,
    ChannelDerivationManifest,
    apply_channel_derivation,
    check_channel_derivation,
)


def manifest(channels, **kwargs):
    fields = {
        "acquisition_id": "recording-001",
        "timebase_id": "sample-zero-001",
        "sampling_rate_hz": "250",
        "unit": "uV",
    }
    fields.update(kwargs)
    return ChannelDerivationManifest(tuple(channels), **fields)


def diff(name, positive, negative):
    return ChannelContrast.difference(name, positive, negative)


def test_identical_declared_manifest_is_exact_identity():
    source = manifest([diff("A-R", "A", "R"), diff("B-R", "B", "R")])
    result = check_channel_derivation(source, source)
    assert result.status == "EXACT"
    assert result.matrix == ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))


def test_common_reference_cancellation_is_exactly_reconstructible():
    source = manifest([diff("Fp1-Ref", "Fp1", "Ref"), diff("F7-Ref", "F7", "Ref")])
    target = manifest([diff("Fp1-F7", "Fp1", "F7")])
    result = check_channel_derivation(source, target)
    assert result.status == "TRANSFORMABLE"
    assert result.matrix == ((Fraction(1), Fraction(-1)),)


def test_two_hop_bipolar_chain_is_reconstructible():
    source = manifest([diff("A-B", "A", "B"), diff("B-C", "B", "C")])
    target = manifest([diff("A-C", "A", "C")])
    assert check_channel_derivation(source, target).matrix == ((Fraction(1), Fraction(1)),)


def test_polarity_reversal_is_explicit_not_silent():
    source = manifest([diff("A-B", "A", "B")])
    target = manifest([diff("B-A", "B", "A")])
    result = check_channel_derivation(source, target)
    assert result.status == "TRANSFORMABLE"
    assert result.matrix == ((Fraction(-1),),)


@pytest.mark.parametrize(
    "source,target",
    [
        (
            [diff("A-B", "A", "B")],
            [diff("A-R", "A", "R")],
        ),
        (
            [diff("A-R1", "A", "R1")],
            [diff("A-R2", "A", "R2")],
        ),
        (
            [diff("A-B", "A", "B"), diff("B-C", "B", "C")],
            [diff("C-R", "C", "R")],
        ),
    ],
)
def test_unreconstructible_voltage_contrasts_are_rejected(source, target):
    result = check_channel_derivation(manifest(source), manifest(target))
    assert result.status == "INCOMPATIBLE"
    assert result.matrix is None


def test_channel_name_is_never_used_to_infer_physical_derivation():
    source = manifest([ChannelContrast.unknown("A-B")])
    target = manifest([diff("A-B", "A", "B")])
    result = check_channel_derivation(source, target)
    assert result.status == "UNKNOWN"
    assert result.matrix is None


@pytest.mark.parametrize(
    "field",
    ["acquisition_id", "timebase_id", "sampling_rate_hz", "unit"],
)
def test_missing_provenance_fails_closed_as_unknown(field):
    source = manifest([diff("A-R", "A", "R")], **{field: None})
    target = manifest([diff("A-R", "A", "R")])
    assert check_channel_derivation(source, target).status == "UNKNOWN"


def test_different_acquisition_or_timebase_is_incompatible():
    source = manifest([diff("A-R", "A", "R")])
    assert check_channel_derivation(
        source, manifest([diff("A-R", "A", "R")], acquisition_id="other")
    ).status == "INCOMPATIBLE"
    assert check_channel_derivation(
        source, manifest([diff("A-R", "A", "R")], timebase_id="other")
    ).status == "INCOMPATIBLE"


def test_sampling_rate_mismatch_does_not_trigger_implicit_resampling():
    source = manifest([diff("A-R", "A", "R")], sampling_rate_hz="250")
    target = manifest([diff("A-R", "A", "R")], sampling_rate_hz="256")
    result = check_channel_derivation(source, target)
    assert result.status == "INCOMPATIBLE"
    assert "no implicit resampling" in result.reason


def test_unit_conversion_is_an_explicit_rational_mapping():
    source = manifest([diff("A-R", "A", "R")], unit="mV")
    target = manifest([diff("A-R", "A", "R")], unit="uV")
    result = check_channel_derivation(source, target)
    assert result.status == "TRANSFORMABLE"
    assert result.matrix == ((Fraction(1000),),)


def test_duplicate_channel_names_and_invalid_contrasts_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        manifest([diff("A-R", "A", "R"), diff("A-R", "A", "R")])
    with pytest.raises(ValueError, match="reference-invariant"):
        manifest([ChannelContrast("A", (("A", 1),))])
    with pytest.raises(TypeError, match="decimal string"):
        manifest([ChannelContrast("A-R", (("A", 0.1), ("R", -0.1)))])


def test_exact_transform_applies_to_batch_and_preserves_autograd():
    matrix = ((Fraction(1), Fraction(-1)),)
    samples = torch.tensor(
        [[[10.0, 20.0], [3.0, 4.0]], [[5.0, 8.0], [2.0, 1.0]]],
        requires_grad=True,
    )
    result = apply_channel_derivation(matrix, samples)
    torch.testing.assert_close(result, torch.tensor([[[7.0, 16.0]], [[3.0, 7.0]]]))
    result.sum().backward()
    torch.testing.assert_close(samples.grad, torch.tensor([[[1.0, 1.0], [-1.0, -1.0]]] * 2))


def test_transform_rejects_ragged_matrix_and_wrong_channel_dimension():
    with pytest.raises(ValueError, match="rectangular"):
        apply_channel_derivation(((Fraction(1),), (Fraction(1), Fraction(1))), torch.ones(2, 5))
    with pytest.raises(ValueError, match="expects 2 source channels"):
        apply_channel_derivation(
            ((Fraction(1), Fraction(-1)),), torch.ones(3, 5)
        )


def test_randomized_exact_linear_combinations_reconstruct():
    import random

    rng = random.Random(20261217)
    for trial in range(100):
        source_rows = []
        for index in range(6):
            coefficients = [rng.randint(-2, 2) for _ in range(5)]
            if not any(coefficients):
                coefficients[0] = 1
            terms = tuple(
                (f"E{electrode}", value)
                for electrode, value in enumerate(coefficients)
                if value
            ) + (("REF", -sum(coefficients)),)
            source_rows.append(ChannelContrast(f"source-{index}", terms))

        weights = [rng.randint(-2, 2) for _ in source_rows]
        target_coefficients = [
            sum(weight * row.coefficients().get(f"E{electrode}", Fraction()) for weight, row in zip(weights, source_rows, strict=True))
            for electrode in range(5)
        ]
        if not any(target_coefficients):
            continue
        target_terms = tuple(
            (f"E{electrode}", value)
            for electrode, value in enumerate(target_coefficients)
            if value
        ) + (("REF", -sum(target_coefficients)),)
        target = ChannelContrast("target", target_terms)
        result = check_channel_derivation(manifest(source_rows), manifest([target]))
        assert result.status == "TRANSFORMABLE", trial
        assert result.matrix is not None
        reconstructed = {}
        for coefficient, channel in zip(result.matrix[0], source_rows, strict=True):
            for electrode, value in channel.coefficients().items():
                reconstructed[electrode] = reconstructed.get(electrode, Fraction()) + coefficient * value
        assert {key: value for key, value in reconstructed.items() if value} == target.coefficients(), trial


def test_transform_rejects_integer_samples_to_avoid_fraction_truncation():
    with pytest.raises(ValueError, match="floating-point dtype"):
        apply_channel_derivation(((Fraction(1, 2),),), torch.ones(1, 4, dtype=torch.int64))


@pytest.mark.parametrize("field", ["acquisition_id", "timebase_id"])
@pytest.mark.parametrize("value", ["", "   ", 123])
def test_provenance_identifiers_must_be_non_empty_strings(field, value):
    with pytest.raises(ValueError, match=f"{field} must be a non-empty string"):
        manifest([diff("A-R", "A", "R")], **{field: value})


@pytest.mark.parametrize("field", ["acquisition_id", "timebase_id"])
def test_missing_provenance_identifier_is_unknown(field):
    source = manifest([diff("A-R", "A", "R")], **{field: None})
    target = manifest([diff("A-R", "A", "R")])
    result = check_channel_derivation(source, target)
    assert result.status == "UNKNOWN"
    assert result.matrix is None



def test_channel_permutation_is_an_explicit_exact_mapping():
    source = manifest([diff("A-R", "A", "R"), diff("B-R", "B", "R")])
    target = manifest([diff("B-R", "B", "R"), diff("A-R", "A", "R")])
    result = check_channel_derivation(source, target)
    assert result.status == "TRANSFORMABLE"
    assert result.matrix == ((Fraction(0), Fraction(1)), (Fraction(1), Fraction(0)))


def test_transform_matches_mne_bipolar_reference_on_synthetic_waveforms():
    rng = np.random.default_rng(42)
    samples = rng.normal(0.0, 1e-5, (2, 128))
    raw = mne.io.RawArray(
        samples,
        mne.create_info(["A-Ref", "B-Ref"], 250.0, ch_types="eeg"),
        verbose=False,
    )
    expected = mne.set_bipolar_reference(
        raw, anode="A-Ref", cathode="B-Ref", copy=True, verbose=False
    ).get_data()[-1]
    source = manifest([diff("A-Ref", "A", "Ref"), diff("B-Ref", "B", "Ref")])
    target = manifest([diff("A-B", "A", "B")])
    result = check_channel_derivation(source, target)
    actual = apply_channel_derivation(result.matrix, torch.from_numpy(samples)).numpy()[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-18)
