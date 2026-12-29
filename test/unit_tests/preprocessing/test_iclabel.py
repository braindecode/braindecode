"""Component scoring is separate from fitting ICA or modifying Raw."""

import numpy as np
import pytest
import torch

from braindecode.preprocessing import ICLabel


@pytest.mark.parametrize("variant", ["default", "lite", "beta"])
def test_iclabel_component_order_and_views(variant):
    rng = np.random.default_rng(0)
    topo = rng.normal(size=(32, 32, 1, 3))
    vectors = [
        rng.normal(size=(1, 100, 1, 3)) for _ in range(2 if variant == "default" else 1)
    ]
    model = ICLabel(variant)
    scores = model.predict_proba(topo, *vectors)
    assert list(scores) == [
        "Brain",
        "Muscle",
        "Eye",
        "Heart",
        "Line Noise",
        "Channel Noise",
        "Other",
    ]
    np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-6)
    # Reversing order, changing polarity and mirroring preserve each component.
    for i in (2, 1, 0):
        single = model.predict_proba(
            -topo[:, ::-1, :, i : i + 1], *(x[..., i : i + 1] for x in vectors)
        )
        np.testing.assert_allclose(scores.iloc[i], single.iloc[0], atol=1e-6)


def test_iclabel_rejects_incompatible_features():
    topo = torch.zeros(2, 1, 32, 32)
    psd = torch.zeros(2, 1, 1, 100)
    singleton = np.zeros((32, 32, 1, 1))[..., ::-1]
    ICLabel("lite").predict_proba(singleton, np.zeros((1, 100, 1, 1)))
    with pytest.raises(ValueError, match="variant"):
        ICLabel("unknown")
    model = ICLabel()
    with pytest.raises(ValueError, match="autocorr"):
        model(topo, psd)
    with pytest.raises(ValueError, match="autocorr"):
        ICLabel("lite")(topo, psd, psd)
    with pytest.raises(ValueError, match="topo"):
        model(topo[:, :, :-1], psd, psd)
    with pytest.raises(ValueError, match="nonempty"):
        model(topo[:0], psd[:0], psd[:0])
    with pytest.raises(ValueError, match="matching"):
        model(topo, psd, psd[:1])


@pytest.mark.parametrize("value", [np.nan, np.inf, 1j, 1e60])
def test_iclabel_rejects_invalid_array_values(value):
    with pytest.raises(ValueError, match="finite"):
        ICLabel("lite").predict_proba(
            np.full((32, 32, 1, 1), value), np.zeros((1, 100, 1, 1))
        )
