# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""MINDEEG against the authors' model, monopolar/bipolar geometry resolution,
window padding/cropping, construction guards, reset_parameters, and Hub
checkpoint loading. Shared contracts live in the common model test files."""

from __future__ import annotations

import hashlib
import json
import warnings

import numpy as np
import pytest
import torch

from braindecode.models import MINDEEG

_CHS = [{"ch_name": name, "kind": "eeg"} for name in ("C3", "C3-A2", "T1")]
_SMALL = dict(
    chs_info=_CHS,
    n_outputs=2,
    sfreq=200.0,
    embed_dim=16,
    depth=2,
    num_heads=2,
    head_dim=8,
    mlp_dim_ratio=2.0,
    patch_size=16,
    patch_overlap=4,
    geometry_hidden_dim=12,
    channel_system="10-20",
)


def _model(**kwargs) -> MINDEEG:
    """Small deterministic MINDEEG whose state_dict tensors are sines by name."""
    model = MINDEEG(**{**_SMALL, **kwargs}).eval()
    model.load_state_dict(
        {
            key: (
                0.3
                * torch.sin(0.7 * torch.arange(value.numel(), dtype=torch.float32) + i)
            ).reshape(value.shape)
            for i, (key, value) in enumerate(sorted(model.state_dict().items()))
        }
    )
    return model


def _window(n_times: int = 44) -> torch.Tensor:
    return 3.0 * torch.sin(0.23 * torch.arange(3.0 * n_times)).reshape(1, 3, n_times)


# fmt: off
@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (
            {"rotary_fraction": 1.0, "pooling": "attention"},
            [
                -0.089222, -0.015306, 0.232472, 0.005894, 0.251967, -0.144727,
                -0.363303, -0.723679, -0.43316, -0.074957, 0.036266, 0.09903,
                0.02151, 0.323273, -0.130797, -0.388784,
            ],
        ),
        (
            {"rotary_fraction": 0.5, "pooling": "mean"},
            [
                -0.258885, -0.437553, 0.058288, -0.121514, 0.170113, 0.318619,
                -0.11632, -0.247349, -0.831344, -0.269752, -0.40577, 0.005082,
                -0.091284, 0.188987, 0.307805, -0.114445,
            ],
        ),
    ],
    ids=["attention", "half_rope_mean"],
)
# fmt: on
def test_mindeeg_matches_the_reference(kwargs, expected):
    """Pooled features match ``MINDEncoder`` and ``MIND.extract_features`` of
    ``OrangeP0P/mind-eeg`` at 6b254e0 on monopolar, bipolar and overlay channels."""
    model = _model(**kwargs)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        out = model(_window(44), return_features=True)
    # 44 samples cropped to 3 overlapping patches of 16 with step 12 (40 samples)
    assert out["tokens"].shape == (1, 3, 3, 16)
    torch.testing.assert_close(
        out["features"][0], torch.tensor(expected), rtol=0, atol=1e-6
    )


def test_mindeeg_bipolar_direction_and_channel_resolution():
    """Swapping bipolar endpoints negates span and regional orientation while
    preserving midpoint and coverage; EDF aliases and custom 3D locs resolve."""
    forward_model = _model(
        chs_info=[{"ch_name": "C3-A2"}, {"ch_name": "10-5:Fp1"}, {"ch_name": "Custom", "loc": np.array([0.04, 0.06, 0.09, *([0.0] * 9)])}],
    )
    reverse_model = MINDEEG(
        **{
            **_SMALL,
            "chs_info": [{"ch_name": "A2-C3"}, {"ch_name": "EEG fp1-REF"}, {"ch_name": "Custom", "loc": np.array([0.04, 0.06, 0.09, *([0.0] * 9)])}],
        }
    ).eval()
    reverse_model.load_state_dict(forward_model.state_dict())

    fwd_geo = forward_model.encoder.channel_geometry
    rev_geo = reverse_model.encoder.channel_geometry

    # Bipolar C3-A2 vs A2-C3: same center, flag=1, coverage; opposite span and diff
    torch.testing.assert_close(fwd_geo[0, :3], rev_geo[0, :3])
    torch.testing.assert_close(fwd_geo[0, 3:6], -rev_geo[0, 3:6])
    assert fwd_geo[0, 6].item() == 1.0 == rev_geo[0, 6].item()
    torch.testing.assert_close(fwd_geo[0, 7:15], rev_geo[0, 7:15])
    torch.testing.assert_close(fwd_geo[0, 15:23], -rev_geo[0, 15:23])
    assert fwd_geo[0, 3:6].abs().max() > 1e-2

    # 10-5:Fp1 and EEG fp1-REF give identical monopolar geometry (flag=0, zero span/diff)
    assert torch.equal(fwd_geo[1], rev_geo[1])
    assert fwd_geo[1, 6].item() == 0.0
    assert not fwd_geo[1, 3:6].any() and not fwd_geo[1, 15:23].any()

    # Custom channel falls back to 3D loc projected onto the 0.095 m sphere
    torch.testing.assert_close(
        fwd_geo[2, :3].norm(), torch.tensor(0.095), rtol=0, atol=1e-6
    )

    x = _window(40)
    with torch.no_grad():
        fwd_feat = forward_model(x, return_features=True)["features"]
        rev_feat = reverse_model(x, return_features=True)["features"]
    assert (fwd_feat - rev_feat).abs().max() > 1e-3

    # Bad channel behind a valid channel is caught and named without blaming the valid one
    with pytest.raises(ValueError, match=r"\['UnknownSite'\]"):
        MINDEEG(**{**_SMALL, "chs_info": [{"ch_name": "C3"}, {"ch_name": "UnknownSite"}]})


def test_mindeeg_pad_vs_crop_and_reset_parameters():
    """``on_non_divisible='pad'`` pads short or untiled windows; ``reset_parameters``
    redraws every parameter (including ``cls_query_token``) like a fresh constructor."""
    padded = _model(on_non_divisible="pad")
    with torch.no_grad():
        assert padded(_window(44), return_features=True)["tokens"].shape == (1, 3, 4, 16)
        assert padded(_window(10), return_features=True)["tokens"].shape == (1, 3, 1, 16)

    torch.manual_seed(11)
    expected = MINDEEG(**_SMALL)
    model = MINDEEG(**_SMALL)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(99.0)
    torch.manual_seed(11)
    model.reset_parameters()
    for key, value in expected.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), f"mismatch in {key}"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"patch_overlap": 16}, r"patch_overlap \(16\) must be < patch_size \(16\)"),
        ({"head_dim": 2, "rotary_fraction": 0.4}, "at least one even pair"),
        ({"embed_dim": 2, "mlp_dim_ratio": 0.2}, "mlp_dim_ratio"),
        ({"channel_system": "not_a_montage"}, "Unknown channel_system"),
        ({"on_non_divisible": "crop", "n_times": 12}, "at least one full patch"),
        ({"on_non_divisible": "error", "n_times": 44}, "not divisible"),
        ({"activation": "gelu"}, "nn.Module subclass"),
    ],
)
def test_mindeeg_rejects_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MINDEEG(**{**_SMALL, **kwargs})


def test_mindeeg_warns_when_sfreq_differs(recwarn):
    MINDEEG(**_SMALL)
    MINDEEG(**{**_SMALL, "sfreq": None})
    assert not recwarn.list
    with pytest.warns(UserWarning, match="pretrained at 200 Hz"):
        MINDEEG(**{**_SMALL, "sfreq": 250.0})


def test_mindeeg_loads_upstream_safetensors_layout(tmp_path):
    """Offline check of ``OrangeJuicy/mind-eeg``'s multi-variant ``config.json``
    and pretraining safetensors layout (with MAE decoder keys and ``rope.inv_freq``)."""
    pytest.importorskip("huggingface_hub")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    source = _model(patch_size=16)
    upstream_tensors = {
        k: v.clone() for k, v in source.state_dict().items() if not k.startswith("final_layer.")
    }
    # Add pretraining-only tensors present in OrangeJuicy/mind-eeg files
    upstream_tensors["encoder.transformer.layers.0.0.rope.inv_freq"] = torch.ones(4)
    upstream_tensors["decoder.layers.0.0.norm.weight"] = torch.ones(8)
    upstream_tensors["mask_token"] = torch.zeros(1, 1, 8)
    safetensors_torch.save_file(upstream_tensors, tmp_path / "mind-tiny.safetensors")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_name": "MIND-EEG",
                "sampling_rate": 200,
                "patch_size": 16,
                "default_variant": "base",
                "variants": {"tiny": {"file": "mind-tiny.safetensors"}},
            }
        )
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = MINDEEG.from_pretrained(
            tmp_path,
            filename="mind-tiny.safetensors",
            local_files_only=True,
            **{k: v for k, v in _SMALL.items() if k != "patch_size"},
        ).eval()
    assert not [w for w in caught if "were not loaded" in str(w.message)]

    body_keys = {k for k in loaded.state_dict() if not k.startswith("final_layer.")}
    assert loaded._pretrained_provenance["loaded"] == body_keys
    x = _window(40)
    with torch.no_grad():
        assert torch.equal(
            loaded(x, return_features=True)["features"],
            source(x, return_features=True)["features"],
        )

    save_dir = tmp_path / "saved"
    loaded.save_pretrained(save_dir)
    rebuilt = MINDEEG.from_pretrained(
        save_dir, local_files_only=True, strict=True
    ).eval()
    with torch.no_grad():
        assert torch.equal(loaded(x), rebuilt(x))


@pytest.mark.network
@pytest.mark.huggingface
def test_mindeeg_pretrained_matches_the_release():
    """``mind-tiny.safetensors`` (OrangeJuicy/mind-eeg at dc02c9be) reproduces
    the authors' ``MIND.extract_features`` on monopolar, bipolar and overlay channels."""
    pytest.importorskip("huggingface_hub")
    channels = ["C3", "Cz", "C4", "C3-A2", "F3-C3", "T1"]
    model = MINDEEG.from_pretrained(
        "OrangeJuicy/mind-eeg",
        filename="mind-tiny.safetensors",
        revision="dc02c9be036120c66f0bcf046879004fa4ec4b32",
        chs_info=[{"ch_name": ch, "kind": "eeg"} for ch in channels],
        n_outputs=2,
        sfreq=200.0,
        channel_system="10-20",
        embed_dim=384,
        num_heads=6,
        depth=10,
    ).eval()
    x = torch.arange(len(channels) * 380.0).reshape(1, len(channels), 380).mul(0.05).sin()
    with torch.no_grad():
        features = model(x, return_features=True)["features"]
    assert features.shape == (1, 384)
    expected = torch.tensor([-0.405546, 0.138003, -0.053378, 0.544542, 0.305256, -0.131601])
    torch.testing.assert_close(features[0, :6], expected, rtol=0, atol=1e-5)

    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        if not key.startswith("final_layer"):
            digest.update(key.encode() + value.numpy().tobytes())
    assert digest.hexdigest() == (
        "1c2972d81f34c85da9f38a0c5e5d39fc20e57d45661e129ff071132062cc8401"
    )
