"""ONNX parity for filter banks, Fourier phases and handwriting emissions."""

import sys
from contextlib import nullcontext

import pytest
import torch
from scipy.signal import lfilter
from torch import nn

from braindecode.models import LUNA, MetaNeuromotorHand, export_onnx
from braindecode.modules import FilterBankLayer
from test.unit_tests.models._fixtures import _build_case
from test.unit_tests.models._onnx import (
    check_onnx,
    require_onnx_loop,
    requires_onnx_export,
)


@pytest.fixture(autouse=True)
def _seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


@pytest.mark.parametrize("name", ["FBCNet", "FBMSNet", "FBLightConvNet", "IFNet"])
@requires_onnx_export
def test_onnx_iir_predictions(name, tmp_path):
    # The catalog already exports each of these models with its default FIR bank.
    model, x = _build_case(
        name,
        ["n_chans", "n_times", "n_outputs"],
        {"sfreq": 200.0, "filter_parameters": {"method": "iir"}},
    )
    check_onnx(model, x, tmp_path)


_BANK = dict(n_chans=3, sfreq=200.0, band_filters=[(4, 8)], verbose=False)


@pytest.fixture
def signal():
    # Silence, impulses at both boundaries, and noise.
    x = torch.randn(4, 3, 1000)
    x[:3].zero_()
    x[1, :, 0] = x[2, :, -1] = 1
    return x


# Test each order once per direction, alternating equivalent phase names.
@requires_onnx_export
@pytest.mark.parametrize(
    "phase,order",
    [
        ("forward", 0),
        ("zero", 0),
        ("causal", 1),
        ("zero-double", 1),
        ("forward", 2),
        ("zero-double", 2),
        ("causal", 4),
        ("zero", 4),
    ],
)
def test_onnx_iir_filter_response(phase, order, signal, tmp_path):
    layer = FilterBankLayer(
        **_BANK, method="iir", phase=phase, iir_params=dict(ftype="butter", order=order)
    )
    a, b = layer.a_list[0].numpy(), layer.b_list[0].numpy()
    reference = lfilter(b, a, signal.double().numpy())
    if phase in ("zero", "zero-double"):
        reference = lfilter(b, a, reference[..., ::-1])[..., ::-1].copy()
    torch.testing.assert_close(
        layer(signal)[:, 0],
        torch.from_numpy(reference).to(signal),
        atol=1e-4,
        rtol=1e-4,
    )
    check_onnx(layer, signal, tmp_path, probes=[signal, torch.randn_like(signal)])


@pytest.mark.parametrize(
    "phase", ["forward", "causal", "zero", "zero-double", "minimum", "minimum-half"]
)
@requires_onnx_export
def test_onnx_fir_filter_response(phase, signal, tmp_path):
    layer = FilterBankLayer(**_BANK, phase=phase)
    check_onnx(layer, signal, tmp_path, probes=[signal, torch.randn_like(signal)])


@requires_onnx_export
def test_onnx_iir_missing_scan(signal, tmp_path, monkeypatch):
    layer = FilterBankLayer(**_BANK, method="iir")
    monkeypatch.setitem(sys.modules, "torch._higher_order_ops.scan", None)
    with pytest.raises(RuntimeError, match="IIR.*PyTorch.*Scan"):
        export_onnx(layer, tmp_path / "model.onnx", signal)


@requires_onnx_export
@pytest.mark.parametrize("batch", [1, 2])
def test_luna_onnx_spectral_phase(batch, tmp_path):
    size = 40
    model = LUNA(
        n_chans=3,
        n_outputs=2,
        n_times=4 * size,
        patch_size=size,
        embed_dim=32,
        depth=1,
        num_heads=4,
    ).eval()
    x = torch.randn(batch, 3, model.n_times)
    patches = torch.randn_like(x).unflatten(-1, (-1, size))
    centered = (patches - patches.mean(dim=-1, keepdim=True)).flatten(-2)
    angles = 2 * torch.pi * torch.arange(model.n_times) / size
    harmonics = (3 * angles + 0.1).sin() - (6 * angles).cos()
    period_four = x.new_tensor([0, 1, 0, -1]).repeat(model.n_times // 4)
    waves = (period_four, harmonics[:size].repeat(4), harmonics)
    gain = torch.arange(1, batch * 3 + 1).reshape(batch, 3, 1) / 4
    probes = [torch.randn_like(x), centered, *(gain * wave for wave in waves)]
    check_onnx(model, x, tmp_path, probes=probes)


def _ill_conditioned_signals(x):
    periodic = x.new_tensor([0, 1, 0, -1]).repeat(x.size(-1) // 4).expand_as(x)
    channels = (
        0,
        x[:, 1] * 0.01,
        1,
        periodic[:, 1],
        x[:, 0],
        x[:, 0] + 1e-5 * torch.randn_like(x[:, 1]),
    )
    yield torch.ones_like(x)
    yield periodic
    for channel in channels:
        signal = x.clone()
        signal[:, 1] = channel
        yield signal


@pytest.fixture
def hand():
    model = MetaNeuromotorHand(n_times=32000).eval()
    return model, torch.randn(*model.input_shape)


@pytest.mark.parametrize("portable", [False, True])
def test_onnx_hand_emissions(hand, tmp_path, portable):
    require_onnx_loop()
    model, x = hand
    model.portable_matrix_log = portable
    with torch.no_grad():
        assert model(x).shape == (1, 38, 100)
    probes = [torch.randn_like(x), torch.zeros_like(x), x * 1e-6]
    if portable:
        gain = x.clone()
        # Cross the numerical rank boundary within this window.
        gain[:, 1] *= torch.linspace(0.01, 0.2, x.size(-1))
        partial = x.clone()
        partial[:, 1] = x[:, 0] + 0.01 * x[:, 1]
        probes.extend([*_ill_conditioned_signals(x), gain, partial])
    with nullcontext() if portable else pytest.warns(UserWarning, match="collinear"):
        check_onnx(model, x, tmp_path, probes=probes)


def test_onnx_hand_odd_channels(tmp_path):
    require_onnx_loop()
    model = MetaNeuromotorHand(
        n_chans=3, num_adjacent_cov=1, n_times=32000, portable_matrix_log=True
    ).eval()
    check_onnx(model, torch.randn(*model.input_shape), tmp_path)


@requires_onnx_export
@torch.no_grad()
def test_onnx_hand_ill_conditioned_emissions(hand, tmp_path):
    model, x = hand
    model.log_softmax = True
    tail = nn.Sequential(
        model.specaug,
        model.rotation_invariant_mlp,
        model.features_to_sequence,
        model.conformer,
        model.final_layer,
        nn.LogSoftmax(dim=-1),
    ).eval()
    probes = []
    for signal in _ill_conditioned_signals(x):
        features = model.featurizer(signal)
        torch.testing.assert_close(tail(features), model(signal), atol=0, rtol=0)
        probes.append(features)
    check_onnx(tail, model.featurizer(x), tmp_path, probes=probes)


def test_hand_portable_matrix_log_toggle(hand):
    model, x = hand
    x[:, 1] = 0
    with torch.no_grad():
        released = model(x)
        # Older whole-model pickles lack the mode flag.
        del model.featurizer.portable_matrix_log
        model._hub_mixin_config.pop("portable_matrix_log", None)
        torch.testing.assert_close(model(x), released, rtol=0, atol=0)
        model.portable_matrix_log = True
        restored = MetaNeuromotorHand.from_config(model.get_config())
        assert restored.portable_matrix_log is True
        assert not torch.allclose(model(x), released, rtol=1e-4, atol=1e-4)
        model.portable_matrix_log = False
        torch.testing.assert_close(model(x), released, rtol=0, atol=0)


def test_hand_portable_matrix_log_requires_bool():
    with pytest.raises(ValueError, match="portable_matrix_log"):
        MetaNeuromotorHand(portable_matrix_log="False")
