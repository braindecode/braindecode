"""Check the handwriting decoder through its final emissions."""

import pytest
import torch
from torch import nn

from braindecode.models import MetaNeuromotorHand
from test.unit_tests.models._onnx import (
    check_onnx,
    require_onnx_loop,
    requires_onnx_export,
)


def _ill_conditioned_signals(x):
    flat = x.clone()
    flat[:, 1] = 0
    low_gain = x.clone()
    low_gain[:, 1] *= 0.01
    one_constant = x.clone()
    one_constant[:, 1] = 1
    periodic = x.new_tensor([0.0, 1.0, 0.0, -1.0]).repeat(x.size(-1) // 4).expand_as(x)
    one_periodic = x.clone()
    one_periodic[:, 1] = periodic[:, 1]
    duplicate = x.clone()
    duplicate[:, 1] = x[:, 0]
    perturbed = duplicate.clone()
    perturbed[:, 1] += 1e-5 * torch.randn_like(x[:, 1])
    return [
        flat,
        low_gain,
        torch.ones_like(x),
        one_constant,
        periodic,
        one_periodic,
        duplicate,
        perturbed,
    ]


@pytest.fixture
def hand():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = MetaNeuromotorHand(n_times=32000).eval()
        yield model, torch.randn(*model.input_shape)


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
        check_onnx(model, x, tmp_path, probes=probes)
    else:
        with pytest.warns(UserWarning, match="collinear"):
            check_onnx(model, x, tmp_path, probes=probes)


def test_onnx_hand_odd_channels(tmp_path):
    require_onnx_loop()
    model = MetaNeuromotorHand(
        n_chans=3, num_adjacent_cov=1, n_times=32000, portable_matrix_log=True
    ).eval()
    check_onnx(model, torch.randn(*model.input_shape), tmp_path)


@requires_onnx_export
def test_onnx_hand_ill_conditioned_emissions(tmp_path):
    torch.manual_seed(42)
    model = MetaNeuromotorHand(n_times=32000, log_softmax=True).eval()
    tail = nn.Sequential(
        model.specaug,
        model.rotation_invariant_mlp,
        model.features_to_sequence,
        model.conformer,
        model.final_layer,
        nn.LogSoftmax(dim=-1),
    ).eval()
    x = torch.randn(1, 16, 32000)
    signals = _ill_conditioned_signals(x)
    with torch.no_grad():
        probes = [model.featurizer(signal) for signal in signals]
        for signal, features in zip(signals, probes, strict=True):
            torch.testing.assert_close(tail(features), model(signal), atol=0, rtol=0)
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
