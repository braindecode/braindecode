"""Check the handwriting decoder through its final emissions."""

import pytest
import torch
from torch import nn

from braindecode.models import MetaNeuromotorHand
from test.unit_tests.models._onnx import (
    check_onnx,
    requires_onnx_export,
    requires_onnx_loop,
)


def _ill_conditioned_signals(x):
    flat = x.clone()
    flat[:, 1] = 0
    low_gain = x.clone()
    low_gain[:, 1] *= 0.01
    one_constant = x.clone()
    one_constant[:, 1] = 1
    periodic = x.new_tensor([0.0, 1.0, 0.0, -1.0]).repeat(1, 16, 8000)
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


@requires_onnx_loop
def test_onnx_hand_emissions(tmp_path):
    torch.manual_seed(42)
    model = MetaNeuromotorHand(n_times=32000).eval()
    x = torch.randn(1, 16, 32000)
    with torch.no_grad():
        assert model(x).shape == (1, 38, 100)
    with pytest.warns(UserWarning, match="collinear"):
        check_onnx(
            model,
            x,
            tmp_path,
            probes=[torch.randn_like(x), torch.zeros_like(x), x * 1e-6],
        )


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


@requires_onnx_loop
def test_onnx_hand_portable_emissions(tmp_path):
    torch.manual_seed(42)
    model = MetaNeuromotorHand(n_times=32000, portable_matrix_log=True).eval()
    x = torch.randn(1, 16, 32000)
    gain = x.clone()
    # Cross the numerical rank boundary within this window.
    gain[:, 1] *= torch.linspace(0.01, 0.2, x.size(-1))
    partial_duplicate = x.clone()
    partial_duplicate[:, 1] = x[:, 0] + 0.01 * x[:, 1]
    check_onnx(
        model,
        x,
        tmp_path,
        probes=[
            torch.randn_like(x),
            torch.zeros_like(x),
            x * 1e-6,
            *_ill_conditioned_signals(x),
            gain,
            partial_duplicate,
        ],
    )


def test_hand_portable_matrix_log_toggle():
    torch.manual_seed(42)
    model = MetaNeuromotorHand(n_times=32000).eval()
    x = torch.randn(1, 16, 32000)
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
