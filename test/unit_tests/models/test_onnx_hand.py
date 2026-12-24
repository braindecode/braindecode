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
def test_onnx_hand_collinear_emissions(tmp_path):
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
    duplicate = x.clone()
    duplicate[:, 1] = x[:, 0]
    perturbed = duplicate.clone()
    perturbed[:, 1] += 1e-5 * torch.randn_like(x[:, 1])
    with torch.no_grad():
        probes = [model.featurizer(signal) for signal in (duplicate, perturbed)]
        for signal, features in zip((duplicate, perturbed), probes, strict=True):
            torch.testing.assert_close(tail(features), model(signal), atol=0, rtol=0)
        check_onnx(tail, model.featurizer(x), tmp_path, probes=probes)
