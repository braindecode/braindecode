# Authors: Robin Schirrmeister <robintibor@gmail.com>
#          Anton Soloviev <anton@praviel.com>
#
# License: BSD (3-clause)

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from braindecode.modules import (
    Conv1dWithConstraint,
    Conv2dWithConstraint,
    LinearWithConstraint,
    MaxNormLinear,
)
from braindecode.util import set_random_seeds
from braindecode.visualization import cascading_layer_reset
from braindecode.visualization.frequency import (
    amplitude_gradients,
    amplitude_gradients_per_trial,
)


@pytest.mark.parametrize("n_times", [16, 17])
@pytest.mark.parametrize("batch_size", [1, 2, 3, 5, 8])
def test_per_trial_amplitude_gradients_match_parseval(n_times, batch_size):
    class EnergyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[1.0, 0.5], [-0.25, 2.0]]))

        def forward(self, x):
            return x.square().mean(dim=-1) @ self.weight.T

    model = EnergyModel().eval()
    x = torch.linspace(0.1, 0.9, 5 * 2 * n_times).reshape(5, 2, n_times)
    amplitudes = np.abs(np.fft.rfft(x.numpy(), axis=-1)).astype(np.float32)
    # Parseval: mean(x**2) = sum(multiplicity * amplitude**2) / n_times**2.
    multiplicity = np.full(amplitudes.shape[-1], 2.0)
    multiplicity[0] = 1
    if n_times % 2 == 0:
        multiplicity[-1] = 1
    expected = (
        2 * model.weight.detach().numpy()[:, None, :, None]
        * multiplicity[None, None, None, :] * amplitudes[None] / n_times**2
    )

    actual = amplitude_gradients_per_trial(
        model, torch.utils.data.TensorDataset(x), batch_size=batch_size
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_amplitude_gradients_tensor_inputs(device, requires_grad):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = nn.Sequential(nn.Flatten(), nn.Linear(34, 2, bias=False)).to(device).eval()
    x = torch.linspace(-1, 1, 68, device=device).reshape(2, 2, 17)
    expected = amplitude_gradients(model, x.cpu().numpy())
    x.requires_grad_(requires_grad)

    actual = amplitude_gradients(model, x)

    np.testing.assert_array_equal(actual, expected)
    assert x.grad is None


def test_amplitude_gradients():
    # If the weights are initialized with a sine function
    # gradient of amplitude should be only in one frequency bin
    set_random_seeds(948, False)
    model = nn.Conv1d(1, 1, 16)
    # torch.linspace(,,n)[:n-1] is same as np.linspace(,,n,endpoint=False)
    model.weight.data[:, :, :] = torch.sin(torch.linspace(0, 2 * np.pi, 17)[:16])
    model.bias.data[:] = 0
    grads = amplitude_gradients(model, torch.randn(1, 1, 16))
    grads = grads.squeeze()
    assert np.abs(grads[1]) / np.sum(np.abs(grads)) > 0.99


def test_amplitude_gradients_two_filters():
    # If the weights are initialized with a sine function
    # gradient of amplitude should be only in one frequency bin
    set_random_seeds(948, False)
    model = nn.Conv1d(1, 2, 16)
    # torch.linspace(,,n)[:n-1] is same as np.linspace(,,n,endpoint=False)
    model.weight.data[0, :, :] = torch.sin(torch.linspace(0, 2 * np.pi, 17)[:16])
    model.weight.data[1, :, :] = torch.sin(torch.linspace(0, 4 * np.pi, 17)[:16])
    model.bias.data[:] = 0
    grads = amplitude_gradients(model, torch.randn(1, 1, 16))
    grads = grads.squeeze()
    assert np.abs(grads[0][1]) / np.sum(np.abs(grads[0])) > 0.99
    assert np.abs(grads[1][2]) / np.sum(np.abs(grads[1])) > 0.99


@pytest.mark.parametrize("pending_grads", [False, True])
def test_amplitude_gradients_preserves_parameter_grads(pending_grads):
    model = nn.Sequential(nn.Conv1d(2, 3, 3), nn.AdaptiveAvgPool1d(1), nn.Flatten(1))
    x = np.random.RandomState(42).randn(4, 2, 16).astype(np.float32)
    if pending_grads:
        model(torch.from_numpy(x)).square().mean().backward()
    parameters = list(model.parameters())
    grad_objects = [p.grad for p in parameters]
    expected = [None if p.grad is None else p.grad.clone() for p in parameters]

    amplitude_gradients(model, x)

    for parameter, grad_object, value in zip(parameters, grad_objects, expected):
        assert parameter.grad is grad_object
        if value is not None:
            torch.testing.assert_close(parameter.grad, value, rtol=0, atol=0)


@pytest.mark.parametrize("deepcopy_first", [False, True])
def test_amplitude_gradients_at_successive_layer_resets(deepcopy_first):
    torch.manual_seed(13)
    model = nn.Sequential(nn.Flatten(), nn.Linear(8, 4), nn.Linear(4, 2)).eval()
    x = torch.randn(3, 1, 8)
    trained_input = model[1].weight.detach().clone()
    trained_output = model[2].weight.detach().clone()

    cascade = cascading_layer_reset(model, deepcopy_first=deepcopy_first)
    name, working = next(cascade)
    assert name == "2"
    assert (working is model) == (not deepcopy_first)
    torch.testing.assert_close(working[1].weight, trained_input)
    assert not torch.equal(working[2].weight, trained_output)
    reset_output = working[2].weight.detach().clone()
    output_only = amplitude_gradients(working, x)

    name, next_model = next(cascade)
    assert name == "1"
    assert next_model is working
    assert not torch.equal(working[1].weight, trained_input)
    torch.testing.assert_close(working[2].weight, reset_output)
    assert not np.allclose(amplitude_gradients(working, x), output_only)
    assert list(cascade) == []
    if deepcopy_first:
        torch.testing.assert_close(model[1].weight, trained_input)
        torch.testing.assert_close(model[2].weight, trained_output)


def test_cascading_layer_reset_redraws_maxnorm_and_attention_weights():
    torch.manual_seed(0)
    model = nn.Sequential(
        Conv2dWithConstraint(1, 8, kernel_size=(1, 3)),
        Conv1dWithConstraint(8, 8, kernel_size=3),
        LinearWithConstraint(8, 8),
        MaxNormLinear(8, 8),
        nn.MultiheadAttention(8, 2),
        weight_norm(nn.Linear(8, 8)),
    )
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    assert len(list(cascading_layer_reset(model, deepcopy_first=False))) > 0

    for name, parameter in model.named_parameters():
        if "bias" not in name:
            assert not torch.equal(parameter, before[name]), name
