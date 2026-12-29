from functools import partial

import pytest
import torch

from braindecode.models import IITNet


def _record_lstm(observed, _module, _args, result):
    observed["sequence"] = result[0].detach()


def _record_classifier(observed, _module, args):
    observed["classifier_input"] = args[0].detach()


@pytest.mark.parametrize(
    "overrides, parameter",
    [
        ({"n_chans": 2}, "n_chans"),
        ({"n_epochs": 0}, "n_epochs"),
        ({"n_times": 0}, "n_times"),
        ({"n_times": 121}, "n_times"),
        ({"stem_filters": 0}, "stem_filters"),
        ({"stem_stride": 0}, "stem_stride"),
        ({"pool_stride": 0}, "pool_stride"),
        ({"bottleneck_expansion": 0}, "bottleneck_expansion"),
        ({"lstm_hidden_size": 0}, "lstm_hidden_size"),
        ({"lstm_num_layers": 0}, "lstm_num_layers"),
        ({"stem_kernel_size": 2}, "stem_kernel_size"),
        ({"pool_kernel_size": 2}, "pool_kernel_size"),
        ({"bottleneck_kernel_size": 2}, "bottleneck_kernel_size"),
        ({"stage_widths": (4, 8, 8)}, "stage_widths"),
        ({"stage_blocks": (1, 0, 1, 1)}, "stage_blocks"),
        ({"stage_strides": (1, 2, 0, 2)}, "stage_strides"),
        ({"drop_prob": -0.1}, "drop_prob"),
        ({"activation": None}, "activation"),
    ],
)
def test_iitnet_invalid_configuration(overrides, parameter):
    """Invalid signal geometry and architecture parameters fail at construction."""
    config = {"n_chans": 1, "n_outputs": 5, "n_times": 120, "n_epochs": 2}
    with pytest.raises(ValueError, match=parameter):
        IITNet(**(config | overrides))


@pytest.mark.parametrize("n_epochs", [1, 10])
def test_iitnet_reference_geometry(n_epochs):
    """Both released sequence lengths retain the same ResNet-50 parameter count."""
    model = IITNet(
        n_chans=1, n_outputs=5, n_times=3000 * n_epochs, sfreq=100, n_epochs=n_epochs
    ).eval()
    with torch.no_grad():
        logits = model(torch.randn(1, 1, 3000 * n_epochs))
    assert logits.shape == (1, 5)
    assert sum(parameter.numel() for parameter in model.parameters()) == 814421


def test_iitnet_uses_context_and_reads_both_directions():
    """The final epoch's prediction uses earlier epochs and both LSTM directions."""
    torch.manual_seed(4)
    model = IITNet(
        n_chans=1,
        n_outputs=5,
        n_times=384,
        n_epochs=2,
        stem_filters=4,
        stage_widths=(4, 4, 8, 8),
        stage_blocks=(1, 1, 1, 1),
        lstm_hidden_size=8,
        drop_prob=0,
    ).eval()
    observed = {}
    with (
        model.lstm.register_forward_hook(partial(_record_lstm, observed)),
        model.final_layer.register_forward_pre_hook(
            partial(_record_classifier, observed)
        ),
    ):
        x = torch.randn(2, 1, 384, requires_grad=True)
        output = model(x)
        output.square().sum().backward()

    expected = torch.cat(
        (observed["sequence"][:, -1, :8], observed["sequence"][:, 0, 8:]), dim=1
    )
    torch.testing.assert_close(observed["classifier_input"], expected, rtol=0, atol=0)
    assert torch.count_nonzero(x.grad[:, :, :192]) > 0
    assert torch.count_nonzero(x.grad[:, :, 192:]) > 0


def test_iitnet_matches_reference_logits():
    """CPU logits from gist-ailab/IITNet-official at 4b863ce, Sleep-EDF SL-10.

    The reference used CPU zeros for the LSTM initial states. Seed each tensor
    by size so the fixture is independent of module construction order.
    """
    model = IITNet(n_chans=1, n_times=30000, n_outputs=5).eval()
    with torch.no_grad():
        for weight in model.parameters():
            if weight.ndim == 1:
                weight.fill_(1)
            else:
                generator = torch.Generator().manual_seed(weight.numel())
                weight.uniform_(-0.12, 0.12, generator=generator)
    x = torch.linspace(-1, 1, 30000).reshape(1, 1, 30000)
    expected = torch.tensor(
        [[-0.28803778, 1.31836343, 0.91008377, 0.63601744, 1.36706114]]
    )
    with torch.no_grad():
        torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=1e-6)


def test_iitnet_full_dropout_removes_input_dependence():
    """Dropping every encoder feature leaves the same training logits for any EEG."""
    model = IITNet(
        n_chans=1,
        n_outputs=5,
        n_times=384,
        n_epochs=2,
        stem_filters=4,
        stage_widths=(4, 4, 8, 8),
        stage_blocks=(1, 1, 1, 1),
        lstm_hidden_size=8,
        drop_prob=1,
    ).train()
    x = torch.randn(2, 1, 384)
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(-x), rtol=0, atol=0)
