"""Behavioral regression tests for LISA."""

import json
import warnings

import mne
import numpy as np
import pytest
import torch
from scipy.signal import firwin
from torch import nn

from braindecode.models import LISA


@pytest.mark.parametrize(
    "geometry", ["explicit", "chs_info", "override", "scaled", "config"]
)
def test_lisa_spherical_attention(geometry):
    # Closed-form real harmonics, through degree two, in (l, m) order.
    # Cartesian polynomials are independent of the model's Legendre evaluation.
    coordinates = np.array(
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, -2.0], [-2.0, 1.0, 2.0]]
    )
    x, y, z = (coordinates / np.linalg.norm(coordinates, axis=1, keepdims=True)).T
    c1 = np.sqrt(3 / (4 * np.pi))
    c2 = np.sqrt(15 / (4 * np.pi))
    basis = np.stack(
        [
            np.full_like(x, 1 / np.sqrt(4 * np.pi)),
            -c1 * y,
            c1 * z,
            -c1 * x,
            c2 * x * y,
            -c2 * y * z,
            np.sqrt(5 / (16 * np.pi)) * (3 * z**2 - 1),
            -c2 * x * z,
            np.sqrt(15 / (16 * np.pi)) * (x**2 - y**2),
        ]
    )
    coefficients = np.array(
        [
            [0.3, 1.1, -0.7, 0.2, 0.4, -0.9, 0.8, 0.6, -0.3],
            [-0.2, -0.8, 0.4, 1.0, -0.5, 0.7, -0.6, 0.2, 0.9],
        ]
    )
    exponentials = np.exp(coefficients @ basis)
    expected_weights = exponentials / exponentials.sum(axis=1, keepdims=True)

    kwargs = {"coordinates": coordinates}
    if geometry in ("chs_info", "override"):
        info = mne.create_info(
            ["A", "B", "C", "D", "E"], sfreq=100, ch_types="eeg"
        )
        positions = coordinates if geometry == "chs_info" else coordinates[::-1]
        for channel, position in zip(info["chs"], positions):
            channel["loc"][:3] = position
        kwargs["chs_info"] = info["chs"]
        if geometry == "chs_info":
            del kwargs["coordinates"]
    elif geometry == "scaled":
        kwargs["coordinates"] = coordinates * np.array([[2], [3], [0.5], [4], [0.25]])

    model = LISA(
        n_chans=5,
        n_times=3,
        n_outputs=1,
        sfreq=100,
        n_spatial_channels=2,
        n_spatial_harmonics=3,
        n_branches=2,
        use_unmixing=False,
        temporal_kernel_size=1,
        n_decoder_blocks=0,
        **kwargs,
    )
    if geometry == "config":
        # Reconstruct the basis from the serialized geometry, not a loaded buffer.
        model = LISA.from_config(json.loads(json.dumps(model.get_config())))

    signal = torch.tensor(
        [[[1.0, 2.0, -1.0], [3.0, 0.0, 4.0], [-2.0, 1.0, 2.0], [0.0, 5.0, 1.0], [4.0, -3.0, 2.0]]]
    )
    weights = torch.tensor(expected_weights, dtype=signal.dtype)
    with torch.no_grad():
        torch.testing.assert_close(
            model.spatial_attention.basis, torch.tensor(basis, dtype=signal.dtype)
        )
        model.spatial_attention.coefficients.copy_(torch.tensor(coefficients))
        model.temporal_filter.weight.fill_(1)
        torch.testing.assert_close(
            model.interpretable_filters()["spatial_filters"], weights
        )
        torch.testing.assert_close(model.forward_interpretable(signal), weights @ signal)


def _subject_model(shared=True):
    model = LISA(
        n_chans=2,
        n_times=2,
        n_outputs=1,
        n_branches=1,
        use_spatial_attention=False,
        use_unmixing=False,
        n_subjects=2,
        shared_subject_projection=shared,
        temporal_kernel_size=1,
        n_decoder_blocks=0,
    )
    weights = [[[1.0, 2.0]], [[3.0, 4.0]]]
    if shared:
        weights.append([[7.0, 11.0]])
    with torch.no_grad():
        model.subject_projection.weights.copy_(torch.tensor(weights))
        model.temporal_filter.weight.fill_(1)
    return model


def test_lisa_mixed_subject_outputs_and_gradients():
    model = _subject_model()
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]] * 4, requires_grad=True)
    y = model.forward_interpretable(x, torch.tensor([0, 1, -1, -2]))
    torch.testing.assert_close(
        y, torch.tensor([[[7.0, 10.0]], [[15.0, 22.0]], [[11.0, 16.0]], [[40.0, 58.0]]])
    )
    y.sum().backward()
    torch.testing.assert_close(
        model.subject_projection.weights.grad,
        torch.tensor([[[4.5, 10.5]], [[4.5, 10.5]], [[3.0, 7.0]]]),
    )
    torch.testing.assert_close(
        x.grad,
        torch.tensor(
            [
                [[1.0, 1.0], [2.0, 2.0]],
                [[3.0, 3.0], [4.0, 4.0]],
                [[2.0, 2.0], [3.0, 3.0]],
                [[7.0, 7.0], [11.0, 11.0]],
            ]
        ),
    )


@pytest.mark.parametrize(
    "shared, selector, expected",
    [
        (True, 0, [[7.0, 10.0], [2.0, 5.0]]),
        (True, 1, [[15.0, 22.0], [6.0, 9.0]]),
        (True, -1, [[11.0, 16.0], [4.0, 7.0]]),
        (True, -2, [[40.0, 58.0], [14.0, 26.0]]),
        (False, -1, [[11.0, 16.0], [4.0, 7.0]]),
    ],
)
def test_lisa_subject_scalar_and_length_one_broadcast(shared, selector, expected):
    model = _subject_model(shared=shared)
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[2.0, -1.0], [0.0, 3.0]]])
    expected = torch.tensor(expected).unsqueeze(1)
    torch.testing.assert_close(model.forward_interpretable(x, selector), expected)
    torch.testing.assert_close(
        model.forward_interpretable(x, torch.tensor([selector])), expected
    )


@pytest.mark.parametrize("shared", [False, True])
def test_lisa_omitted_subject_matches_the_explicit_mean(shared):
    # Mean of [[1, 2], [3, 4]] is [2, 3]. On the two windows below that is
    # [2, 3] @ [[1, 2], [3, 4]] = [11, 16] and [2, 3] @ [[2, -1], [0, 3]] = [4, 7].
    # Each individual matrix receives half of that upstream gradient, [2, 5].
    model = _subject_model(shared=shared)
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[2.0, -1.0], [0.0, 3.0]]])
    branches = torch.tensor([[[11.0, 16.0]], [[4.0, 7.0]]])
    individual_grad = torch.tensor([[[2.0, 5.0]], [[2.0, 5.0]]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        omitted = model.forward_interpretable(x)
    torch.testing.assert_close(omitted, branches)
    torch.testing.assert_close(model(x, return_features=True)["features"], branches)
    restored = LISA.from_config(json.loads(json.dumps(model.get_config())))
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.forward_interpretable(x), branches)
    filters = model.interpretable_filters()
    torch.testing.assert_close(
        filters["spatial_filters"], torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    )
    torch.testing.assert_close(
        model.interpretable_filters(-1)["spatial_filters"], torch.tensor([[2.0, 3.0]])
    )

    omitted.sum().backward()
    gradient = model.subject_projection.weights.grad
    torch.testing.assert_close(gradient[:2], individual_grad)
    if shared:
        assert torch.count_nonzero(gradient[2]) == 0


def test_lisa_repeated_subjects_route_each_sample():
    model = _subject_model()
    x = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0]], [[2.0, -1.0], [0.0, 3.0]], [[-2.0, 4.0], [1.0, 1.0]]],
        requires_grad=True,
    )
    y = model.forward_interpretable(x, torch.tensor([1, 0, 1]))
    torch.testing.assert_close(y, torch.tensor([[[15.0, 22.0]], [[2.0, 5.0]], [[-2.0, 16.0]]]))
    y.sum().backward()
    torch.testing.assert_close(
        model.subject_projection.weights.grad,
        torch.tensor([[[1.0, 3.0]], [[5.0, 9.0]], [[0.0, 0.0]]]),
    )


@pytest.mark.parametrize(
    "shared, selector, error",
    [
        (True, 2, ValueError),
        (True, -3, ValueError),
        (True, True, ValueError),
        (True, torch.tensor([0, 2]), IndexError),
        (True, torch.tensor([-3]), IndexError),
        (False, -2, ValueError),
        (False, torch.tensor([-2]), IndexError),
        (True, torch.tensor([0.0]), ValueError),
        (True, torch.tensor(0), ValueError),
        (True, torch.tensor([0, 1, 0]), ValueError),
    ],
)
def test_lisa_rejects_invalid_subject_selectors(shared, selector, error):
    model = _subject_model(shared=shared)
    with pytest.raises(error):
        model.forward_interpretable(torch.ones(2, 2, 2), selector)


@pytest.mark.parametrize("output_mode", ["window", "sequence"])
@pytest.mark.parametrize(
    "subject_kwargs",
    [
        {},
        {"n_subjects": 2},
        {"n_subjects": 2, "shared_subject_projection": True},
    ],
    ids=["off", "individual", "shared"],
)
def test_lisa_printing_leaves_subject_parameters_unchanged(output_mode, subject_kwargs):
    model = _minimal_lisa(
        n_times=8,
        n_outputs=2,
        n_decoder_blocks=1,
        output_mode=output_mode,
        **subject_kwargs,
    )
    model.train()
    batchnorm = model.decoder[0].batchnorm1
    with torch.no_grad():
        batchnorm.running_mean.fill_(3)
        batchnorm.running_var.fill_(2)
    tracked = int(batchnorm.num_batches_tracked)
    modes = [module.training for module in model.modules()]
    weights = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }

    model.eval()
    signal = torch.arange(
        model.n_chans * model.n_times, dtype=torch.float32
    ).reshape(1, model.n_chans, model.n_times)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with torch.inference_mode():
            expected = tuple(model(signal).shape)
    model.train()

    assert model.get_output_shape() == expected
    statistics = model.get_torchinfo_statistics()
    parameters = list(model.parameters())
    assert statistics.total_params == sum(parameter.numel() for parameter in parameters)
    assert statistics.trainable_params == sum(
        parameter.numel() for parameter in parameters if parameter.requires_grad
    )
    assert "Conv1d" in str(model)

    assert [module.training for module in model.modules()] == modes
    assert torch.equal(
        batchnorm.running_mean, torch.full_like(batchnorm.running_mean, 3)
    )
    assert torch.equal(
        batchnorm.running_var, torch.full_like(batchnorm.running_var, 2)
    )
    assert int(batchnorm.num_batches_tracked) == tracked
    for name, value in model.state_dict().items():
        assert torch.equal(value, weights[name])

    model.temporal_filter.weight.requires_grad_(False)
    statistics = model.get_torchinfo_statistics()
    parameters = list(model.parameters())
    total = sum(parameter.numel() for parameter in parameters)
    trainable = sum(
        parameter.numel() for parameter in parameters if parameter.requires_grad
    )
    assert statistics.total_params == total
    assert statistics.trainable_params == trainable
    assert trainable < total


@pytest.mark.parametrize(
    "padding_mode, expected",
    [
        ("zeros", [[5.0, 12.0, 24.0, 0.0], [14.0, -1.0, -1.0, 9.0]]),
        ("reflect", [[9.0, 12.0, 24.0, 12.0], [13.0, -1.0, -1.0, 7.0]]),
        ("replicate", [[7.0, 12.0, 24.0, 24.0], [11.0, -1.0, -1.0, 13.0]]),
        ("circular", [[21.0, 12.0, 24.0, 3.0], [12.0, -1.0, -1.0, 15.0]]),
    ],
)
def test_lisa_depthwise_temporal_filter_and_padding(padding_mode, expected):
    model = LISA(
        n_chans=2,
        n_times=4,
        n_outputs=1,
        n_branches=2,
        use_spatial_attention=False,
        use_unmixing=False,
        temporal_kernel_size=3,
        temporal_padding_mode=padding_mode,
        n_decoder_blocks=0,
    )
    # Distinct, asymmetric kernels expose mixing, reversal and boundary errors.
    with torch.no_grad():
        model.temporal_filter.weight.copy_(torch.tensor([[[2.0, -1.0, 3.0]], [[-1.0, 4.0, 2.0]]]))
    x = torch.tensor([[[1.0, 2.0, 4.0, 8.0], [3.0, 1.0, -1.0, 2.0]]])
    torch.testing.assert_close(
        model.forward_interpretable(x), torch.tensor([expected])
    )


def _minimal_lisa(**kwargs):
    params = dict(
        n_chans=2,
        n_times=4,
        n_outputs=1,
        n_branches=2,
        use_spatial_attention=False,
        use_unmixing=False,
        temporal_kernel_size=1,
        n_decoder_blocks=0,
    )
    return LISA(**(params | kwargs))


@pytest.mark.parametrize(
    "seconds, samples, warning",
    [
        (0.125, 1, "0.5"),
        (0.75, 3, None),
        (1.375, 5, "5.5"),
        (1.5, 7, "6"),
        (1.625, 7, "6.5"),
    ],
)
def test_lisa_temporal_duration_rounds_to_positive_odd(seconds, samples, warning):
    kwargs = dict(
        sfreq=4,
        temporal_kernel_size=None,
        temporal_kernel_seconds=seconds,
    )
    if warning is None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model = _minimal_lisa(**kwargs)
    else:
        with pytest.warns(
            UserWarning, match=rf"{warning} samples rounded.*\({samples} samples\)"
        ):
            model = _minimal_lisa(**kwargs)
    assert model.interpretable_filters()["temporal_filters"].shape == (2, samples)


def test_lisa_explicit_temporal_samples_override_duration_without_sfreq():
    model = _minimal_lisa(temporal_kernel_size=3, temporal_kernel_seconds=-1)
    assert model.interpretable_filters()["temporal_filters"].shape == (2, 3)


def test_lisa_fir_types_cycle_and_round_trip():
    bands = [(None, 12.0), (25.0, None), (8.0, 20.0)]
    model = _minimal_lisa(
        n_chans=4,
        n_branches=4,
        n_times=31,
        sfreq=100,
        temporal_kernel_size=31,
        temporal_filter_bands=bands,
    )
    # Compare against the independent SciPy API, not LISA's cutoff dispatch.
    low = firwin(31, 12, fs=100, pass_zero="lowpass", window="hamming", scale=True)
    high = firwin(31, 25, fs=100, pass_zero="highpass", window="hamming", scale=True)
    band = firwin(31, [8, 20], fs=100, pass_zero="bandpass", window="hamming", scale=True)
    expected = torch.tensor(np.stack([low, high, band, low]), dtype=torch.float32)
    x = torch.zeros(1, 4, 31)
    x[..., 15] = 1
    torch.testing.assert_close(model.forward_interpretable(x), expected[None])
    config = json.loads(json.dumps(model.get_config()))
    assert config["temporal_filter_bands"] == [list(pair) for pair in bands]
    restored = LISA.from_config(config)
    torch.testing.assert_close(restored.forward_interpretable(x), expected[None])


@pytest.mark.parametrize("freeze", [False, True])
@pytest.mark.parametrize("bands", [None, [(None, 20.0)]])
def test_lisa_temporal_freezing_preserves_input_gradients(freeze, bands):
    model = _minimal_lisa(
        n_chans=1,
        n_branches=1,
        sfreq=100,
        use_unmixing=True,
        temporal_kernel_size=3,
        temporal_filter_bands=bands,
        freeze_temporal_filters=freeze,
    )
    with torch.no_grad():
        model.unmixing.weight.fill_(1)
        model.unmixing.bias.zero_()
        model.temporal_filter.weight.copy_(torch.tensor([[[2.0, -1.0, 3.0]]]))
    x = torch.tensor([[[1.0, 2.0, 4.0, 8.0]]], requires_grad=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    before = model.temporal_filter.weight.detach().clone()
    model.forward_interpretable(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[[1.0, 4.0, 4.0, 2.0]]]))
    assert model.temporal_filter.weight.requires_grad is not freeze
    gradient = torch.tensor([[[7.0, 15.0, 14.0]]])
    if freeze:
        assert model.temporal_filter.weight.grad is None
    else:
        torch.testing.assert_close(model.temporal_filter.weight.grad, gradient)
    optimizer.step()
    expected = before if freeze else before - 0.1 * gradient
    torch.testing.assert_close(model.temporal_filter.weight, expected)



@pytest.mark.parametrize("freeze", [False, True])
@pytest.mark.parametrize("bands", [None, [(None, 20.0)]])
def test_lisa_reset_parameters_restores_initialization(freeze, bands):
    model = _minimal_lisa(
        n_times=7,
        sfreq=100,
        use_spatial_attention=True,
        coordinates=[[1, 0, 0], [0, 1, 0]],
        n_spatial_channels=3,
        n_spatial_harmonics=2,
        use_unmixing=True,
        n_subjects=2,
        shared_subject_projection=True,
        temporal_kernel_size=5,
        temporal_filter_bands=bands,
        freeze_temporal_filters=freeze,
        n_decoder_blocks=1,
    ).double().eval()
    config = model.get_config()
    parameters = dict(model.named_parameters())
    basis = model.spatial_attention.basis.clone()
    with torch.no_grad():
        for parameter in parameters.values():
            parameter.fill_(17)

    model.reset_parameters()

    assert model.get_config() == config
    assert not model.training
    current = dict(model.named_parameters())
    assert current.keys() == parameters.keys()
    for name, parameter in parameters.items():
        assert current[name] is parameter
        assert parameter.dtype == torch.float64
        assert torch.isfinite(parameter).all()
        assert not torch.any(parameter == 17), name
    torch.testing.assert_close(model.spatial_attention.basis, basis, rtol=0, atol=0)
    assert model.temporal_filter.weight.requires_grad is not freeze
    if bands is not None:
        expected = torch.tensor(
            firwin(5, 20, fs=100, pass_zero="lowpass", window="hamming", scale=True),
            dtype=torch.float64,
        ).repeat(2, 1)
        torch.testing.assert_close(
            model.interpretable_filters()["temporal_filters"], expected
        )


def test_lisa_decoder_nondefault_dilation_and_residuals():
    # Kernel 5: dilation pairs (1, 3), (9, 1), independent GLU dilation 2.
    # Trace an impulse through the two blocks. The first convolution of
    # block zero has no residual, even though its input and output widths agree.
    model = _minimal_lisa(
        n_chans=1,
        n_branches=1,
        n_times=81,
        n_decoder_blocks=2,
        decoder_kernel_size=5,
        decoder_dilation_base=3,
        decoder_dilation_period=3,
        decoder_glu_dilation=2,
        decoder_activation=nn.Identity,
    ).eval()
    with torch.no_grad():
        model.temporal_filter.weight.fill_(1)
        for block in model.decoder:
            for conv in (block.conv1, block.conv2, block.conv3):
                conv.weight.zero_()
                conv.bias.zero_()
            for norm in (block.batchnorm1, block.batchnorm2):
                norm.running_var.fill_(1 - norm.eps)
            block.conv1.weight[0, 0, -1] = 2
            block.conv2.weight[0, 0, -1] = 3
            block.conv3.weight[0, 0, -1] = 1
            block.conv3.bias[1] = np.log(3)
    x = torch.zeros(1, 1, 81)
    x[..., 70] = 1
    # Block 0: t=64,58 with amplitudes 1.5,4.5.
    # Block 1: residual and delayed paths, followed by a four-sample
    # shift from the last tap of the GLU convolution.
    expected = torch.zeros_like(x)
    for position, amplitude in ((64, 1.5), (58, 4.5)):
        for shift, gain in ((0, 1), (18, 2)):
            expected[..., position - shift - 4] += 0.75 * amplitude * gain
            expected[..., position - shift - 6] += 2.25 * amplitude * gain
    torch.testing.assert_close(model(x, return_features=True)["features"], expected)


def test_lisa_decoder_nondefault_width():
    # The default width equals n_branches. Two blocks of width 3 map the
    # two input branches onto a three-channel feature sequence.
    model = _minimal_lisa(
        n_branches=2,
        n_times=8,
        n_outputs=2,
        n_decoder_blocks=2,
        decoder_channels=3,
    ).eval()
    x = torch.arange(32, dtype=torch.float32).reshape(2, 2, 8)
    assert model(x, return_features=True)["features"].shape == (2, 3, 8)
    assert model(x).shape == (2, 2)


@pytest.mark.parametrize(
    "dropout_kwargs, expected",
    [
        ({"drop_prob": 0.5}, 2.0),
        ({"glu_drop_prob": 0.5}, 1.0),
        ({"drop_prob": 0.5, "glu_drop_prob": 0.5}, 4.0),
        ({"drop_prob": 0.5, "glu_drop_prob": 0.2}, 2.5),
    ],
)
def test_lisa_decoder_dropout_at_all_three_sites(dropout_kwargs, expected):
    # Keep BN in eval mode to isolate dropout. Check the scaling of
    # surviving paths rather than testing a particular random mask.
    model = _minimal_lisa(
        n_chans=1,
        n_branches=1,
        n_times=64,
        n_decoder_blocks=1,
        decoder_kernel_size=1,
        decoder_activation=nn.Identity,
        **dropout_kwargs,
    ).eval()
    block = model.decoder[0]
    assert block.dropout1.p == block.dropout2.p == dropout_kwargs.get("drop_prob", 0.0)
    assert block.dropout3.p == dropout_kwargs.get("glu_drop_prob", 0.0)
    with torch.no_grad():
        model.temporal_filter.weight.fill_(1)
        for conv in (block.conv1, block.conv2, block.conv3):
            conv.weight.zero_()
            conv.bias.zero_()
        block.conv1.weight.fill_(1)
        block.conv3.weight[0, 0, 0] = 1
        for norm in (block.batchnorm1, block.batchnorm2):
            norm.running_var.fill_(1 - norm.eps)
    x = torch.ones(4, 1, 64)
    with torch.no_grad():
        torch.testing.assert_close(
            model(x, return_features=True)["features"], torch.full_like(x, 0.5)
        )
        model.train()
        block.batchnorm1.eval()
        block.batchnorm2.eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            actual = model(x, return_features=True)["features"]
    nonzero = actual != 0
    assert nonzero.any() and (~nonzero).any()
    torch.testing.assert_close(
        actual[nonzero], torch.full_like(actual[nonzero], expected)
    )


def test_lisa_decoder_dropout_config_round_trip():
    model = _minimal_lisa(n_decoder_blocks=2, drop_prob=0.2, glu_drop_prob=0.4)
    config = json.loads(json.dumps(model.get_config()))
    assert config["drop_prob"] == 0.2
    assert config["glu_drop_prob"] == 0.4
    restored = LISA.from_config(config)
    restored.load_state_dict(model.state_dict(), strict=True)
    for block in restored.decoder:
        assert block.dropout1.p == block.dropout2.p == 0.2
        assert block.dropout3.p == 0.4


@pytest.mark.parametrize("pooling", ["flatten", "mean"])
def test_lisa_window_heads(pooling):
    model = _minimal_lisa(n_times=3, n_outputs=2, window_pooling=pooling).eval()
    x = torch.tensor([[[1.0, -2.0, 3.0], [4.0, 5.0, -1.0]]])
    if pooling == "flatten":
        weight = torch.tensor(
            [[1.0, 2.0, -1.0, 3.0, 0.0, 2.0], [-2.0, 1.0, 3.0, 0.0, -1.0, 1.0]]
        )
        expected = torch.tensor([[5.0, -2.0]])
    else:
        weight = torch.tensor([[2.0, -1.0], [-1.0, 3.0]])
        expected = torch.tensor([[-1.0 / 3, 19.0 / 3]])
    with torch.no_grad():
        model.temporal_filter.weight.fill_(1)
        model.final_layer[-1].weight.copy_(weight)
        model.final_layer[-1].bias.copy_(torch.tensor([1.0, -1.0]))
    torch.testing.assert_close(model(x), expected)
    assert model.get_output_shape() == (1, 2)
    if pooling == "mean":
        longer = torch.cat((x, torch.tensor([[[4.0, 0.0], [2.0, 0.0]]])), dim=-1)
        torch.testing.assert_close(model(longer), torch.tensor([[1.4, 3.8]]))
    else:
        longer = torch.cat((x, torch.tensor([[[4.0, 0.0], [2.0, 0.0]]])), dim=-1)
        with pytest.raises(ValueError, match="n_times=3"):
            model(longer)


def test_lisa_default_window_head_is_mean_and_accepts_variable_length():
    x = torch.tensor([[[1.0, -2.0, 3.0], [4.0, 5.0, -1.0]]])
    longer = torch.cat((x, torch.tensor([[[4.0, 0.0], [2.0, 0.0]]])), dim=-1)
    weight = torch.tensor([[2.0, -1.0], [-1.0, 3.0]])
    bias = torch.tensor([1.0, -1.0])
    default = _minimal_lisa(n_times=3, n_outputs=2).eval()
    explicit = _minimal_lisa(n_times=3, n_outputs=2, window_pooling="mean").eval()
    without_n_times = LISA(
        n_chans=2,
        n_outputs=2,
        n_branches=2,
        use_spatial_attention=False,
        use_unmixing=False,
        temporal_kernel_size=1,
        n_decoder_blocks=0,
    ).eval()
    assert default.window_pooling == "mean"
    assert json.loads(json.dumps(default.get_config()))["window_pooling"] == "mean"
    assert LISA._time_axis == "free"
    assert default._time_axis == "free"
    assert without_n_times.window_pooling == "mean"
    assert without_n_times._time_axis == "free"
    with torch.no_grad():
        for model in (default, explicit, without_n_times):
            model.temporal_filter.weight.fill_(1)
            model.final_layer[-1].weight.copy_(weight)
            model.final_layer[-1].bias.copy_(bias)
    expected = torch.tensor([[-1.0 / 3, 19.0 / 3]])
    expected_longer = torch.tensor([[1.4, 3.8]])
    for model in (default, explicit, without_n_times):
        torch.testing.assert_close(model(x), expected)
        torch.testing.assert_close(model(longer), expected_longer)
    assert default.get_output_shape() == (1, 2)


def test_lisa_independent_decoder_and_sequence_head_activations():
    model = _minimal_lisa(
        n_chans=1,
        n_branches=1,
        n_times=2,
        n_decoder_blocks=1,
        decoder_kernel_size=1,
        decoder_activation=nn.Identity,
        output_mode="sequence",
        sequence_head_activation=nn.ReLU,
        sequence_head_kernel_size=1,
        sequence_head_padding=0,
    ).eval()
    block = model.decoder[0]
    with torch.no_grad():
        model.temporal_filter.weight.fill_(1)
        for conv in (block.conv1, block.conv2, block.conv3):
            conv.weight.zero_()
            conv.bias.zero_()
        block.conv1.weight.fill_(1)
        block.conv3.weight[0, 0, 0] = 2
        for norm in (block.batchnorm1, block.batchnorm2):
            norm.running_var.fill_(1 - norm.eps)
        model.final_layer[1].weight.fill_(1)
        model.final_layer[1].bias.zero_()
    x = torch.tensor([[[-2.0, 2.0]]])
    config = json.loads(json.dumps(model.get_config()))
    restored = LISA.from_config(config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    for instance in (model, restored):
        torch.testing.assert_close(
            instance(x, return_features=True)["features"], x
        )
        torch.testing.assert_close(
            instance(x), torch.tensor([[[0.0, 2.0]]])
        )


@pytest.mark.parametrize("batch_norm", [False, True])
def test_lisa_sequence_head_nondefault_geometry(batch_norm):
    model = _minimal_lisa(
        n_times=3,
        n_outputs=2,
        output_mode="sequence",
        window_pooling="ignored",
        sequence_head_activation=nn.ReLU,
        sequence_head_kernel_size=2,
        sequence_head_stride=2,
        sequence_head_padding=1,
        sequence_head_batch_norm=batch_norm,
    ).eval()
    weights = torch.tensor(
        [[[1.0, -2.0], [3.0, 1.0]], [[-1.0, 2.0], [1.0, -3.0]]]
    )
    x = torch.tensor([[[-2.0, 3.0, 1.0, -4.0, 2.0], [1.0, -2.0, 4.0, 3.0, -1.0]]])
    with torch.no_grad():
        model.temporal_filter.weight.fill_(1)
        model.final_layer[1].weight.copy_(weights)
        model.final_layer[1].bias.copy_(torch.tensor([0.5, -0.5]))
        if batch_norm:
            bn = model.final_layer[2]
            bn.running_mean.copy_(torch.tensor([1.0, -2.0]))
            bn.running_var.copy_(torch.tensor([4.0, 1.0]) - bn.eps)
            bn.weight.copy_(torch.tensor([3.0, 2.0]))
            bn.bias.copy_(torch.tensor([-1.0, 0.5]))
    expected = torch.tensor([[[1.5, 5.5, 5.5], [-3.5, -13.5, 6.5]]])
    if batch_norm:
        expected = (expected - torch.tensor([[[1.0], [-2.0]]])) * torch.tensor(
            [[[1.5], [2.0]]]
        ) + torch.tensor([[[-1.0], [0.5]]])
    torch.testing.assert_close(model(x), expected)
    assert model.output_mode == "sequence"
    assert model._time_axis == "dense"
    assert model.get_output_shape() == (1, 2, 2)
    torch.testing.assert_close(model(x[..., :3]), expected[..., :2])
    features = model(x, return_features=True)
    torch.testing.assert_close(features["features"], x)
    torch.testing.assert_close(features["embedding"], torch.tensor([[0.0, 1.0]]))


@pytest.mark.parametrize(
    "kwargs, count, expected_shape",
    [
        ({"window_pooling": "flatten"}, np.int64(3), (2, 3)),
        ({"window_pooling": "mean"}, np.int64(3), (2, 3)),
        (
            {
                "output_mode": "sequence",
                "sequence_head_stride": 2,
                "sequence_head_padding": 0,
                "sequence_head_batch_norm": True,
            },
            torch.tensor(4),
            (2, 4, 3),
        ),
    ],
)
def test_lisa_alternative_heads_headless_reset_and_config(kwargs, count, expected_shape):
    model = _minimal_lisa(n_outputs=None, n_times=5, **kwargs).double().eval()
    # Flatten pooling is fixed at the configured n_times. Mean pooling and
    # the sequence head keep the longer, variable-length input.
    length = model.n_times if kwargs.get("window_pooling") == "flatten" else 8
    x = torch.arange(4 * length, dtype=torch.float64).reshape(2, 2, length) / 10
    with torch.no_grad():
        model.temporal_filter.weight.fill_(1)
    torch.testing.assert_close(model(x, return_features=True)["features"], x)
    with pytest.raises(ValueError, match="headless"):
        model(x)
    model.reset_head(count)
    assert type(model.n_outputs) is int and model.n_outputs == int(count)
    config = json.loads(json.dumps(model.get_config()))
    assert type(config["n_outputs"]) is int and config["n_outputs"] == int(count)
    with torch.no_grad():
        actual = model(x)
        assert actual.shape == expected_shape
        assert actual.dtype == torch.float64
        restored = LISA.from_config(config).double().eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(restored(x), actual)


@pytest.mark.parametrize("attention", [False, True])
@pytest.mark.parametrize("subjects", [False, True])
@pytest.mark.parametrize("unmixing, bias", [(False, True), (True, True), (True, False)])
def test_lisa_interpretable_filters_compose_and_reconstruct(
    attention, unmixing, subjects, bias
):
    # These attention weights are obtained by setting the logits to log(a)
    # on the three Cartesian axes, using the degree-one harmonics.
    a = (
        np.array([[0.5, 1 / 3, 1 / 6], [1 / 6, 1 / 3, 0.5]])
        if attention else np.eye(3)
    )
    width = a.shape[0]
    u = np.array([[1.0, -2.0, 0.5], [0.5, 1.0, -1.0], [2.0, 0.0, 1.0]])
    b = np.array([0.25, -0.5, 1.0])
    if unmixing:
        u = u[:3 if subjects else 2, :width]
        b = b[:u.shape[0]] if bias else None
        spatial = u @ a
    else:
        spatial = a
        b = None
    bank = np.array(
        [
            [[1.0, 2.0, -1.0], [0.5, -1.0, 2.0]],
            [[-2.0, 1.0, 0.5], [1.0, 3.0, -0.5]],
            [[3.0, -1.0, 2.0], [-1.0, 0.5, 4.0]],
        ]
    )[..., :spatial.shape[0]]
    branches = 2 if subjects else spatial.shape[0]
    kernels = np.array(
        [[2.0, -1.0, 3.0], [-1.0, 4.0, 2.0], [1.0, 0.0, -2.0]]
    )[:branches]
    model = _minimal_lisa(
        n_chans=3,
        n_branches=branches,
        use_spatial_attention=attention,
        n_spatial_channels=2,
        n_spatial_harmonics=2,
        coordinates=np.eye(3),
        use_unmixing=unmixing,
        unmixing_bias=bias,
        n_unmix_channels=u.shape[0] if unmixing else None,
        n_subjects=2 if subjects else None,
        shared_subject_projection=subjects,
        temporal_kernel_size=3,
        temporal_padding_mode="reflect",
    )
    with torch.no_grad():
        if attention:
            log_a = np.log(a)
            c = np.sqrt(3 / (4 * np.pi))
            coefficients = np.stack(
                [np.zeros(2), -log_a[:, 1] / c, log_a[:, 2] / c, -log_a[:, 0] / c],
                axis=1,
            )
            model.spatial_attention.coefficients.copy_(torch.tensor(coefficients))
        if unmixing:
            model.unmixing.weight.copy_(torch.tensor(u).unsqueeze(-1))
            if bias:
                model.unmixing.bias.copy_(torch.tensor(b))
            else:
                assert model.unmixing.bias is None
        if subjects:
            model.subject_projection.weights.copy_(torch.tensor(bank))
        model.temporal_filter.weight.copy_(torch.tensor(kernels).unsqueeze(1))
    x = np.array(
        [[1.0, 2.0, -1.0, 3.0], [0.0, -2.0, 4.0, 1.0], [3.0, 0.0, 1.0, -2.0]]
    )

    def check_filters(selector, expected_spatial, expected_bias):
        filters = model.interpretable_filters(selector)
        assert set(filters) == {"spatial_filters", "spatial_bias", "temporal_filters"}
        torch.testing.assert_close(
            filters["spatial_filters"], torch.tensor(expected_spatial, dtype=torch.float32)
        )
        if expected_bias is None:
            assert filters["spatial_bias"] is None
        else:
            torch.testing.assert_close(
                filters["spatial_bias"], torch.tensor(expected_bias, dtype=torch.float32)
            )
        torch.testing.assert_close(
            filters["temporal_filters"], torch.tensor(kernels, dtype=torch.float32)
        )
        return filters

    if subjects:
        check_filters(None, bank[:2] @ spatial, None if b is None else bank[:2] @ b)
        selections = [
            (0, bank[0]), (1, bank[1]), (-1, (bank[0] + bank[1]) / 2), (-2, bank[2])
        ]
    else:
        selections = [(None, np.eye(branches))]
    for selector, s in selections:
        filters = check_filters(
            selector, s @ spatial, None if b is None else s @ b
        )
        # Independent padded cross-correlation of the returned spatial signal.
        reconstructed = filters["spatial_filters"].numpy() @ x
        if filters["spatial_bias"] is not None:
            reconstructed += filters["spatial_bias"].numpy()[:, None]
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(reconstructed, ((0, 0), (1, 1)), mode="reflect"), 3, axis=-1
        )
        reconstructed = (windows * filters["temporal_filters"].numpy()[:, None]).sum(-1)
        torch.testing.assert_close(
            model.forward_interpretable(
                torch.tensor(x, dtype=torch.float32)[None], selector
            ),
            torch.tensor(reconstructed, dtype=torch.float32)[None],
        )


def test_lisa_unmixing_bias_config_round_trip():
    model = _minimal_lisa(use_unmixing=True, unmixing_bias=False)
    config = json.loads(json.dumps(model.get_config()))
    assert config["unmixing_bias"] is False
    restored = LISA.from_config(config)
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.unmixing.bias is None
    x = torch.randn(2, 2, 4)
    torch.testing.assert_close(restored(x), model(x))


@pytest.mark.parametrize(
    "subjects, selector", [(False, None), (True, None), (True, 1), (True, -2)]
)
def test_lisa_readout_is_detached_snapshot_and_preserves_state(subjects, selector):
    model = _minimal_lisa(
        use_unmixing=not subjects,
        n_subjects=2 if subjects else None,
        shared_subject_projection=subjects,
        n_decoder_blocks=1,
        drop_prob=0.5,
    ).double().train()
    model.decoder[0].batchnorm1.eval()  # deliberately mixed train/eval modes
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    modes = [module.training for module in model.modules()]
    rng = torch.random.get_rng_state()
    filters = model.interpretable_filters(selector)
    assert modes == [module.training for module in model.modules()]
    assert torch.equal(rng, torch.random.get_rng_state())
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)
    for tensor in filters.values():
        if tensor is not None:
            assert not tensor.requires_grad and tensor.grad_fn is None
            assert tensor.dtype == torch.float64
            assert tensor.device == model.temporal_filter.weight.device
            tensor.add_(17)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)

    filters = model.interpretable_filters(selector)
    snapshots = {
        name: value.clone() for name, value in filters.items() if value is not None
    }
    with torch.no_grad():
        model.temporal_filter.weight.add_(3)
        if subjects:
            model.subject_projection.weights.add_(5)
        else:
            model.unmixing.weight.add_(5)
            model.unmixing.bias.add_(7)
    for name, value in snapshots.items():
        torch.testing.assert_close(filters[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("selector", [2, -3, True, 0.0, np.int64(0), torch.tensor(0)])
def test_lisa_readout_rejects_non_scalar_or_invalid_subject(selector):
    with pytest.raises(ValueError):
        _subject_model().interpretable_filters(selector)


def test_lisa_disabled_subjects_reject_selectors():
    model = _minimal_lisa()
    with pytest.raises(ValueError, match="disabled"):
        model.forward_interpretable(torch.ones(1, 2, 4), 0)
    with pytest.raises(ValueError, match="disabled"):
        model.interpretable_filters(-1)
    with pytest.raises(ValueError):
        _subject_model(shared=False).interpretable_filters(-2)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"use_spatial_attention": 1}, "use_spatial_attention"),
        ({"use_unmixing": 1}, "use_unmixing"),
        ({"n_branches": 0}, "n_branches"),
        ({"n_branches": True}, "n_branches"),
        ({"use_spatial_attention": True}, "coordinates"),
        ({"use_spatial_attention": True, "coordinates": [[1, 0, 0]]}, "shape"),
        (
            {"use_spatial_attention": True, "coordinates": [[1, 0, 0], [0, 0, 0]]},
            "undefined",
        ),
        (
            {"use_spatial_attention": True, "coordinates": [[1, 0, 0], [0, np.nan, 1]]},
            "finite",
        ),
        ({"use_spatial_attention": True, "coordinates": "bad"}, "coordinates"),
        ({"use_spatial_attention": True, "n_spatial_channels": 0}, "n_spatial_channels"),
        ({"use_spatial_attention": True, "n_spatial_harmonics": 0}, "n_spatial_harmonics"),
        ({"use_unmixing": True, "unmixing_bias": 1}, "unmixing_bias"),
        ({"use_unmixing": True, "n_unmix_channels": 0}, "n_unmix_channels"),
        ({"use_unmixing": True, "n_unmix_channels": 3}, "n_branches"),
        ({"n_branches": 3}, "n_branches"),
        ({"n_subjects": 0}, "n_subjects"),
        ({"n_subjects": 2, "shared_subject_projection": 1}, "shared"),
        ({"temporal_kernel_size": 0}, "temporal_kernel_size"),
        ({"temporal_kernel_size": 2}, "temporal_kernel_size"),
        ({"temporal_kernel_size": 1.5}, "temporal_kernel_size"),
        (
            {"temporal_kernel_size": None, "sfreq": 100, "temporal_kernel_seconds": 0},
            "temporal_kernel_seconds",
        ),
        (
            {"temporal_kernel_size": None, "sfreq": 100, "temporal_kernel_seconds": np.inf},
            "temporal_kernel_seconds",
        ),
        ({"temporal_kernel_size": None}, "sfreq"),
        ({"temporal_filter_bands": [(None, 12.0)]}, "sfreq"),
        ({"freeze_temporal_filters": 1}, "freeze_temporal_filters"),
        ({"sfreq": 100, "temporal_filter_bands": 5}, "cutoff pairs"),
        ({"sfreq": 100, "temporal_filter_bands": []}, "must not be empty"),
        ({"sfreq": 100, "temporal_filter_bands": [(None, 10.0)] * 3}, "number of bands"),
        ({"sfreq": 100, "temporal_filter_bands": [(None, None)]}, "cutoff"),
        ({"sfreq": 100, "temporal_filter_bands": [(10.0,)]}, "cutoff"),
        ({"sfreq": 100, "temporal_filter_bands": [(None, 0.0)]}, "cutoff"),
        ({"sfreq": 100, "temporal_filter_bands": [(50.0, None)]}, "cutoff"),
        ({"sfreq": 100, "temporal_filter_bands": [(None, True)]}, "cutoff"),
        ({"sfreq": 100, "temporal_filter_bands": [(20.0, 10.0)]}, "low cutoff"),
        ({"n_decoder_blocks": -1}, "n_decoder_blocks"),
        ({"n_decoder_blocks": 1, "decoder_channels": 0}, "decoder_channels"),
        ({"n_decoder_blocks": 1, "decoder_kernel_size": 2}, "decoder_kernel_size"),
        ({"n_decoder_blocks": 1, "decoder_dilation_base": 0}, "decoder_dilation_base"),
        ({"n_decoder_blocks": 1, "decoder_dilation_period": 0}, "decoder_dilation_period"),
        ({"n_decoder_blocks": 1, "decoder_glu_dilation": 0}, "decoder_glu_dilation"),
        ({"n_decoder_blocks": 1, "decoder_activation": nn.ReLU()}, "decoder_activation"),
        ({"n_decoder_blocks": 1, "drop_prob": 1}, "drop_prob"),
        ({"n_decoder_blocks": 0, "drop_prob": False}, "drop_prob"),
        ({"n_decoder_blocks": 0, "drop_prob": 0.2}, "drop_prob"),
        ({"n_decoder_blocks": 1, "glu_drop_prob": 1}, "glu_drop_prob"),
        ({"n_decoder_blocks": 1, "glu_drop_prob": -0.1}, "glu_drop_prob"),
        ({"n_decoder_blocks": 1, "glu_drop_prob": np.nan}, "glu_drop_prob"),
        ({"n_decoder_blocks": 0, "glu_drop_prob": False}, "glu_drop_prob"),
        ({"n_decoder_blocks": 0, "glu_drop_prob": 0.2}, "glu_drop_prob"),
        ({"output_mode": "invalid"}, "output_mode"),
        ({"window_pooling": "invalid"}, "window_pooling"),
        ({"output_mode": "sequence", "sequence_head_activation": None}, "sequence_head_activation"),
        ({"output_mode": "sequence", "sequence_head_kernel_size": 0}, "sequence_head_kernel_size"),
        ({"output_mode": "sequence", "sequence_head_stride": 0}, "sequence_head_stride"),
        ({"output_mode": "sequence", "sequence_head_padding": -1}, "sequence_head_padding"),
        ({"output_mode": "sequence", "sequence_head_batch_norm": 1}, "sequence_head_batch_norm"),
        ({"temporal_padding_mode": "invalid"}, "padding_mode"),
        (
            {"temporal_padding_mode": "reflect", "temporal_kernel_size": 5, "n_times": 2},
            "at least 3",
        ),
        (
            {"temporal_padding_mode": "circular", "temporal_kernel_size": 5, "n_times": 1},
            "at least 2",
        ),
        (
            {"output_mode": "sequence", "sequence_head_kernel_size": 5,
             "sequence_head_padding": 0, "n_times": 4},
            "at least 5",
        ),
    ],
)
def test_lisa_rejects_invalid_configuration(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _minimal_lisa(**kwargs)


def test_lisa_ignores_disabled_stage_arguments_and_preserves_config():
    inactive = dict(
        coordinates="unused",
        n_spatial_channels=0,
        n_spatial_harmonics=0,
        n_unmix_channels=0,
        unmixing_bias="unused",
        shared_subject_projection="unused",
        temporal_kernel_seconds=-1,
        decoder_channels=0,
        decoder_kernel_size=0,
        decoder_dilation_base=0,
        decoder_dilation_period=0,
        decoder_glu_dilation=0,
        decoder_activation=None,
        sequence_head_activation=None,
        sequence_head_kernel_size=0,
        sequence_head_stride=0,
        sequence_head_padding=-1,
        sequence_head_batch_norm="unused",
    )
    model = _minimal_lisa(**inactive)
    config = json.loads(json.dumps(model.get_config()))
    assert {name: config[name] for name in inactive} == inactive
    restored = LISA.from_config(config)
    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    for instance in (model, restored):
        with torch.no_grad():
            instance.temporal_filter.weight.fill_(1)
            torch.testing.assert_close(instance.forward_interpretable(x), x)


@pytest.mark.parametrize("count", [True, np.bool_(True), torch.tensor(True), 0, 1.5, "2"])
def test_lisa_invalid_output_counts(count):
    with pytest.raises(ValueError, match="n_outputs"):
        _minimal_lisa(n_outputs=count)
    model = _minimal_lisa()
    with pytest.raises(ValueError, match="n_outputs"):
        model.reset_head(count)


@pytest.mark.parametrize("count", [np.int64(2), torch.tensor(2)])
def test_lisa_integer_output_counts_survive_config(count):
    model = _minimal_lisa(n_outputs=count)
    assert type(model.n_outputs) is int and model.n_outputs == 2
    config = json.loads(json.dumps(model.get_config()))
    assert type(config["n_outputs"]) is int and config["n_outputs"] == 2


@pytest.mark.parametrize("selector_mode", ["omitted", "explicit"])
@pytest.mark.parametrize("execution", ["script", "compile", "export"])
def test_lisa_mixed_subjects_with_variable_length_sequence(execution, selector_mode):
    if execution == "script" and not hasattr(torch.jit, "script"):
        pytest.skip("TorchScript is unavailable")

    model = _minimal_lisa(
        n_branches=1,
        n_subjects=2,
        shared_subject_projection=True,
        sfreq=100,
        output_mode="sequence",
        sequence_head_activation=nn.Identity,
        sequence_head_kernel_size=1,
        sequence_head_padding=0,
    ).eval()
    with torch.no_grad():
        model.subject_projection.weights.copy_(
            torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]], [[7.0, 11.0]]])
        )
        model.temporal_filter.weight.fill_(1)
        model.final_layer[1].weight.fill_(1)
        model.final_layer[1].bias.zero_()
    selectors = torch.tensor([0, -1, -2, 1])
    omitted = selector_mode == "omitted"
    x = torch.arange(32, dtype=torch.float32).reshape(4, 2, 4)
    if execution == "script":
        run = torch.jit.script(model)
    elif execution == "compile":
        # Verify full graph capture of routing without repeating the expensive
        # default-model Inductor test.
        run = torch.compile(model, backend="eager", fullgraph=True)
    elif omitted:
        run = torch.export.export(
            model,
            (x,),
            strict=False,
            dynamic_shapes=({2: torch.export.Dim("time", min=2, max=128)},),
        ).module()
    else:
        run = torch.export.export(
            model,
            (x, selectors),
            strict=False,
            dynamic_shapes=({2: torch.export.Dim("time", min=2, max=128)}, None),
        ).module()
    matrices = torch.tensor([[[2.0, 3.0]]] if omitted else [
        [[1.0, 2.0]],
        [[2.0, 3.0]],
        [[7.0, 11.0]],
        [[3.0, 4.0]],
    ])
    with torch.no_grad():
        for length in (4, 7):
            signal = torch.arange(8 * length, dtype=torch.float32).reshape(4, 2, length)
            expected = matrices @ signal
            actual = run(signal) if omitted else run(signal, selectors)
            torch.testing.assert_close(actual, expected)


def test_lisa_matches_original_forward_and_backward():
    """Numerical parity with the original LISA implementation.

    Reference implementation:
    https://github.com/ivsemenkov/LISA/blob/6dfcf607bd30f9f4dea5ac07c7e65004e84ad9f7/src/lisa/model/nn_modules.py

    Reference values were generated using the unmodified source on CPU
    with PyTorch 2.10.0 and SciPy 1.17.0, in float64 and eval mode. The original
    configuration has 3D attention, square unmixing, individual subject
    projections, ordinary convolution, two decoder blocks and a single_conv
    head (stride 2), with no spatial dropout, temporal gating, post-filter
    GELU or time reduction.

    The original attention parameter Z has shape (A, H, H, 1) and stores
    harmonic k at i=k%H, j=k//H. Its assignment and gradient were transposed
    to the port's harmonic order. All other parameters and BN statistics
    were mapped directly. Both models construct the basis before .double().
    """
    model = LISA(
        n_chans=4,
        n_times=19,
        n_outputs=2,
        sfreq=100,
        coordinates=[
            [1.0, 2.0, 3.0],
            [-2.0, 1.0, 1.0],
            [1.0, -3.0, 2.0],
            [2.0, 1.0, -2.0],
        ],
        n_spatial_channels=3,
        n_spatial_harmonics=3,
        n_branches=2,
        n_subjects=2,
        temporal_kernel_size=3,
        n_decoder_blocks=2,
        output_mode="sequence",
        sequence_head_stride=2,
        sequence_head_padding=0,
        sequence_head_batch_norm=True,
    ).double().eval()
    # Deterministic values in an explicit order, independent of registration
    # order. Corresponding original modules: spatial_module.self_attention.Z,
    # unmixing_layer, subject_layer.A, temporal_filter,
    # temporal_module.conv_blocks and feature_projection.{conv,batch_norm}.
    names = [
        "spatial_attention.coefficients",
        "unmixing.weight",
        "unmixing.bias",
        "subject_projection.weights",
        "temporal_filter.weight",
    ]
    for block in range(2):
        for layer in ("conv1", "conv2", "conv3", "batchnorm1", "batchnorm2"):
            names.extend(f"decoder.{block}.{layer}.{p}" for p in ("weight", "bias"))
        for layer in ("batchnorm1", "batchnorm2"):
            names.extend(
                f"decoder.{block}.{layer}.{p}" for p in ("running_mean", "running_var")
            )
    names.extend(f"final_layer.1.{p}" for p in ("weight", "bias"))
    names.extend(
        f"final_layer.2.{p}" for p in ("weight", "bias", "running_mean", "running_var")
    )
    state = model.state_dict()
    with torch.no_grad():
        for i, name in enumerate(names):
            target = state[name]
            t = torch.arange(target.numel(), dtype=torch.float64)
            values = 0.32 * torch.sin(0.73 * t + 0.37 * (i + 1)) + 0.16 * torch.cos(
                1.17 * t - 0.23 * (i + 1)
            )
            if name.endswith("running_var") or (
                name.endswith("weight")
                and ("batchnorm" in name or name == "final_layer.2.weight")
            ):
                values = 1.0 + 0.5 * values
            target.copy_(values.reshape_as(target))

    t = torch.arange(2 * 4 * 19, dtype=torch.float64)
    x = (torch.sin(0.19 * t) + 0.3 * torch.cos(0.73 * t)).reshape(2, 4, 19)
    x.requires_grad_()
    subjects = torch.tensor([1, 0])
    z = model.forward_interpretable(x, subjects)
    y = model(x, subjects)
    loss = (
        y * torch.linspace(-0.7, 1.1, y.numel(), dtype=y.dtype).reshape_as(y)
    ).sum()
    loss.backward()

    expected_z = [
        [
            [
                0.0455006799569, 0.0973553908493, 0.0988717985722,
                0.0967327578085, 0.0907791258776, 0.082770321309,
                0.0755335181437, 0.071567925498, 0.0718138578849,
                0.0752124008065, 0.079278688578, 0.0813954133094,
                0.0801663514853, 0.0761393758203, 0.0715300573337,
                0.0690866224637, 0.0706749526152, 0.0763052997794,
                0.0833222163192,
            ],
            [
                -0.103835356331, -0.157954604814, -0.158411230093,
                -0.160658793178, -0.164267622828, -0.168071545186,
                -0.17073800084, -0.171425370347, -0.170193286624,
                -0.16795748818, -0.16601275332, -0.165367425324,
                -0.166228889781, -0.16790225349, -0.169153705924,
                -0.168853044249, -0.166567404729, -0.162802966747,
                -0.125454038883,
            ],
        ],
        [
            [
                0.1389403107, 0.289735428793, 0.281666343591,
                0.273554424982, 0.268794584646, 0.268748543518,
                0.272089129016, 0.275525281645, 0.275536520888,
                0.270230840005, 0.260376859585, 0.249081758089,
                0.240276615329, 0.236778634843, 0.238915471121,
                0.244410611215, 0.249586341211, 0.25126966602,
                0.246461240195,
            ],
            [
                0.249823999762, 0.380133866928, 0.379514828691,
                0.379174637073, 0.378784553026, 0.378068424527,
                0.376960522285, 0.375654540482, 0.374518231344,
                0.373916699603, 0.374034029218, 0.374783873276,
                0.375854416361, 0.376864759888, 0.377553119535,
                0.377901133096, 0.378131253016, 0.378578983179,
                0.297563437862,
            ],
        ],
    ]
    expected_y = [
        [
            [
                0.0871514291349, 0.0996072998789, 0.0956107073973,
                0.0903121971491, 0.0891928698192, 0.0911867142584,
                0.0940062681856, 0.0947023360894, 0.129005899709,
            ],
            [
                0.525975956289, 0.516540002559, 0.518147148524,
                0.52382863209, 0.527371895409, 0.526842145166,
                0.525839248993, 0.52466402241, 0.502204094737,
            ],
        ],
        [
            [
                0.0872426863326, 0.0995893212923, 0.0956366370331,
                0.0903777284318, 0.0891417493722, 0.0910146375601,
                0.0937876507053, 0.0944418585122, 0.128915192515,
            ],
            [
                0.525786718659, 0.516465692566, 0.518085769458,
                0.523728680081, 0.527323213373, 0.526911919338,
                0.52600976508, 0.524912037791, 0.502408916551,
            ],
        ],
    ]
    # The reference computes phi in float32; the port computes it in float64.
    torch.testing.assert_close(
        z, torch.tensor(expected_z, dtype=z.dtype), rtol=1e-6, atol=1e-8
    )
    torch.testing.assert_close(
        y, torch.tensor(expected_y, dtype=y.dtype), rtol=1e-6, atol=1e-8
    )

    # Two independent summaries read every gradient element without storing
    # a large fixture: signed linear projection and Euclidean norm.
    def fingerprint(gradient):
        flat = gradient.flatten()
        weights = torch.linspace(-1, 1, flat.numel(), dtype=flat.dtype)
        return torch.stack([(flat * weights).sum(), flat.norm()])

    gradients = {
        "spatial_attention.coefficients": [7.19945524798e-05, 0.000124475755177],
        "unmixing.weight": [5.03449889746e-05, 0.000364396003703],
        "unmixing.bias": [-0.000683530946624, 0.00156632674115],
        "subject_projection.weights": [-0.00299943482987, 0.00285106351307],
        "temporal_filter.weight": [-0.002904495133, 0.00377154674972],
        "decoder.0.conv1.weight": [0.00419088106143, 0.00352870426775],
        "decoder.0.conv1.bias": [0.00982215973822, 0.00911628187973],
        "decoder.0.conv2.weight": [-0.00934525279441, 0.00540702021658],
        "decoder.0.conv2.bias": [0.0590390863405, 0.0421608604414],
        "decoder.0.conv3.weight": [0.236312960439, 0.147153286305],
        "decoder.0.conv3.bias": [-0.348254955226, 0.416279785048],
        "decoder.0.batchnorm1.weight": [0.00319078785832, 0.00258577343651],
        "decoder.0.batchnorm1.bias": [0.0117330365247, 0.010846635155],
        "decoder.0.batchnorm2.weight": [-0.0192509456823, 0.0136467382237],
        "decoder.0.batchnorm2.bias": [0.0741817206842, 0.0536543048361],
        "decoder.1.conv1.weight": [0.247219542575, 0.169318314318],
        "decoder.1.conv1.bias": [-0.627547772448, 0.580355093503],
        "decoder.1.conv2.weight": [-0.21812402428, 0.195279286318],
        "decoder.1.conv2.bias": [-0.510937867948, 0.538665443362],
        "decoder.1.conv3.weight": [0.332094602932, 0.837910930337],
        "decoder.1.conv3.bias": [0.487013566336, 1.04327609475],
        "decoder.1.batchnorm1.weight": [-0.203616822687, 0.203367452339],
        "decoder.1.batchnorm1.bias": [-0.584433449646, 0.530923079862],
        "decoder.1.batchnorm2.weight": [-0.476106467583, 0.46915438248],
        "decoder.1.batchnorm2.bias": [-0.5234970702, 0.557126619504],
        "final_layer.1.weight": [0.375417639479, 0.361833596367],
        "final_layer.1.bias": [9.62201578098, 9.05536898926],
        "final_layer.2.weight": [0.79826040634, 0.864110759925],
        "final_layer.2.bias": [8.33142857143, 7.78629250802],
    }
    parameters = dict(model.named_parameters())
    assert set(parameters) == set(gradients)
    torch.testing.assert_close(
        fingerprint(x.grad),
        torch.tensor([0.000437626967345, 8.45934408653e-05], dtype=x.dtype),
        rtol=2e-5,
        atol=1e-10,
    )
    for name, expected in gradients.items():
        torch.testing.assert_close(
            fingerprint(parameters[name].grad),
            torch.tensor(expected, dtype=x.dtype),
            rtol=2e-5,
            atol=1e-10,
            msg=lambda msg: f"{name}: {msg}",
        )
