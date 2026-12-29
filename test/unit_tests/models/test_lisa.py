"""Behavioral regression tests for LISA."""

import mne
import numpy as np
import pytest
import torch
from scipy.signal import firwin
from torch import nn
from torch.nn.functional import conv1d

from braindecode.models import LISA


def _chs_info(positions):
    names = [f"MEG{i}" for i in range(len(positions))]
    chs_info = mne.create_info(names, sfreq=100, ch_types="mag")["chs"]
    for channel, position in zip(chs_info, positions):
        channel["loc"][:3] = position
    return chs_info


def _small_lisa(**kwargs):
    """Two branches on three sensors along the axes."""
    params = dict(
        chs_info=_chs_info(np.eye(3)),
        n_times=16,
        n_outputs=2,
        sfreq=100,
        n_branches=2,
        n_spatial_channels=4,
        n_spatial_harmonics=2,
        temporal_kernel_size=3,
        n_decoder_blocks=1,
    )
    return LISA(**(params | kwargs)).eval()


def test_lisa_spherical_attention():
    # Closed-form real harmonics, through degree two, in (l, m) order.
    # Cartesian polynomials are independent of the model's Legendre evaluation.
    coordinates = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 2.0, -2.0],
            [-2.0, 1.0, 2.0],
        ]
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

    # Only the direction counts: rescale each position.
    scales = np.array([[2], [3], [0.5], [4], [0.25]])
    model = LISA(
        chs_info=_chs_info(coordinates * scales),
        n_outputs=1,
        n_branches=2,
        n_spatial_channels=2,
        n_spatial_harmonics=3,
        use_unmixing=False,
    )
    with torch.no_grad():
        model.spatial_attention.coefficients.copy_(torch.tensor(coefficients))
    torch.testing.assert_close(
        model.interpretable_filters()["spatial_filters"],
        torch.tensor(expected_weights, dtype=torch.float32),
    )


@pytest.mark.parametrize("attention", [False, True])
@pytest.mark.parametrize("unmixing", [False, True])
@pytest.mark.parametrize("n_subjects", [None, 3])
def test_lisa_filters_reproduce_the_branch_signals(attention, unmixing, n_subjects):
    # Width that reaches the temporal filter when no stage maps to n_branches.
    n_branches = 2 if unmixing or n_subjects else 4 if attention else 3
    model = _small_lisa(
        n_branches=n_branches,
        use_spatial_attention=attention,
        use_unmixing=unmixing,
        n_subjects=n_subjects,
    )
    x = torch.randn(4, 3, 16)
    subjects = torch.tensor([2, 0, 1, 2]) if n_subjects else None
    filters = model.interpretable_filters()
    spatial, bias = filters["spatial_filters"], filters["spatial_bias"]
    assert (bias is None) == (not unmixing)
    if n_subjects:
        assert spatial.shape == (3, n_branches, 3)
        mean_signal = spatial.mean(0) @ x
        spatial = spatial[subjects]
        if unmixing:
            mean_signal = mean_signal + bias.mean(0)[:, None]
            bias = bias[subjects]
    signal = spatial @ x
    if unmixing:
        signal = signal + bias[..., None]

    def temporal(branches):
        kernels = filters["temporal_filters"].unsqueeze(1)
        return conv1d(branches, kernels, padding=1, groups=n_branches)

    torch.testing.assert_close(
        model.forward_interpretable(x, subjects), temporal(signal)
    )
    if n_subjects:  # no index: the mean of the subjects
        torch.testing.assert_close(
            model.forward_interpretable(x), temporal(mean_signal)
        )
    # The filters are copies: editing them leaves the model unchanged.
    before = {name: value.clone() for name, value in model.state_dict().items()}
    for value in filters.values():
        if value is not None:
            assert not value.requires_grad
            value.add_(1)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_lisa_temporal_filter_bands_and_reset():
    bands = [(8.0, 12.0), (15.0, 25.0)]
    model = _small_lisa(
        n_branches=3, n_subjects=2, temporal_kernel_size=31, temporal_filter_bands=bands
    )
    expected = np.stack([firwin(31, band, pass_zero=False, fs=100) for band in bands])
    expected = torch.tensor(expected[[0, 1, 0]], dtype=torch.float32)  # cycled
    torch.testing.assert_close(
        model.interpretable_filters()["temporal_filters"], expected
    )
    assert model.temporal_filter.weight.requires_grad
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(17)
    model.reset_parameters()
    torch.testing.assert_close(
        model.interpretable_filters()["temporal_filters"], expected
    )
    # Four inputs: a PyTorch layer draws its weights in +-1 / sqrt(4).
    assert 0 < model.subject_projection.weights.abs().max() <= 0.5
    assert not (model.spatial_attention.coefficients == 17).any()


@pytest.mark.parametrize(
    "output_mode, n_times, shape",
    [
        ("mean", 21, (5, 7)),
        ("flatten", 16, (5, 7)),
        ("sequence", 21, (5, 7, 10)),
    ],
)
def test_lisa_heads(output_mode, n_times, shape):
    model = _small_lisa(output_mode=output_mode)
    model.reset_head(7)
    x = torch.randn(5, 3, n_times)
    output = model(x)
    assert output.shape == shape
    features = model(x, return_features=True)["features"]
    if output_mode == "mean":  # every sample has the same weight
        permuted = features[..., torch.randperm(n_times)]
        torch.testing.assert_close(model.final_layer(permuted), output)
    if output_mode == "flatten":  # built for one window length
        with pytest.raises(ValueError, match="n_times=16"):
            model(torch.randn(5, 3, 21))
    restored = LISA.from_config(model.get_config()).eval()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(x), output)


def test_lisa_decoder_dilations_and_dropout():
    model = _small_lisa(n_decoder_blocks=3, n_outputs=1, drop_prob=0.5)
    dilations = [
        m.dilation[0] for m in model.decoder.modules() if isinstance(m, nn.Conv1d)
    ]
    assert dilations == [1, 2, 2, 4, 8, 2, 16, 1, 2]
    x = torch.randn(4, 3, 64)
    assert (model(x, return_features=True)["features"] != 0).all()
    model.train()
    # One dropout, on the output of the block.
    dropped = model(x, return_features=True)["features"] == 0
    assert 0 < dropped.sum() < dropped.numel()


def test_lisa_published_configuration():
    positions = np.random.default_rng(0).normal(size=(208, 3))
    model = LISA(
        n_outputs=768,
        chs_info=_chs_info(positions),
        n_times=300,
        n_subjects=27,
        temporal_kernel_size=15,
        output_mode="sequence",
    )
    assert sum(p.numel() for p in model.parameters()) == 486_619
    assert model.get_output_shape() == (1, 768, 149)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_branches": 0}, "n_branches"),
        ({"n_spatial_channels": 0}, "n_spatial_channels"),
        ({"n_spatial_harmonics": 0}, "n_spatial_harmonics"),
        ({"n_spatial_harmonics": 120}, "overflow"),
        ({"n_subjects": 0}, "n_subjects"),
        ({"temporal_kernel_size": 0}, "temporal_kernel_size"),
        ({"n_decoder_blocks": -1}, "n_decoder_blocks"),
        ({"decoder_kernel_size": 0}, "decoder_kernel_size"),
        ({"decoder_dilations": ()}, "decoder_dilations"),
        ({"decoder_dilations": (1, 0)}, "decoder_dilations"),
        ({"decoder_glu_dilation": 0}, "decoder_glu_dilation"),
        ({"drop_prob": 1.5}, "drop_prob"),
        ({"sequence_head_kernel_size": 0}, "sequence_head_kernel_size"),
        ({"sequence_head_stride": 0}, "sequence_head_stride"),
        ({"output_mode": "window"}, "output_mode"),
        ({"output_mode": "sequence", "n_times": 2}, "at least 3"),
        ({"use_unmixing": False}, "4 channels reach the temporal filter"),
        ({"chs_info": _chs_info([[1, 0, 0], [0, 1, 0], [0, 0, 0]])}, "position"),
        ({"chs_info": _chs_info([[1, 0, 0], [0, 1, 0], [np.nan] * 3])}, "position"),
        ({"temporal_filter_bands": []}, "temporal_filter_bands"),
        ({"temporal_filter_bands": [(8.0, 12.0)] * 3}, "temporal_filter_bands"),
        ({"temporal_filter_bands": [(None, 12.0)]}, "pairs"),
        ({"temporal_filter_bands": [(8.0, 12.0, 20.0)]}, "pairs"),
        ({"temporal_filter_bands": [(8.0, 60.0)]}, "cutoff"),
        ({"temporal_filter_bands": [(12.0, 8.0)]}, "cutoff"),
        ({"temporal_filter_bands": [(8.0, 12.0)], "sfreq": None}, "sfreq"),
        ({"temporal_filter_bands": [(8.0, 12.0), (8.0, np.nan)]}, "finite"),
        ({"temporal_filter_bands": [(8.0, 12.0)], "sfreq": np.nan}, "sfreq"),
    ],
)
def test_lisa_rejects_invalid_configuration(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _small_lisa(**kwargs)


def test_lisa_subject_index_needs_subjects():
    with pytest.raises(ValueError, match="n_subjects"):
        _small_lisa()(torch.randn(2, 3, 16), torch.tensor([0, 1]))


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
    to the port's harmonic order. The subject matrices are transposed, since
    SubjectLayers stores (subject, in, out). All other parameters and BN
    statistics were mapped directly. Both models construct the basis before
    .double().
    """
    model = (
        LISA(
            n_times=19,
            n_outputs=2,
            sfreq=100,
            chs_info=_chs_info(
                [
                    [1.0, 2.0, 3.0],
                    [-2.0, 1.0, 1.0],
                    [1.0, -3.0, 2.0],
                    [2.0, 1.0, -2.0],
                ]
            ),
            n_spatial_channels=3,
            n_spatial_harmonics=3,
            n_branches=2,
            n_subjects=2,
            temporal_kernel_size=3,
            n_decoder_blocks=2,
            output_mode="sequence",
        )
        .double()
        .eval()
    )

    def port(name):
        """Name in the port of a layer of the original decoder blocks."""
        layers = {"conv2": "3.fn", "conv3": "6", "batchnorm1": "1", "batchnorm2": "4"}
        layers["conv1"] = "0.fn" if name.startswith("decoder.1") else "0"
        parts = name.split(".")
        return ".".join(layers.get(part, part) for part in parts)

    def original_layout(name, tensor):
        """View of a parameter of the port with the axes of the original."""
        return tensor.transpose(1, 2) if "subject" in name else tensor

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
            target = original_layout(name, state[port(name)])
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
    loss = (y * torch.linspace(-0.7, 1.1, y.numel(), dtype=y.dtype).reshape_as(y)).sum()
    loss.backward()

    expected_z = [
        [
            [
                0.0455006799569,
                0.0973553908493,
                0.0988717985722,
                0.0967327578085,
                0.0907791258776,
                0.082770321309,
                0.0755335181437,
                0.071567925498,
                0.0718138578849,
                0.0752124008065,
                0.079278688578,
                0.0813954133094,
                0.0801663514853,
                0.0761393758203,
                0.0715300573337,
                0.0690866224637,
                0.0706749526152,
                0.0763052997794,
                0.0833222163192,
            ],
            [
                -0.103835356331,
                -0.157954604814,
                -0.158411230093,
                -0.160658793178,
                -0.164267622828,
                -0.168071545186,
                -0.17073800084,
                -0.171425370347,
                -0.170193286624,
                -0.16795748818,
                -0.16601275332,
                -0.165367425324,
                -0.166228889781,
                -0.16790225349,
                -0.169153705924,
                -0.168853044249,
                -0.166567404729,
                -0.162802966747,
                -0.125454038883,
            ],
        ],
        [
            [
                0.1389403107,
                0.289735428793,
                0.281666343591,
                0.273554424982,
                0.268794584646,
                0.268748543518,
                0.272089129016,
                0.275525281645,
                0.275536520888,
                0.270230840005,
                0.260376859585,
                0.249081758089,
                0.240276615329,
                0.236778634843,
                0.238915471121,
                0.244410611215,
                0.249586341211,
                0.25126966602,
                0.246461240195,
            ],
            [
                0.249823999762,
                0.380133866928,
                0.379514828691,
                0.379174637073,
                0.378784553026,
                0.378068424527,
                0.376960522285,
                0.375654540482,
                0.374518231344,
                0.373916699603,
                0.374034029218,
                0.374783873276,
                0.375854416361,
                0.376864759888,
                0.377553119535,
                0.377901133096,
                0.378131253016,
                0.378578983179,
                0.297563437862,
            ],
        ],
    ]
    expected_y = [
        [
            [
                0.0871514291349,
                0.0996072998789,
                0.0956107073973,
                0.0903121971491,
                0.0891928698192,
                0.0911867142584,
                0.0940062681856,
                0.0947023360894,
                0.129005899709,
            ],
            [
                0.525975956289,
                0.516540002559,
                0.518147148524,
                0.52382863209,
                0.527371895409,
                0.526842145166,
                0.525839248993,
                0.52466402241,
                0.502204094737,
            ],
        ],
        [
            [
                0.0872426863326,
                0.0995893212923,
                0.0956366370331,
                0.0903777284318,
                0.0891417493722,
                0.0910146375601,
                0.0937876507053,
                0.0944418585122,
                0.128915192515,
            ],
            [
                0.525786718659,
                0.516465692566,
                0.518085769458,
                0.523728680081,
                0.527323213373,
                0.526911919338,
                0.52600976508,
                0.524912037791,
                0.502408916551,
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
    assert set(parameters) == {port(name) for name in gradients}
    torch.testing.assert_close(
        fingerprint(x.grad),
        torch.tensor([0.000437626967345, 8.45934408653e-05], dtype=x.dtype),
        rtol=2e-5,
        atol=1e-10,
    )
    for name, expected in gradients.items():
        torch.testing.assert_close(
            fingerprint(original_layout(name, parameters[port(name)].grad)),
            torch.tensor(expected, dtype=x.dtype),
            rtol=2e-5,
            atol=1e-10,
            msg=lambda msg: f"{name}: {msg}",
        )
