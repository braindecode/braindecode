# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)
from unittest.mock import patch
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest
import torch
from einops import rearrange
from mne.filter import create_filter, filter_data
from mne.time_frequency import psd_array_welch
from scipy.signal import butter, freqz
from scipy.signal import fftconvolve as fftconvolve_scipy
from scipy.signal import lfilter as lfilter_scipy
from torch import nn
from torch.nn.utils.parametrize import register_parametrization

from braindecode.functional import _real_dft, drop_path
from braindecode.models.ifnet import _SpatioTemporalFeatureBlock
from braindecode.models.labram import _SegmentPatch
from braindecode.models.tidnet import _BatchNormZG, _DenseSpatialFilter
from braindecode.modules import (
    CAT,
    CBAM,
    ECA,
    MLP,
    AvgPool2dWithConv,
    CATLite,
    CausalConv1d,
    ChannelMerger,
    ChebyshevGraphConv,
    Chomp1d,
    CombinedConv,
    DropPath,
    FeedForwardBlock,
    FilterBankLayer,
    GeneralizedGaussianFilter,
    LinearWithConstraint,
    MaxNormLinear,
    MaxNormParametrize,
    SafeLog,
    SEANetConv1d,
    SEANetResBlock,
    SqueezeAndExcitation,
    TDSConvEncoder,
    TimeDistributed,
)
from braindecode.modules.quantization import EMACodebook


@pytest.mark.parametrize("order", [1, 2, 4])
def test_chebyshev_graph_convolution_filters_each_laplacian_eigenmode(order):
    layer = ChebyshevGraphConv(2, 3, order).double()
    x = torch.randn(2, 3, 2, dtype=torch.float64)
    basis, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    values = torch.tensor([-0.8, 0.2, 0.9], dtype=torch.float64)
    laplacian = (basis * values) @ basis.T
    # Each eigenmode of the kth term is scaled by T_k(s) = cos(k arccos(s)).
    filtered = [
        (basis * (k * values.acos()).cos()) @ basis.T @ x for k in range(order)
    ]
    torch.testing.assert_close(
        layer(x, laplacian), layer.projection(torch.cat(filtered, dim=-1))
    )


def test_channel_merger_excludes_nonfinite_padded_channels():
    merger = ChannelMerger(out_channels=2, pos_dim=8, dropout=0)
    positions = torch.full((2, 2, 2), merger.invalid_value)
    positions[1, 0] = 0.5
    x = torch.full((2, 2, 3), float("nan"))
    x[1, 0] = torch.tensor([1.0, 2.0, 3.0])
    x.requires_grad_()
    merged = merger(x, positions)
    expected = torch.zeros_like(merged)
    expected[1] = x[1, 0].detach()
    torch.testing.assert_close(merged, expected)
    merged.sum().backward()
    grad = torch.zeros_like(x)
    grad[1, 0] = merger.heads.shape[0]
    torch.testing.assert_close(x.grad, grad)
    assert torch.isfinite(merger.heads.grad).all()
    measured_nan = x.detach().clone()
    measured_nan[1, 0, 0] = float("nan")
    assert torch.isnan(merger(measured_nan, positions)[1, :, 0]).all()


@pytest.mark.parametrize(
    "module_factory",
    [
        lambda time_first: TDSConvEncoder(
            num_features=12,
            block_channels=(3, 4),
            kernel_width=3,
            time_first=time_first,
        ),
    ],
)
def test_tds_blocks_layouts_and_torchscript(module_factory):
    """Both supported layouts are numerically equivalent and scriptable."""
    torch.manual_seed(0)
    time_first = module_factory(True).eval()
    batch_first = module_factory(False).eval()
    batch_first.load_state_dict(time_first.state_dict())

    time_first_inputs = torch.randn(11, 2, 12)
    batch_first_inputs = rearrange(
        time_first_inputs, "time batch features -> batch features time"
    )

    time_first_output = time_first(time_first_inputs)
    expected = rearrange(
        time_first_output, "time batch features -> batch features time"
    )
    actual = batch_first(batch_first_inputs)

    assert torch.allclose(actual, expected)
    assert torch.allclose(
        torch.jit.script(time_first)(time_first_inputs), time_first_output
    )
    assert torch.allclose(
        torch.jit.script(batch_first)(batch_first_inputs),
        actual,
    )


def test_chomp1d_zero_is_identity():
    x = torch.randn(2, 3, 11)

    out = Chomp1d(0)(x)

    assert out.shape == x.shape
    torch.testing.assert_close(out, x)


def old_maxnorm(
    weight: torch.Tensor, max_norm_val: float = 2.0, eps: float = 1e-5
) -> torch.Tensor:
    w = weight.clone()
    # clamp denominator ≥ max_norm_val/2, numerator ≤ max_norm_val
    # norm of each row (output unit), as Keras max_norm on a Dense kernel
    denom = w.norm(2, dim=1, keepdim=True).clamp(min=max_norm_val / 2)
    number = denom.clamp(max=max_norm_val)
    return w * (number / (denom + eps))


class OldCausalConv1d(nn.Conv1d):
    """Causal 1-dimensional convolution
    Code modified from [1]_ and [2]_.
    Parameters
    ----------
    in_channels : int
        Input channels.
    out_channels : int
        Output channels (number of filters).
    kernel_size : int
        Kernel size.
    dilation : int, optional
        Dilation (number of elements to skip within kernel multiplication).
        Default to 1.
    **kwargs :
        Other keyword arguments to pass to torch.nn.Conv1d, except for
        `padding`!!
    References
    ----------
    .. [1] https://discuss.pytorch.org/t/causal-convolution/3456/4
    .. [2] https://gist.github.com/paultsw/7a9d6e3ce7b70e9e2c61bc9287addefc
    """

    padding: torch.Tensor

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation=1,
        **kwargs,
    ):
        assert "padding" not in kwargs, (
            "The padding parameter is controlled internally by "
            f"{type(self).__name__} class. You should not try to override this"
            " parameter."
        )

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=(kernel_size - 1) * dilation,
            **kwargs,
        )

    def forward(self, X):
        out = super().forward(X)
        return out[..., : -self.padding[0]]


def _filfilt_in_torch_sytle(b, a, x_np):
    # Forward filtering
    forward_filtered = lfilter_scipy(
        b=b.astype(np.double), a=a.astype(np.double), x=x_np.astype(np.double), axis=-1
    )

    # Reverse the filtered signal a long time axis
    reversed_signal = np.flip(forward_filtered, axis=-1)

    # Backward filtering
    backward_filtered = lfilter_scipy(b=b, a=a, x=reversed_signal, axis=-1)

    # Reverse back to original order
    filtered_scipy = np.flip(backward_filtered, axis=-1)

    return filtered_scipy


def test_avgpool2dwithconv_matches_average_pooling_and_caches_input_device():
    module = AvgPool2dWithConv(kernel_size=(1, 4), stride=(1, 4))
    x = torch.randn(2, 3, 1, 16)

    out = module(x)
    expected = torch.nn.functional.avg_pool2d(
        x, kernel_size=(1, 4), stride=(1, 4)
    )

    torch.testing.assert_close(out, expected)
    assert module._pool_weights is not None
    assert module._pool_weights.device == x.device
    assert module._pool_weights.dtype == x.dtype


def test_avgpool2dwithconv_cache_requires_exact_device_identity():
    module = AvgPool2dWithConv(kernel_size=(1, 4), stride=(1, 4))
    weight_shape = (3, 1, 1, 4)

    class FakeTensor:
        def __init__(self, device, dtype):
            self.device = torch.device(device)
            self.dtype = dtype

        def size(self):
            return torch.Size(weight_shape)

        def is_inference(self):
            return False

    module._pool_weights = FakeTensor("cuda:0", torch.float32)
    same_device = FakeTensor("cuda:0", torch.float32)
    other_device = FakeTensor("cuda:1", torch.float32)

    assert module._pool_weights_match_input(same_device, weight_shape)
    assert not module._pool_weights_match_input(other_device, weight_shape)


def test_avgpool2dwithconv_trains_after_an_inference_mode_forward():
    module = AvgPool2dWithConv(kernel_size=(1, 4), stride=(1, 4))
    with torch.inference_mode():
        module(torch.randn(2, 3, 1, 16))

    x = torch.randn(2, 3, 1, 16, requires_grad=True)
    module(x).sum().backward()
    assert x.grad is not None


def test_time_distributed():
    n_channels = 4
    n_times = 100
    feat_size = 5
    n_windows = 4
    batch_size = 2
    X = torch.rand((batch_size, n_windows, n_channels, n_times))

    feat_extractor = nn.Sequential(
        nn.Flatten(start_dim=1), nn.Linear(n_channels * n_times, feat_size)
    )
    model = TimeDistributed(feat_extractor)

    out = model(X)
    out2 = [model(X[:, [i]]) for i in range(X.shape[1])]
    out2 = torch.stack(out2, dim=1).flatten(start_dim=2)

    assert out.shape == (batch_size, n_windows, feat_size)
    assert torch.allclose(out, out2, atol=1e-4, rtol=1e-4)


def test_time_distributed_accepts_noncontiguous_input():
    batch_size = 4
    n_windows = 4
    n_channels = 3
    n_times = 10

    contiguous = torch.randn(batch_size, n_windows, n_channels, n_times)
    x = contiguous.transpose(0, 1)
    assert x.shape == contiguous.shape
    assert not x.is_contiguous()

    model = TimeDistributed(nn.Identity())

    out = model(x)

    assert out.shape == (batch_size, n_windows, n_channels * n_times)
    torch.testing.assert_close(
        out,
        x.reshape(batch_size, n_windows, n_channels * n_times),
    )


def test_reset_parameters():
    num_channels = 3

    bn = _BatchNormZG(num_channels)
    bn.reset_parameters()

    # Check running stats
    assert bn.running_mean.size(0) == num_channels
    assert torch.allclose(bn.running_mean, torch.zeros(num_channels))

    assert bn.running_var.size(0) == num_channels
    assert torch.allclose(bn.running_var, torch.ones(num_channels))

    # Check weight and bias
    assert bn.weight.size(0) == num_channels
    assert torch.allclose(bn.weight, torch.zeros(num_channels))

    assert bn.bias.size(0) == num_channels
    assert torch.allclose(bn.bias, torch.zeros(num_channels))


def test_dense_spatial_filter_forward_collapse_false():
    in_chans = 3
    growth = 8
    depth = 4
    in_ch = 1
    bottleneck = 4
    drop_prob = 0.0
    activation = torch.nn.LeakyReLU
    collapse = False

    dense_spatial_filter = _DenseSpatialFilter(
        in_chans, growth, depth, in_ch, bottleneck, drop_prob, activation, collapse
    )

    x = torch.rand(5, 3, 10)  # 3-dimensional input
    output = dense_spatial_filter(x)
    assert output.shape[:2] == torch.Size([5, 33])


@pytest.mark.parametrize(
    "bias_time,bias_spat", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "in_chans,n_filters_time,n_filters_spat",
    [(44, 40, 40), (1, 40, 40), (44, 40, 1), (44, 1, 1)],
)
@pytest.mark.parametrize("stride", [1, (3, 1)])
def test_combined_conv(
    bias_time, bias_spat, in_chans, n_filters_time, n_filters_spat, stride
):
    # 64 x 1000 samples took each case to ~1 GB; no branch of the merge depends on size.
    batch_size = 4
    timepoints = 200

    data = torch.rand([batch_size, 1, timepoints, in_chans])
    conv = CombinedConv(
        in_chans=in_chans,
        n_filters_time=n_filters_time,
        n_filters_spat=n_filters_spat,
        bias_spat=bias_spat,
        bias_time=bias_time,
        stride=stride,
    )

    combined_out = conv(data)
    sequential_out = conv.conv_spat(conv.conv_time(data))

    assert torch.isclose(combined_out, sequential_out, atol=1e-4).all()

    diff = combined_out - sequential_out
    assert ((diff**2).mean().sqrt() / sequential_out.std()) < 1e-5
    assert (diff.abs().median() / sequential_out.abs().median()) < 1e-5


@pytest.mark.parametrize(
    "hidden_features", [None, (10, 10), (50, 50, 50), [10, 10, 10]]
)
def test_mlp_increase(hidden_features):
    model = MLP(in_features=40, hidden_features=hidden_features)
    if hidden_features is None:
        assert len(model) == 6
    else:
        # For each layer that we add, the model
        # increase with 2 layers + 2 initial layers (input, output layer)
        assert len(model) == 2 * (len(hidden_features)) + 2


def test_segm_patch_not_learning():
    n_chans = 64
    patch_size = 200
    embed_dim = 200
    n_segments = 5
    X = []
    for i in range(n_segments):
        if i % 2 == 0:
            X.append(torch.zeros((n_chans, patch_size)))
        else:
            X.append(torch.ones((n_chans, patch_size)))

    n_times = patch_size * n_segments
    X = torch.concat(X, dim=1)

    assert n_times == X.shape[-1]

    module = _SegmentPatch(
        n_times=n_times,
        n_chans=n_chans,
        patch_size=patch_size,
        emb_dim=embed_dim,
        learned_patcher=False,
    )

    with torch.no_grad():
        # Adding batch dimension
        X_split = module(X.unsqueeze(0))

        assert X_split.shape[1] == n_chans
        assert X_split.shape[2] == n_times // patch_size
        assert X_split.shape[3] == embed_dim

        assert torch.allclose(X_split[0, 0, 0].sum(), torch.zeros(1))
        assert torch.equal(X_split[0, 0, 1].unique(), torch.ones(1))


@pytest.fixture(scope="module")
def x_metainfo():
    return {
        "batch_size": 2,
        "n_chans": 64,
        "patch_size": 200,
        "n_segments": 5,
        "n_times": 1000,
        "X": torch.zeros((2, 64, 1000)),
    }


def test_segm_patch(x_metainfo):
    module = _SegmentPatch(
        n_times=x_metainfo["n_times"],
        n_chans=x_metainfo["n_chans"],
        patch_size=x_metainfo["patch_size"],
        emb_dim=x_metainfo["patch_size"],
    )

    with torch.no_grad():
        # Adding batch dimension
        X_split = module(x_metainfo["X"])
        assert X_split.shape[0] == x_metainfo["batch_size"]
        assert X_split.shape[1] == x_metainfo["n_chans"]
        assert X_split.shape[2] == x_metainfo["n_times"] // x_metainfo["patch_size"]
        assert X_split.shape[3] == x_metainfo["patch_size"]


def test_drop_path_prob_1(x_metainfo):
    """
    Test that the DropPath module sets the input tensor to zero.
    """

    module = DropPath(drop_prob=1)

    with torch.no_grad():
        # Adding batch dimension
        X_zeros = module(x_metainfo["X"])
        assert torch.allclose(X_zeros, torch.zeros_like(x_metainfo["X"]))


def test_drop_path_prob_0(x_metainfo):
    """
    Test that the DropPath module using prob equal 0
    """

    module = DropPath(drop_prob=0)

    with torch.no_grad():
        # Adding batch dimension
        X_original = module(x_metainfo["X"])
        assert torch.allclose(X_original, x_metainfo["X"])


def test_drop_path_default_keeps_input_in_training():
    """The default DropPath drops nothing, also in training mode."""
    x = torch.randn(4, 3, 10)
    module = DropPath().train()

    torch.testing.assert_close(module(x), x)


def test_drop_path_representation():
    drop_prob = 0.5
    module = DropPath(drop_prob=0.5)
    expected_repr = f"p={drop_prob}"

    # Get the actual repr string
    actual_repr = repr(module)

    assert expected_repr in actual_repr


def test_drop_path_no_drop():
    x = torch.rand(3, 3)  # Example input tensor
    output = drop_path(x, drop_prob=0.0, training=False)
    assert torch.equal(output, x), (
        "Output should be equal to input when drop_prob is 0.0 or training is False."
    )


def test_drop_path_does_not_require_inplace_bernoulli():
    x = torch.ones(64, 3)

    with patch.object(
        torch.Tensor,
        "bernoulli_",
        side_effect=AssertionError("drop_path must not use in-place Bernoulli"),
    ):
        output = drop_path(x, drop_prob=0.5, training=True)

    assert output.shape == x.shape
    assert set(output.unique().tolist()).issubset({0.0, 2.0})


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_drop_path_preserves_tensor_contract_and_seed(dtype):
    x = torch.ones(64, 3, 4, dtype=dtype)

    torch.manual_seed(42)
    first = drop_path(x, drop_prob=0.5, training=True)
    torch.manual_seed(42)
    second = drop_path(x, drop_prob=0.5, training=True)

    assert torch.equal(first, second)
    assert first.shape == x.shape
    assert first.dtype == x.dtype
    assert first.device == x.device
    assert torch.equal(first, first[:, :1, :1].expand_as(first))
    assert set(first.unique().tolist()).issubset({0.0, 2.0})


@pytest.mark.parametrize("drop_prob", [-0.1, 1.1, float("nan")])
def test_drop_path_rejects_invalid_probability(drop_prob):
    with pytest.raises(RuntimeError):
        drop_path(torch.ones(2, 3), drop_prob=drop_prob, training=True)


def test_drop_path_scale_by_keep():
    x = torch.ones(64, 10)
    drop_prob = 0.2

    torch.manual_seed(0)
    scaled_output = drop_path(x, drop_prob=drop_prob, training=True, scale_by_keep=True)
    torch.manual_seed(0)
    unscaled_output = drop_path(
        x, drop_prob=drop_prob, training=True, scale_by_keep=False
    )

    keep_prob = 1 - drop_prob
    assert torch.equal(scaled_output, unscaled_output / keep_prob)


@pytest.mark.parametrize(
    "epilson, expected_repr",
    [
        (1e-6, "eps=1e-06"),
        (1e-4, "eps=0.0001"),
        (1e-8, "eps=1e-08"),
        (0.0, "eps=0.0"),
        (123.456, "eps=123.456"),
    ],
)
def test_safelog_extra_repr(epilson, expected_repr):
    """
    Test the extra_repr method of the SafeLog class to ensure it returns
    the correct string representation based on the eps value.

    Parameters
    ----------
    eps : float
        The epsilon value to initialize SafeLog with.
    expected_repr : str
        The expected string output from extra_repr.
    """
    # Initialize the SafeLog module with the given eps
    module = SafeLog(epilson)

    # Get the extra representation
    repr_output = module.extra_repr()

    # Assert that the extra_repr output matches the expected string
    assert repr_output == expected_repr, (
        f"Expected '{expected_repr}', got '{repr_output}'"
    )


@pytest.fixture
def sample_input():
    """Create a sample input tensor."""
    batch_size = 2
    n_chans = 8
    time_points = 1000
    return torch.randn(batch_size, n_chans, time_points)


def test_default_band_filters(sample_input):
    """Test that default band_filters are set correctly when None is provided."""
    n_chans = 8
    sfreq = 100
    layer = FilterBankLayer(n_chans=n_chans, sfreq=sfreq, band_filters=None)

    expected_band_filters = [(low, low + 4) for low in range(4, 36 + 1, 4)]
    assert layer.band_filters == expected_band_filters, (
        "Default band_filters not set correctly."
    )
    assert layer.n_bands == 9, "Number of bands should be 9."

    output = layer(sample_input)
    assert output.shape[1] == layer.n_bands, "Output band dimension mismatch."
    assert output.shape[2] == n_chans, "Output channel dimension mismatch."


def test_band_filters_as_int_warning(sample_input):
    """Test that providing band_filters as int raises a warning and sets band_filters correctly."""
    n_chans = 8
    sfreq = 100
    band_filters_int = 9
    with pytest.warns(UserWarning, match="Creating the filter banks equally divided"):
        layer = FilterBankLayer(
            n_chans=n_chans, sfreq=sfreq, band_filters=band_filters_int
        )

    expected_intervals = torch.linspace(4, 40, steps=band_filters_int + 1)
    expected_band_filters = [
        (low.item(), high.item())
        for low, high in zip(expected_intervals[:-1], expected_intervals[1:])
    ]

    assert layer.band_filters == expected_band_filters, (
        "band_filters not correctly set from int."
    )
    assert layer.n_bands == band_filters_int, (
        "Number of bands should match the provided int."
    )


def test_invalid_band_filters_raises_value_error():
    """Test that providing invalid band_filters raises a ValueError."""
    n_chans = 8
    sfreq = 100
    invalid_band_filters = "invalid_type"  # Not a list or int

    with pytest.raises(ValueError, match="`band_filters` should be a list of tuples"):
        FilterBankLayer(n_chans=n_chans, sfreq=sfreq, band_filters=invalid_band_filters)


def test_band_filters_none_defaults(sample_input):
    """
    Test that when band_filters is None and no n_bands or band_width are provided,
    the default 9 bands with 4Hz bandwidth are correctly initialized.
    """
    n_chans = 8
    sfreq = 100
    layer = FilterBankLayer(n_chans=n_chans, sfreq=sfreq, band_filters=None)

    # Define the expected default band_filters
    expected_band_filters = [(low, low + 4) for low in range(4, 36 + 1, 4)]

    # Assertions to verify band_filters and number of bands
    assert layer.band_filters == expected_band_filters, (
        "Default band_filters not set correctly when band_filters=None."
    )
    assert layer.n_bands == 9, "Number of bands should be 9 when band_filters=None."

    # Forward pass to ensure output shape is correct
    output = layer(sample_input)
    assert output.shape == (
        sample_input.shape[0],
        layer.n_bands,
        n_chans,
        sample_input.shape[2],
    ), "Output shape is incorrect when band_filters=None."


def test_band_filters_with_incorrect_tuple_length():
    """Test that providing band_filters with tuples not of length 2 raises a ValueError."""
    n_chans = 8
    sfreq = 100
    invalid_band_filters = [(4, 8), (12,)]  # Second tuple has only one element

    with pytest.raises(
        ValueError, match="The band_filters items should be splitable in 2 values"
    ):
        FilterBankLayer(n_chans=n_chans, sfreq=sfreq, band_filters=invalid_band_filters)


def test_iir_params_output_sos_warning(sample_input):
    """Test that providing iir_params with output='sos' raises a warning and modifies the output."""
    n_chans = 8
    sfreq = 100
    iir_params = {"output": "sos"}

    with pytest.warns(
        UserWarning, match="It is not possible to use second-order section"
    ):
        layer = FilterBankLayer(
            n_chans=n_chans,
            sfreq=sfreq,
            band_filters=None,
            method="iir",
            iir_params=iir_params,
        )

    assert layer.a_list is not None, "Filters should be initialized."
    assert layer.b_list is not None, "Filters should be initialized."

    assert layer.a_list[0].dtype == torch.float64, (
        "Filter coefficients should be float64."
    )
    assert iir_params == {"output": "sos"}, "The caller's dict should be unchanged."


def test_iir_params_without_output():
    """Without ``output``, the IIR design is ``"ba"`` and the caller's dict is kept."""
    iir_params = dict(order=4, ftype="butter")
    layer = FilterBankLayer(
        n_chans=2,
        sfreq=250,
        band_filters=[(8.0, 30.0)],
        method="iir",
        iir_params=iir_params,
    )

    b, a = butter(4, (8.0, 30.0), btype="bandpass", fs=250)
    np.testing.assert_allclose(layer.b_list[0], b, rtol=1e-12)
    np.testing.assert_allclose(layer.a_list[0], a, rtol=1e-12)
    assert iir_params == dict(order=4, ftype="butter")


def test_iir_params_invalid_output():
    """An ``output`` unknown to MNE raises instead of being replaced by ``"ba"``."""
    with pytest.raises(ValueError, match="'output' parameter.*'zpk'"):
        FilterBankLayer(
            n_chans=2,
            sfreq=250,
            method="iir",
            iir_params=dict(order=4, ftype="butter", output="zpk"),
        )


@pytest.mark.parametrize("method", ["iir", "fir"])
def test_forward_pass_filter_bank(method, sample_input):
    """Test the forward pass of the FilterBankLayer with IIR filtering."""
    n_chans = 8
    sfreq = 100
    layer = FilterBankLayer(
        n_chans=n_chans,
        sfreq=sfreq,
        band_filters=None,
        method=method,
    )

    output = layer(sample_input)
    assert output.shape == (
        sample_input.shape[0],
        layer.n_bands,
        n_chans,
        sample_input.shape[2],
    ), f"Output shape is incorrect for {method} filtering."


@pytest.mark.parametrize(
    "ftype", ["butterworth", "cheby1", "cheby1", "cheby2", "butter"]
)
@pytest.mark.parametrize("phase", ["forward", "causal", "zero", "zero-double"])
@pytest.mark.parametrize("l_freq, h_freq", [(4, 8), (8, 12), (13, 30)])
def test_filter_bank_layer_matches_mne_iir(l_freq, h_freq, phase, ftype):
    # Set random seeds for reproducibility
    torch.manual_seed(0)
    np.random.seed(0)

    # Test parameters
    n_chans = 22
    batch_size = 1
    n_times = 1000
    x = torch.randn(batch_size, n_chans, n_times, dtype=torch.float64)
    if ftype in ["butter", "buttord", "butterworth"]:
        iir_params = dict(ftype=ftype, output="ba", order=4)
    else:
        iir_params = dict(ftype=ftype, output="ba", order=4, rs=1, rp=1)

    filter_parameters = dict(
        sfreq=256, method="iir", iir_params=iir_params, phase=phase, verbose=False
    )

    mne_filter_parameters = filter_parameters.copy()
    if phase == "causal":
        mne_filter_parameters["phase"] = "forward"
    filts = create_filter(
        data=None, l_freq=l_freq, h_freq=h_freq, **mne_filter_parameters
    )  # creating iir filter

    # Initialize your FilterBankLayer
    filter_bank_layer = FilterBankLayer(
        n_chans=n_chans, band_filters=[(l_freq, h_freq)], **filter_parameters
    )
    filtered_signal_torch = filter_bank_layer(x)

    x_np = x.numpy().astype(np.float64)
    if phase in ("forward", "causal"):
        filtered_scipy = lfilter_scipy(
            b=filts["b"].astype(np.double),
            a=filts["a"].astype(np.double),
            x=x_np,
            axis=-1,
        )
    else:
        filtered_scipy = _filfilt_in_torch_sytle(b=filts["b"], a=filts["a"], x_np=x_np)
    # Compare the outputs
    np.testing.assert_array_almost_equal(
        filtered_signal_torch.numpy().flatten(),
        filtered_scipy.flatten(),
        err_msg=f"Filtered outputs do not match between FilterBankLayer "
        f"and MNE-Python for and band=({l_freq}-{h_freq})Hz",
    )


@pytest.mark.parametrize("phase", ["forward", "causal"])
def test_filter_bank_layer_matches_scipy_causal_fir(phase):
    """Test that causal FIR filtering matches scipy.signal.lfilter."""
    torch.manual_seed(0)
    np.random.seed(0)

    n_chans = 4
    batch_size = 2
    n_times = 512
    x = torch.randn(batch_size, n_chans, n_times, dtype=torch.float64)

    filter_bank_layer = FilterBankLayer(
        n_chans=n_chans,
        sfreq=128,
        band_filters=[(8, 30)],
        method="fir",
        phase=phase,
        filter_length=257,
        verbose=False,
    )

    filtered_signal_torch = filter_bank_layer(x)
    filt = filter_bank_layer.fir_list[0].detach().numpy().astype(np.double)
    filtered_scipy = lfilter_scipy(
        b=filt, a=np.array([1.0], dtype=np.double), x=x.numpy(), axis=-1
    )

    np.testing.assert_array_almost_equal(
        filtered_signal_torch.numpy().flatten(),
        filtered_scipy.flatten(),
        err_msg="Causal FIR outputs do not match scipy.signal.lfilter",
    )


def _band_pass_coefficients(kind):
    if kind == "iir":
        filt = create_filter(
            data=None,
            sfreq=128,
            l_freq=8,
            h_freq=30,
            method="iir",
            iir_params=dict(ftype="butter", order=4, output="ba"),
            verbose=False,
        )
        b = torch.tensor(filt["b"], dtype=torch.float64)
        a = torch.tensor(filt["a"], dtype=torch.float64)
    else:
        b = torch.tensor(
            create_filter(data=None, sfreq=128, l_freq=8, h_freq=30, verbose=False),
            dtype=torch.float64,
        )
        a = nn.functional.pad(torch.ones(1, dtype=torch.float64), (0, b.shape[0] - 1))
    return b, a


@pytest.mark.parametrize("both_directions", [False, True])
@pytest.mark.parametrize("kind", ["iir", "fir"])
def test_scripted_lfilter_equals_torchaudio(kind, both_directions):
    """The scripted lfilter/filtfilt give torchaudio's eager output bit for bit.

    Scripting torchaudio's own lfilter fails from PyTorch 2.15 on (its
    autograd.Function classes no longer compile), so braindecode scripts a
    copy of the ops torchaudio's scripted path runs.
    """
    from torchaudio.functional import filtfilt as filtfilt_torchaudio
    from torchaudio.functional import lfilter as lfilter_torchaudio

    from braindecode.functional._lfilter import (
        _scripted_filtfilt,
        _scripted_lfilter,
        filtfilt,
        lfilter,
    )

    torch.manual_seed(0)
    x = torch.randn(2, 3, 400, dtype=torch.float64)
    b, a = _band_pass_coefficients(kind)
    if both_directions:
        function, scripted_ops = filtfilt, _scripted_filtfilt
        reference = filtfilt_torchaudio
    else:
        function, scripted_ops = lfilter, _scripted_lfilter
        reference = lfilter_torchaudio
    expected = reference(x, a_coeffs=a, b_coeffs=b, clamp=False)

    assert torch.equal(function(x, a, b), expected)
    # The ops that the scripted graph runs, called directly (also in eager mode).
    _assert_equals_torchaudio(scripted_ops(x, a, b), expected)
    _assert_equals_torchaudio(torch.jit.script(function)(x, a, b), expected)


def _assert_equals_torchaudio(actual, expected):
    """Bit for bit on current torchaudio. Older releases (seen with 2.6) round
    their eager IIR recursion differently from the ops of their scripted path,
    so there the two agree to float64 rounding only."""
    if torch.equal(actual, expected):
        return
    import torchaudio

    version = tuple(int(p) for p in torchaudio.__version__.split("+")[0].split(".")[:2])
    assert version < (2, 11), "scripted lfilter is no longer bit-equal to torchaudio"
    torch.testing.assert_close(actual, expected)


def test_generic_lfilter_core_loop_matches_torchaudio():
    """The Python recursion used without torchaudio's private loop agrees with it."""
    from braindecode.functional._lfilter import (
        _generic_lfilter_core_loop,
        _lfilter_core_loop,
    )

    torch.manual_seed(0)
    waveform = torch.randn(2, 1, 300, dtype=torch.float64)
    b, a = _band_pass_coefficients("iir")
    a_flipped = (a / a[0]).flip(0).unsqueeze(0).contiguous()
    outputs = []
    for loop in (_lfilter_core_loop, _generic_lfilter_core_loop):
        padded = torch.zeros(2, 1, 300 + a.shape[0] - 1, dtype=torch.float64)
        loop(waveform.clone(), a_flipped, padded)
        outputs.append(padded)
    torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("phase", ["zero", "forward"])
@pytest.mark.parametrize("method", ["fir", "iir"])
def test_filter_bank_layer_scripts(phase, method):
    """FIR and IIR banks script and match eager after a model dtype conversion."""
    torch.manual_seed(0)
    layer = FilterBankLayer(
        n_chans=3,
        sfreq=128,
        band_filters=[(4, 8), (8, 30)],
        method=method,
        phase=phase,
        verbose=False,
    ).float().eval()
    x = torch.randn(2, 3, 512)
    with torch.no_grad():
        expected = layer(x)
        scripted = torch.jit.script(layer)
        torch.testing.assert_close(scripted(x), expected)


def test_iir_filterbank_half_matches_float64_design():
    """``.half()`` keeps the float64 IIR design: the output is the float64 one to float16 precision."""
    kwargs = dict(
        n_chans=2, sfreq=256, band_filters=[(4, 8), (8, 12)], method="iir", verbose=False
    )
    x = torch.randn(2, 2, 1024).half()
    expected = FilterBankLayer(**kwargs)(x.double())
    out = FilterBankLayer(**kwargs).half()(x)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out.double(), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
@pytest.mark.parametrize("method,phase", [("iir", "zero"), ("fir", "forward")])
def test_filter_bank_layer_float64_filtering_runs_on_mps(method, phase):
    """MPS has no float64: the filters recurse on the CPU and the bands come back on MPS."""
    layer = FilterBankLayer(
        n_chans=3,
        sfreq=128,
        band_filters=[(4, 8), (8, 30)],
        method=method,
        phase=phase,
        verbose=False,
    )
    x = torch.randn(2, 3, 512)
    out = layer.to("mps")(x.to("mps"))
    assert out.device.type == "mps"
    torch.testing.assert_close(out.cpu(), layer.cpu()(x), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "phase", ["linear", "zero", "zero-double", "minimum", "minimum-half"]
)
@pytest.mark.parametrize("fir_window", ["hamming", "hann"])
@pytest.mark.parametrize("fir_design", ["firwin", "firwin2"])
@pytest.mark.parametrize("l_freq, h_freq", [(4, 8), (8, 12), (13, 30)])
def test_filter_bank_layer_fftconvolve_comparison_fir(
    l_freq, h_freq, fir_design, fir_window, phase
):
    """
    Test that the FilterBankLayer applies FIR filters correctly across multiple channels
    by comparing its output to scipy's fftconvolve.
    """
    # ---------------------------
    # 1. Setup Test Parameters
    # ---------------------------

    # Set random seeds for reproducibility
    torch.manual_seed(0)
    np.random.seed(0)

    # Define parameters
    batch_size = 1
    n_chans = 22
    n_times = 1000
    sfreq = 256  # Sampling frequency in Hz
    # causal minimum-phase outputs are not delay-compensated, so "same" mode
    # does not apply; test_filter_bank_layer_bands_match_per_band_fftconvolve covers them.
    tolerance = 1e5 if phase.startswith("minimum") else 1e-4
    # Generate random input tensor: Shape (batch_size, n_chans, n_times)
    x = torch.randn(batch_size, n_chans, n_times).float()

    filter_parameters = dict(
        sfreq=sfreq,
        method="fir",
        phase=phase,
        filter_length=1024,  # If the filter length is not this side, nothing works
        l_trans_bandwidth=1.0,  # Narrower transition bandwidth
        h_trans_bandwidth=1.0,
        fir_window=fir_window,
        fir_design=fir_design,
        verbose=True,
    )

    # Create FIR filter using MNE:
    filt = create_filter(data=None, l_freq=l_freq, h_freq=h_freq, **filter_parameters)
    if phase == "zero-double":
        # MNE applies h forward and backward, so the response is h * h.
        filt = np.convolve(filt, filt)

    # Expand filter to match channels: Shape (1, n_chans, filter_length)
    filt_expanded = (
        torch.from_numpy(filt).unsqueeze(0).repeat(n_chans, 1).unsqueeze(0).float()
    )

    # ---------------------------
    # 2. Initialize FilterBankLayer
    # ---------------------------

    # Initialize the FilterBankLayer with one band
    filter_bank_layer = FilterBankLayer(
        n_chans=n_chans,
        band_filters=[(l_freq, h_freq)],
        # Increased filter length for better frequency resolution
        **filter_parameters,
    )

    # ---------------------------
    # 3. Apply FilterBankLayer
    # ---------------------------

    # Apply the filter bank to the input tensor
    # Expected output shape: (batch_size, n_bands, n_chans, n_times)
    filtered_output = filter_bank_layer(x)

    # Convert the FilterBankLayer output to NumPy for comparison
    filtered_torch_np = filtered_output.numpy()

    # Convert input tensor and filter to NumPy arrays
    x_numpy = x.numpy()  # Shape: (1, n_chans, n_times)
    filt_numpy = filt_expanded.numpy()  # Shape: (1, n_chans, filter_length)

    # Apply scipy's fftconvolve per Channel
    filtered_scipy = fftconvolve_scipy(x_numpy, filt_numpy, mode="same", axes=2)

    # Assert that all differences are below the tolerance
    assert np.allclose(filtered_torch_np, filtered_scipy, atol=tolerance), (
        f"Filtered outputs differ beyond the tolerance of {tolerance}."
    )


def test_filter_bank_layer_zero_double_matches_mne():
    """phase="zero-double" equals MNE's forward-backward filtering away from the edges."""
    x = np.random.default_rng(0).standard_normal((1, 2, 5000))
    bands = [(8, 12), (20, 30)]
    layer = FilterBankLayer(
        n_chans=2, sfreq=250.0, band_filters=bands, phase="zero-double", verbose=False
    ).double()
    # Existing checkpoints store the single-pass taps and their denominators.
    legacy_state = {}
    for i, (low, high) in enumerate(bands):
        taps = create_filter(None, 250.0, low, high, phase="zero-double", verbose=False)
        legacy_state[f"fir_list.{i}"] = torch.from_numpy(taps).float()
        denominator = torch.zeros(len(taps))
        denominator[0] = 1
        legacy_state[f"fir_a_list.{i}"] = denominator
    layer.load_state_dict(legacy_state, strict=True)
    out = layer(torch.from_numpy(x)).numpy()
    middle = slice(1500, 3500)
    for band, (l_freq, h_freq) in enumerate(bands):
        ref = filter_data(
            x[0], 250.0, l_freq, h_freq, phase="zero-double", verbose=False
        )
        np.testing.assert_allclose(
            out[0, band][:, middle], ref[:, middle], rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize("phase", ["zero", "minimum", "minimum-half"])
def test_filter_bank_layer_bands_match_per_band_fftconvolve(phase):
    """All FIR bands at once (filters of different lengths) equal each band's own convolution."""
    x = torch.randn(
        2, 3, 1000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    layer = FilterBankLayer(
        n_chans=3,
        sfreq=250,
        band_filters=[(4, 8), (13, 30), (30, 45)],
        phase=phase,
        verbose=False,
    ).double()
    assert len({fir.shape[-1] for fir in layer.fir_list}) > 1
    out = layer(x)
    for band, fir in enumerate(layer.fir_list):
        if phase in ("minimum", "minimum-half"):
            # causal filter: no delay compensation, the output starts at lag 0
            expected = fftconvolve_scipy(
                x.numpy(), fir.detach().numpy()[None, None], mode="full", axes=2
            )[..., : x.shape[-1]]
        else:
            expected = fftconvolve_scipy(
                x.numpy(), fir.detach().numpy()[None, None], mode="same", axes=2
            )
        np.testing.assert_allclose(out[:, band].numpy(), expected, atol=1e-10)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("phase", ["minimum", "minimum-half"])
def test_filter_bank_layer_minimum_phase_is_causal(phase, direct):
    """A minimum-phase FIR bank is causal and equals mne.filter.filter_data."""
    sfreq, n_times, onset = 250.0, 3000, 1500
    bands = [(8.0, 13.0), (13.0, 30.0)]
    x = torch.randn(
        1, 2, n_times, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    layer = FilterBankLayer(
        n_chans=2, sfreq=sfreq, band_filters=bands, phase=phase, verbose=False
    ).double()
    apply = layer._apply_fir_bank_direct if direct else layer

    # the output before `onset` does not depend on the input from `onset` on
    x_changed = x.clone()
    x_changed[..., onset:] = 0.0
    torch.testing.assert_close(
        apply(x_changed)[..., :onset], apply(x)[..., :onset], rtol=0, atol=1e-10
    )

    # same alignment as MNE (away from the edges, which MNE pads); the layer
    # keeps float32 coefficients, hence the tolerance
    out = apply(x).numpy()
    centre = slice(1000, 2000)
    for band, (l_freq, h_freq) in enumerate(bands):
        expected = filter_data(
            x.numpy(), sfreq, l_freq, h_freq, phase=phase, verbose=False
        )
        np.testing.assert_allclose(
            out[:, band, :, centre], expected[..., centre], atol=1e-6
        )


@pytest.mark.parametrize("phase", ["zero", "zero-double", "minimum"])
def test_filter_bank_layer_direct_bank_matches_fft_bank(phase):
    """The direct-convolution bank (HPU path) equals the FFT bank, filters of different lengths."""
    x = torch.randn(
        2, 3, 1000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    layer = FilterBankLayer(
        n_chans=3,
        sfreq=250,
        band_filters=[(4, 8), (13, 30), (30, 45)],
        phase=phase,
        verbose=False,
    ).double()
    assert len({fir.shape[-1] for fir in layer.fir_list}) > 1
    torch.testing.assert_close(
        layer._apply_fir_bank_direct(x), layer(x), rtol=0, atol=1e-10
    )


@pytest.mark.parametrize(
    "method", ["fir"]
)  # "iir" is not working to 4-8, 8-12, 12-16. I think "sos" solve, but not implemented in Torch.
@pytest.mark.parametrize(
    "l_freq, h_freq",
    [
        (4, 8),
        (8, 12),
        (12, 16),
        (16, 20),
        (20, 24),
        (24, 28),
        (28, 32),
        (32, 36),
        (36, 40),
    ],
)
def test_filter_bank_layer_psd(l_freq, h_freq, method):
    """
    Test the FilterBankLayer by analyzing the power spectral density (PSD) of
    the output using MNE.
    """
    # Test parameters
    sfreq = 256  # Sampling frequency in Hz
    duration = 5  # Duration in seconds
    t = np.arange(0, duration, 1 / sfreq)  # Time vector

    # Generate a composite signal with multiple sine waves
    freqs = [2, 4, 6, 10, 14, 18, 22, 26, 30, 34, 38]
    signals = [np.sin(2 * np.pi * freq * t) for freq in freqs]
    composite_signal = np.sum(signals, axis=0)

    # Convert the signal to a torch tensor
    composite_signal_torch = (
        torch.tensor(composite_signal, dtype=torch.float32).unsqueeze(0).unsqueeze(1)
    )

    # Initialize the FilterBankLayer
    filter_bank_layer = FilterBankLayer(
        n_chans=1,
        sfreq=sfreq,
        method=method,
        filter_length=1024,  # Making an huge filter
        l_trans_bandwidth=1.0,  # Narrower transition bands
        h_trans_bandwidth=1.0,  # Narrower transition bands
        band_filters=[(l_freq, h_freq)],
        verbose=False,
    )

    # Apply the FilterBankLayer to the composite signal
    filtered_signals = filter_bank_layer(composite_signal_torch)
    # Shape after squeezing: (n_times,)
    filtered_signal_np = filtered_signals.squeeze().detach().numpy()

    # Compute PSD using MNE
    psds, freqs = psd_array_welch(
        filtered_signal_np,
        sfreq=sfreq,
        fmin=0,
        fmax=sfreq / 2,
        n_fft=1024,
        average="mean",
        verbose=False,
    )

    # Identify frequencies within and outside the band
    idx_in_band = np.where((freqs >= l_freq) & (freqs <= h_freq))[0]
    idx_out_band = np.where((freqs < l_freq) | (freqs > h_freq))[0]

    # Calculate power in and out of the band
    power_in_band = np.sum(psds[idx_in_band])
    power_out_band = np.sum(psds[idx_out_band])

    # Assert that power in the band is significantly higher than outside
    assert power_in_band > 10 * power_out_band, (
        f"Power in band {l_freq}-{h_freq} Hz is not significantly higher "
        f"than outside the band."
    )


def test_filter_bank_layer_frequency_response():
    """
    Test the FilterBankLayer by analyzing the frequency responses of its filters.
    """
    # Test parameters
    sfreq = 256  # Sampling frequency in Hz

    # Define the frequency bands for the filter bank
    band_filters = [
        (4, 8),
        (8, 12),
        (12, 16),
        (16, 20),
        (20, 24),
        (24, 28),
        (28, 32),
        (32, 36),
        (36, 40),
    ]

    # Initialize the FilterBankLayer
    filter_bank_layer = FilterBankLayer(
        n_chans=1,
        sfreq=sfreq,
        band_filters=band_filters,
        filter_length=1024,
        l_trans_bandwidth=1.0,  # Narrower transition bands
        h_trans_bandwidth=1.0,
        method="fir",
        phase="zero",
        fir_window="hamming",
        fir_design="firwin",
        verbose=False,
    )

    num_fft = 1024  # Increase for higher frequency resolution

    # Prepare plots
    # Iterate over each filter in the filter bank
    for idx, ((l_freq, h_freq), b_value) in enumerate(
        zip(band_filters, filter_bank_layer.fir_list)
    ):
        # Extract filter coefficients
        b = b_value.detach().numpy()
        a = np.array([1.0])  # FIR filter, so a is [1.0]

        # Compute frequency response
        w, h = freqz(b, a, worN=num_fft, fs=sfreq)

        # Compute magnitude in dB
        h_dB = 20 * np.log10(np.abs(h) + 1e-12)  # Add epsilon to avoid log(0)

        # Programmatic verification
        # Define frequency ranges for passband and stopbands
        passband = (w >= l_freq) & (w <= h_freq)
        # Allow 2 Hz margin for transition bands, adjusted for higher frequencies
        margin = min(2.0, l_freq * 0.25)
        stopband_lower = w < (l_freq - margin)
        stopband_upper = w > (h_freq + margin)

        # Check that the gain in the passband is close to 0 dB
        passband_gain = h_dB[passband]
        assert np.all(passband_gain > -3), (
            f"Passband gain for filter {idx + 1} is not within acceptable range."
        )

        # Check that the gain in the stopbands is significantly attenuated
        stopband_gain = h_dB[stopband_lower | stopband_upper]
        # Adjust acceptable attenuation for higher frequencies
        attenuation_threshold = -40 if h_freq <= 20 else -30
        assert np.all(stopband_gain < attenuation_threshold), (
            f"Stopband attenuation for filter {idx + 1} is not sufficient."
        )


def test_initialization_valid_parameters():
    """
    Test that the GeneralizedGaussianFilter initializes correctly with valid parameters.
    """
    in_channels = 2
    sequence_length = 256
    sample_rate = 100.0  # Hz
    filter_layer = GeneralizedGaussianFilter(
        in_channels=in_channels,
        out_channels=in_channels,
        sequence_length=sequence_length,
        sample_rate=sample_rate,
        inverse_fourier=True,
    )
    assert isinstance(filter_layer, nn.Module), (
        "Filter layer should be an instance of nn.Module"
    )


def test_initialization_invalid_parameters():
    """
    Test that the GeneralizedGaussianFilter raises a ValueError when initialized with invalid parameters.
    """
    in_channels = 2
    out_channels = 5  # Not a multiple of in_channels
    sequence_length = 256
    sample_rate = 100.0  # Hz
    with pytest.raises(ValueError):
        GeneralizedGaussianFilter(
            in_channels=in_channels,
            out_channels=out_channels,  # Should raise an error
            sequence_length=sequence_length,
            sample_rate=sample_rate,
            inverse_fourier=True,
            f_mean=(10.0, 20.0),
            bandwidth=(5.0, 10.0),
            shape=(2.0, 2.5),
        )


def test_initialization_invalid_parameter_lengths():
    """GeneralizedGaussianFilter validates parameter lengths."""
    in_channels = 1
    sequence_length = 256
    sample_rate = 100.0
    # Mismatch f_mean length
    with pytest.raises(ValueError):
        GeneralizedGaussianFilter(
            in_channels=in_channels,
            out_channels=2,
            sequence_length=sequence_length,
            sample_rate=sample_rate,
            f_mean=(10.0,),
            bandwidth=(5.0, 5.0),
            shape=(2.0, 2.0),
        )
    # Mismatch bandwidth length
    with pytest.raises(ValueError):
        GeneralizedGaussianFilter(
            in_channels=in_channels,
            out_channels=2,
            sequence_length=sequence_length,
            sample_rate=sample_rate,
            f_mean=(10.0, 12.0),
            bandwidth=(5.0,),
            shape=(2.0, 2.0),
        )
    # Mismatch shape length
    with pytest.raises(ValueError):
        GeneralizedGaussianFilter(
            in_channels=in_channels,
            out_channels=2,
            sequence_length=sequence_length,
            sample_rate=sample_rate,
            f_mean=(10.0, 12.0),
            bandwidth=(5.0, 5.0),
            shape=(2.0,),
        )


def test_filter_construction_clamping():
    """
    Test that the filter parameters are clamped correctly during filter construction.
    """
    in_channels = 1
    out_channels = 1
    sequence_length = 256
    sample_rate = 100.0  # Hz
    filter_layer = GeneralizedGaussianFilter(
        in_channels=in_channels,
        out_channels=out_channels,
        sequence_length=sequence_length,
        sample_rate=sample_rate,
        f_mean=(50.0,),  # Above the clamp maximum
        bandwidth=(0.5,),  # Below the clamp minimum
        shape=(1.5,),  # Below the clamp minimum
    )
    filter_layer.construct_filters()
    f_mean_clamped = filter_layer.f_mean.data.item() * (sample_rate / 2)
    bandwidth_clamped = filter_layer.bandwidth.data.item() * (sample_rate / 2)
    shape_clamped = filter_layer.shape.data.item()
    assert f_mean_clamped <= 45.0, "f_mean should be clamped to a maximum of 45.0 Hz"
    assert np.round(bandwidth_clamped) >= 1.0, (
        "bandwidth should be clamped to a minimum of 1.0 Hz"
    )
    assert shape_clamped >= 2.0, "shape should be clamped to a minimum of 2.0"


def test_filter_construction_clamping_keeps_parameter_storage_and_gradients():
    """Clamping updates parameters in place while keeping them differentiable."""
    filter_layer = GeneralizedGaussianFilter(
        in_channels=1,
        out_channels=1,
        sequence_length=256,
        sample_rate=100.0,
    )
    with torch.no_grad():
        filter_layer.f_mean.fill_(1.1)
        filter_layer.bandwidth.fill_(0.001)
        filter_layer.shape.fill_(1.5)

    parameters = (
        filter_layer.f_mean,
        filter_layer.bandwidth,
        filter_layer.shape,
    )
    data_ptrs = tuple(parameter.data_ptr() for parameter in parameters)

    filter_layer.construct_filters().sum().backward()

    assert tuple(parameter.data_ptr() for parameter in parameters) == data_ptrs
    assert all(parameter.grad is not None for parameter in parameters)


def test_traced_filter_runs_without_parameter_mutation():
    """A traced filter must not replay eager parameter clamping."""
    filter_layer = GeneralizedGaussianFilter(
        in_channels=1,
        out_channels=1,
        sequence_length=128,
        sample_rate=100.0,
    ).eval()
    input_tensor = torch.randn(2, 1, 128)
    expected = filter_layer(input_tensor)

    traced_filter = torch.jit.trace(filter_layer, input_tensor)

    torch.testing.assert_close(traced_filter(input_tensor), expected)


@pytest.mark.parametrize("sequence_length", [120, 121])
@pytest.mark.parametrize("inverse_fourier", [True, False])
def test_generalized_gaussian_filter_real_dft_path_matches(
    monkeypatch, sequence_length, inverse_fourier
):
    """Forcing the real-valued DFT path (as on HPU) reproduces the
    ``torch.fft``-based path exactly, for odd and even ``sequence_length`` and
    for both ``inverse_fourier`` values, in outputs and in gradients."""
    torch.manual_seed(0)
    kwargs = dict(
        in_channels=1,
        out_channels=2,
        sequence_length=sequence_length,
        sample_rate=120,
        inverse_fourier=inverse_fourier,
        f_mean=(12.0, 28.0),
        bandwidth=(10.0, 16.0),
        shape=(2.0, 2.5),
        group_delay=(20.0, 20.0),
    )
    x = torch.randn(4, 6, 1, sequence_length)

    def run(force):
        module = GeneralizedGaussianFilter(**kwargs)
        if force:
            monkeypatch.setattr(_real_dft, "needs_real_dft", lambda t: True)
        out = module(x)
        out.square().sum().backward()
        monkeypatch.undo()
        return out.detach(), [p.grad for p in module.parameters()]

    ref_out, ref_grads = run(force=False)
    out, grads = run(force=True)
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
    for grad, ref_grad in zip(grads, ref_grads):
        torch.testing.assert_close(grad, ref_grad, rtol=1e-4, atol=1e-5)


def test_eca_invalid_kernel_size():
    """ECA requires odd kernel sizes for same padding."""
    with pytest.raises(ValueError):
        ECA(in_channels=4, kernel_size=4)


def test_cbam_invalid_kernel_size():
    """CBAM requires odd kernel sizes for same padding."""
    with pytest.raises(ValueError):
        CBAM(in_channels=4, reduction_rate=2, kernel_size=4)


@pytest.mark.parametrize(
    "kernel_size,dilation,stride",
    [
        (1, 1, 1),
        (3, 1, 2),
        (3, 2, 2),
    ],
)
def test_causalconv1d_matches_explicit_left_padding(kernel_size, dilation, stride):
    """CausalConv1d must match a left-padded convolution for every stride."""
    torch.manual_seed(0)
    causal = CausalConv1d(
        2,
        3,
        kernel_size=kernel_size,
        dilation=dilation,
        stride=stride,
    )
    x = torch.randn(4, 2, 17)
    left_padding = (kernel_size - 1) * dilation

    expected = torch.nn.functional.conv1d(
        torch.nn.functional.pad(x, (left_padding, 0)),
        causal.weight,
        causal.bias,
        stride=stride,
        padding=0,
        dilation=dilation,
        groups=causal.groups,
    )

    out = causal(x)

    assert out.shape[-1] == (x.shape[-1] - 1) // stride + 1
    torch.testing.assert_close(out, expected)


def test_causalconv1d_disallows_padding():
    """Padding argument is managed internally by CausalConv1d."""
    with pytest.raises(ValueError):
        CausalConv1d(1, 1, kernel_size=3, padding=0)


@pytest.mark.parametrize("padding_mode", ["reflect", "replicate", "circular"])
def test_causalconv1d_rejects_non_zero_padding_mode(padding_mode):
    """CausalConv1d always left-pads with zeros, so it refuses other modes."""
    with pytest.raises(ValueError, match="padding_mode"):
        CausalConv1d(1, 1, kernel_size=3, padding_mode=padding_mode)


@pytest.fixture
def input_linear_constraint():
    torch.manual_seed(0)
    return torch.randn(10, 5)  # Batch size of 10, input features of 5


@pytest.fixture
def layer_with_constraint():
    torch.manual_seed(0)
    return LinearWithConstraint(in_features=5, out_features=3, max_norm=1.0)


def test_weight_norm_constraint(input_linear_constraint, layer_with_constraint):
    """
    Test whether the weight norms do not exceed max_norm after forward pass.
    """
    layer_with_constraint(input_linear_constraint)
    # Calculate the L2 norm of each column (dim=0)
    weight_norms = layer_with_constraint.weight.data.norm(p=2, dim=1)
    assert torch.all(weight_norms <= layer_with_constraint.max_norm + 1e-6), (
        f"Weight norms {weight_norms} exceed max_norm {layer_with_constraint.max_norm}"
    )


def test_no_constraint_if_within_norm():
    """
    Test that weights within the max_norm are not altered after forward pass.
    """
    in_features = 3
    out_features = 2
    max_norm = 2.0
    layer = LinearWithConstraint(in_features, out_features, max_norm)

    # Initialize weights with norms less than or equal to max_norm
    with torch.no_grad():
        layer.weight.data = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    input = torch.randn(1, in_features)
    original_weights = layer.weight.data.clone()
    layer(input)

    # Weights should remain unchanged
    assert torch.allclose(layer.weight.data, original_weights), (
        "Weights were altered despite being within max_norm"
    )


@pytest.mark.parametrize("max_norm", [0.5, 1.0, 2.0])
def test_max_norm_parameter(max_norm):
    """
    Test that different max_norm values are respected.
    """
    in_features = 3
    out_features = 2
    layer = LinearWithConstraint(
        in_features=in_features, out_features=out_features, max_norm=max_norm
    )
    with torch.no_grad():
        layer.weight.data = torch.tensor([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    input = torch.randn(1, in_features)
    layer(input)
    weight_norms = layer.weight.data.norm(p=2, dim=1)
    assert torch.all(weight_norms <= max_norm + 1e-6), (
        f"For max_norm {max_norm}, weight norms {weight_norms} exceed max_norm"
    )


@pytest.mark.parametrize(
    "out_in",
    [
        (4, 8),
        (8, 16),
        (16, 32),
    ],
)
def test_new_vs_old_maxnorm_are_identical(out_in):
    out_features, in_features = out_in
    torch.manual_seed(0)
    W = torch.randn(out_features, in_features, requires_grad=True)

    W_ref = old_maxnorm(W, max_norm_val=2.0, eps=1e-5)

    layer = MaxNormLinear(
        in_features=in_features,
        out_features=out_features,
        max_norm_val=2.0,
        eps=1e-5,
        bias=True,
    )

    layer.weight = W.clone()

    W_new = layer.weight

    assert torch.allclose(W_ref, W_new, atol=1e-6), (
        f"MaxNorm mismatch: max|W_ref - W_new| = {(W_ref - W_new).abs().max():.3e}"
    )


def test_max_norm_linear_constrains_each_output_unit():
    """As Keras ``Dense(kernel_constraint=max_norm(c))``, the incoming weights
    of each output unit (a row of the torch weight) have norm at most ``c``,
    and rows already within the bound are unchanged."""
    layer = MaxNormLinear(in_features=3, out_features=3, max_norm_val=2.0)
    # Row 0 has norm ~2.6 > 2, rows 1-2 are within the bound; every column
    # has norm <= 2 except column 0 (norm ~2.6).
    W = torch.tensor([[1.5, 1.5, 1.5], [1.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
    layer.weight = W.clone()
    row_norms = layer.weight.detach().norm(dim=1)
    assert row_norms[0] == pytest.approx(2.0, abs=1e-3)
    torch.testing.assert_close(layer.weight.detach()[1:], W[1:], rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    "batch,in_ch,out_ch,length,kernel,dilation",
    [
        (1, 1, 1, 20, 3, 1),
        (2, 3, 4, 50, 5, 2),
        (4, 2, 2, 30, 7, 3),
    ],
)
def test_matches_padded_conv(batch, in_ch, out_ch, length, kernel, dilation):
    torch.manual_seed(0)
    # instantiate causal conv
    causal_new = CausalConv1d(
        in_ch, out_ch, kernel_size=kernel, dilation=dilation, bias=True
    )
    # clone weights/bias for reference conv
    causal_old = OldCausalConv1d(
        in_ch, out_ch, kernel_size=kernel, dilation=dilation, bias=True
    )

    causal_old.weight.data.copy_(causal_new.weight.data)
    causal_old.bias.data.copy_(causal_new.bias.data)

    # random input
    x = torch.randn(batch, in_ch, length)

    # causal output
    y_causal = causal_new(x)
    # reference: padded conv then trim right
    y_ref = causal_old(x)[..., :length]

    assert y_causal.shape == (batch, out_ch, length)
    assert torch.allclose(y_causal, y_ref, atol=1e-6), (
        "CausalConv1d differs from trimmed padded Conv1d"
    )


@pytest.mark.parametrize(
    "batch,in_ch,out_ch,length,kernel,dilation",
    [
        (1, 1, 1, 20, 3, 1),
        (2, 3, 4, 50, 5, 2),
    ],
)
def test_gradients_match_casual_conv(batch, in_ch, out_ch, length, kernel, dilation):
    torch.manual_seed(0)
    # new implementation
    causal_new = CausalConv1d(
        in_ch, out_ch, kernel_size=kernel, dilation=dilation, bias=True
    )
    # old implementation
    causal_old = OldCausalConv1d(
        in_ch, out_ch, kernel_size=kernel, dilation=dilation, bias=True
    )

    # sync parameters
    causal_old.weight.data.copy_(causal_new.weight.data)
    causal_old.bias.data.copy_(causal_new.bias.data)

    # random input with gradient tracking
    x_new = torch.randn(batch, in_ch, length, requires_grad=True)
    x_old = x_new.clone().detach().requires_grad_(True)

    # forward + backward new
    y_new = causal_new(x_new)
    loss_new = y_new.sum()
    loss_new.backward()

    # forward + backward old
    y_old = causal_old(x_old)[..., :length]
    loss_old = y_old.sum()
    loss_old.backward()

    # compare input gradients
    assert torch.allclose(x_new.grad, x_old.grad, atol=1e-6), (
        "Input gradients differ between new and old implementations"
    )

    # compare weight gradients
    assert torch.allclose(causal_new.weight.grad, causal_old.weight.grad, atol=1e-6), (
        "Weight gradients differ between new and old implementations"
    )

    # compare bias gradients
    assert torch.allclose(causal_new.bias.grad, causal_old.bias.grad, atol=1e-6), (
        "Bias gradients differ between new and old implementations"
    )


@pytest.mark.parametrize(
    "n_bands,kernel_sizes,expected_warning",
    [
        (2, [63], "Reducing number of bands"),  # n_bands > len(kernel_sizes)
        (1, [63, 31], "Reducing number of kernels"),  # n_bands < len(kernel_sizes)
        (1, [63], "not divisible by"),  # n_times % stride_factor != 0
    ],
)
def test_warning_conditions(n_bands, kernel_sizes, expected_warning):
    with catch_warnings(record=True) as w:
        simplefilter("always")
        _SpatioTemporalFeatureBlock(
            n_times=130,  # not divisible by 16
            in_channels=4,
            out_channels=8,
            kernel_sizes=kernel_sizes,
            n_bands=n_bands,
            stride_factor=16,
        )
        assert any(expected_warning in str(warn.message) for warn in w)


def test_multi_head_attention_explicit_scale_matches_manual_attention():
    from braindecode.modules import MultiHeadAttention

    torch.manual_seed(1126)
    scale = 8**-0.5
    mha = MultiHeadAttention(
        emb_size=8,
        num_heads=2,
        dropout=0.0,
        scale=scale,
    ).eval()
    x = torch.randn(1, 3, 8)

    queries = mha.rearrange_stack(mha.queries(x))
    keys = mha.rearrange_stack(mha.keys(x))
    values = mha.rearrange_stack(mha.values(x))
    attention = torch.softmax(
        torch.matmul(queries, keys.transpose(-2, -1)) * scale,
        dim=-1,
    )
    expected = mha.projection(
        mha.rearrange_unstack(torch.matmul(attention, values))
    )

    torch.testing.assert_close(mha(x), expected)


def test_multi_head_attention_supports_torch_2_0_sdpa(monkeypatch):
    import braindecode.functional.attention as attention
    from braindecode.modules import MultiHeadAttention

    received_queries = []

    def legacy_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False):
        received_queries.append(query)
        return value

    monkeypatch.setattr(attention.F, "scaled_dot_product_attention", legacy_sdpa)
    mha = MultiHeadAttention(emb_size=8, num_heads=2).eval()
    x = torch.randn(1, 3, 8)
    queries = mha.rearrange_stack(mha.queries(x))

    mha(x)
    mha.scale = 8**-0.5
    mha(x)

    torch.testing.assert_close(received_queries[0], queries)
    torch.testing.assert_close(
        received_queries[1], queries * (mha.scale * mha.head_dim**0.5)
    )


def test_sdpa_helper_dropout_matches_torch_sdpa():
    """With dropout, the helper's CPU math path draws the same masks as torch."""
    from braindecode.functional import scaled_dot_product_attention

    q, k, v = (torch.randn(2, 3, 7, 4, requires_grad=True) for _ in range(3))
    outs, grads = [], []
    for fn in (
        scaled_dot_product_attention,
        torch.nn.functional.scaled_dot_product_attention,
    ):
        torch.manual_seed(0)
        out = fn(q, k, v, dropout_p=0.3)
        outs.append(out)
        grads.append(torch.autograd.grad(out.square().sum(), (q, k, v)))
    torch.testing.assert_close(outs[0], outs[1])
    for g0, g1 in zip(*grads):
        torch.testing.assert_close(g0, g1)


def test_multi_head_attention_bool_mask():
    from braindecode.modules import MultiHeadAttention

    torch.manual_seed(42)
    mha = MultiHeadAttention(emb_size=16, num_heads=2)
    mha.eval()
    torch.manual_seed(42)
    x = torch.randn(1, 4, 16)

    # Boolean mask: True = ignore. Mask out positions 2 and 3.
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[:, 2:] = True

    out_masked = mha(x, mask=mask)
    out_no_mask = mha(x)
    assert out_masked.shape == out_no_mask.shape
    # Outputs should differ when mask is applied
    max_diff = (out_masked - out_no_mask).abs().max().item()
    assert max_diff > 1e-3, f"Mask had no effect: max_diff={max_diff}"


def test_multi_head_attention_invalid_emb_size():
    from braindecode.modules import MultiHeadAttention

    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(emb_size=33, num_heads=4)
    with pytest.raises(ValueError, match="positive"):
        MultiHeadAttention(emb_size=32, num_heads=4, head_dim=0)
    with pytest.raises(ValueError, match="positive"):
        MultiHeadAttention(emb_size=32, num_heads=0, head_dim=8)


def test_multi_head_attention_qkv_bias():
    from braindecode.modules import MultiHeadAttention

    torch.manual_seed(0)
    default = MultiHeadAttention(emb_size=8, num_heads=2)
    torch.manual_seed(0)
    explicit = MultiHeadAttention(emb_size=8, num_heads=2, qkv_bias=True)
    for (name, p), (name_e, p_e) in zip(
        default.state_dict().items(), explicit.state_dict().items()
    ):
        assert name == name_e and torch.equal(p, p_e)
    no_bias = MultiHeadAttention(emb_size=8, num_heads=2, qkv_bias=False)
    assert set(default.state_dict()) - set(no_bias.state_dict()) == {
        "keys.bias",
        "queries.bias",
        "values.bias",
    }
    assert no_bias(torch.randn(2, 3, 8)).shape == (2, 3, 8)


def test_sdpa_helper_fused_in_lazy_is_deprecated():
    """``fused_in_lazy`` shipped in 2.0.0 and has no effect: setting it warns."""
    from braindecode.functional import scaled_dot_product_attention

    q = torch.randn(1, 2, 3, 4)
    with catch_warnings():
        simplefilter("error")  # the default stays silent
        expected = scaled_dot_product_attention(q, q, q)
    for fused_in_lazy in (False, True):
        with pytest.warns(FutureWarning, match="removed in braindecode 2.2"):
            out = scaled_dot_product_attention(q, q, q, fused_in_lazy=fused_in_lazy)
        assert torch.equal(out, expected)
    compiled = torch.compile(
        lambda t: scaled_dot_product_attention(t, t, t, fused_in_lazy=True),
        backend="eager",
        fullgraph=True,
    )
    assert torch.equal(compiled(q), expected)


def test_patch_tokenizer():
    from braindecode.modules import PatchTokenizer

    # non-learnable: pure reshape, no parameters
    tok = PatchTokenizer(patch_size=200, n_times=1000)
    assert tok(torch.randn(2, 19, 1000)).shape == (2, 19, 5, 200)
    assert sum(p.numel() for p in tok.parameters()) == 0

    # learnable: strided conv maps each patch to emb_dim
    tok_l = PatchTokenizer(patch_size=200, n_times=1000, emb_dim=64, learnable=True)
    assert tok_l(torch.randn(2, 19, 1000)).shape == (2, 19, 5, 64)
    assert sum(p.numel() for p in tok_l.parameters()) > 0

    # non-divisible n_times is right-padded (warning at construction, never raises)
    with pytest.warns(UserWarning, match="padded"):
        tok_pad = PatchTokenizer(patch_size=200, n_times=950)
    assert tok_pad(torch.randn(2, 19, 950)).shape == (2, 19, 5, 200)

    # crop mode hard-drops the trailing samples instead of padding them
    x = torch.arange(2 * 3 * 950, dtype=torch.float32).reshape(2, 3, 950)
    tok_crop = PatchTokenizer(patch_size=200, n_times=950, on_non_divisible="crop")
    expected = x[..., :800].reshape(2, 3, 4, 200)
    assert torch.equal(tok_crop(x), expected)

    # error mode rejects non-divisible windows
    with pytest.raises(ValueError, match="not divisible"):
        PatchTokenizer(patch_size=200, n_times=950, on_non_divisible="error")

    # linear projection matches explicit per-patch Linear(patch_size, emb_dim)
    tok_linear = PatchTokenizer(
        patch_size=5,
        n_times=12,
        emb_dim=7,
        learnable=True,
        on_non_divisible="crop",
        projection="linear",
        output_order="patch_channel",
    )
    x = torch.randn(2, 3, 12)
    patches = x[..., :10].reshape(2, 3, 2, 5).transpose(1, 2)
    expected = tok_linear.proj(patches)
    assert torch.allclose(tok_linear(x), expected)
    assert set(tok_linear.state_dict()) == {"proj.weight", "proj.bias"}


@pytest.mark.parametrize(
    "kwargs, children",
    [
        ({}, set()),
        ({"emb_dim": 8, "learnable": True}, {"patcher"}),
        ({"emb_dim": 8, "learnable": True, "projection": "linear"}, {"proj"}),
    ],
)
def test_patch_tokenizer_registers_only_the_projection_it_uses(kwargs, children):
    """No parameter-free placeholder submodules (an Identity named ``proj``).

    Adapters select modules by name: peft LoRA with ``target_modules=["proj"]``
    (neuralbench's LaBraM and LUNA configs) matched the placeholder and raised
    "Target module Identity() is not supported".
    """
    from braindecode.modules import PatchTokenizer

    tok = PatchTokenizer(patch_size=50, n_times=200, **kwargs)
    assert set(dict(tok.named_children())) == children
    x = torch.randn(2, 3, 200)
    scripted = torch.jit.script(tok)
    assert torch.allclose(scripted(x), tok(x))


@pytest.mark.parametrize(
    "name, kwargs, targets",
    [
        ("Labram", dict(n_chans=128, n_times=200, n_outputs=2), ["qkv", "proj"]),
        (
            "LUNA",
            dict(n_chans=22, n_times=256, n_outputs=2, patch_size=40, num_queries=6,
                 embed_dim=96, depth=2, num_heads=2),
            ["qkv_proj", "proj"],
        ),
        ("CBraMod", dict(n_chans=4, n_times=400, n_outputs=2), ["self_attn_s", "self_attn_t"]),
    ],
)
def test_lora_target_names_reach_only_real_layers(name, kwargs, targets):
    """Every module a name-based adapter targets is a layer it can wrap."""
    import braindecode.models

    model = getattr(braindecode.models, name)(**kwargs)
    hit = [
        (n, type(m).__name__)
        for n, m in model.named_modules()
        if n.rsplit(".", 1)[-1] in targets
    ]
    assert hit
    assert not [h for h in hit if h[1] == "Identity"], hit
    peft = pytest.importorskip("peft")
    lora = peft.get_peft_model(model, peft.LoraConfig(r=2, target_modules=targets))
    assert any("lora_A" in n for n, _ in lora.named_parameters())


@pytest.mark.parametrize(
    "n_times, mode, step, expected",
    [(1001, "pad", 0, 6), (1001, "crop", 0, 5), (150, "pad", 0, 1), (1000, "pad", 180, 6),
     (1000, "crop", 180, 5), (920, "error", 180, 5), (1001, "error", 0, None), (150, "crop", 0, None)],
)  # fmt: skip
def test_patch_count_and_pad_or_crop(n_times, mode, step, expected):
    from braindecode.functional import pad_or_crop_to_patches, patch_count

    x = torch.randn(1, 2, n_times)
    if expected is None:
        with pytest.raises(ValueError):
            patch_count(n_times, 200, mode, step)
        return
    y = pad_or_crop_to_patches(x, 200, mode, step)
    assert patch_count(n_times, 200, mode, step) == expected
    assert y.unfold(-1, 200, step or 200).shape[2] == expected
    n = min(n_times, y.shape[-1])
    assert torch.equal(y[..., :n], x[..., :n]) and not y[..., n:].any()


@pytest.mark.parametrize(
    "n_times, patch_size, mode, step, message",
    [
        (8, 4, "typo", 0, "on_non_divisible"),
        (5, 4, "typo", 0, "on_non_divisible"),
        (0, 4, "pad", 0, "n_times"),
        (8, 0, "pad", 0, "patch_size"),
        (8, -2, "pad", 0, "patch_size"),
        (8, 4, "pad", -1, "step"),
    ],
)
def test_invalid_patch_geometry(n_times, patch_size, mode, step, message):
    from braindecode.functional import pad_or_crop_to_patches, patch_count
    from braindecode.modules import PatchTokenizer

    x = torch.empty(1, 2, n_times)
    with pytest.raises(ValueError, match=message):
        patch_count(n_times, patch_size, mode, step)
    with pytest.raises(ValueError, match=message):
        pad_or_crop_to_patches(x, patch_size, mode, step)
    if step == 0:
        with pytest.raises(ValueError, match=message):
            PatchTokenizer(patch_size, n_times, on_non_divisible=mode)(x)


def test_patch_tokenizer_rejects_empty_runtime_window():
    from braindecode.modules import PatchTokenizer

    tokenizer = PatchTokenizer(4, 8)
    empty = torch.empty(1, 2, 0)
    with pytest.raises(ValueError, match="n_times"):
        tokenizer.n_patches(0)
    with pytest.raises(ValueError, match="n_times"):
        tokenizer(empty)
    with pytest.raises(torch.jit.Error, match="n_times"):
        torch.jit.script(tokenizer)(empty)


def test_crop_tokenizer_uses_actual_window_length():
    from braindecode.modules import PatchTokenizer

    tokenizer = PatchTokenizer(4, 2, on_non_divisible="crop")
    x = torch.arange(9).reshape(1, 1, 9)
    torch.testing.assert_close(tokenizer(x), x[..., :8].reshape(1, 1, 2, 4))
    with pytest.raises(ValueError, match="one full patch"):
        tokenizer(x[..., :2])


@pytest.mark.parametrize(
    "n_times, expected",
    [(4, [[1, 2]]), (5, [[1, 2]]), (6, [[1, 2], [6, 0]]), (7, [[1, 2], [6, 7]])],
)
def test_gapped_patches_only_pad_a_measured_start(n_times, expected):
    from braindecode.functional import pad_or_crop_to_patches, patch_count

    x = torch.arange(1, n_times + 1)
    patches = pad_or_crop_to_patches(x, 2, "pad", step=5).unfold(0, 2, 5)
    torch.testing.assert_close(patches, torch.tensor(expected))
    assert patch_count(n_times, 2, "pad", step=5) == len(expected)


def test_pad_to_min_patches():
    """min_patches zero-pads a window short of that many patches, on the right
    or (center) with half the missing patches before it."""
    from braindecode.functional import pad_or_crop_to_patches

    x = torch.randn(1, 2, 500)  # 3 patches of 400 every 50, tiled
    assert torch.equal(pad_or_crop_to_patches(x, 400, "pad", 50, min_patches=3), x)
    y = pad_or_crop_to_patches(x, 400, "pad", 50, min_patches=30)
    assert y.shape[-1] == 400 + 29 * 50
    assert torch.equal(y[..., :500], x) and not y[..., 500:].any()
    y = pad_or_crop_to_patches(x, 400, "pad", 50, min_patches=30, center=True)
    assert y.shape[-1] == 400 + 29 * 50  # 27 missing: 13 before, 14 after
    assert torch.equal(y[..., 650:1150], x) and not y[..., :650].any()
    assert not y[..., 1150:].any()


def test_gated_linear_unit_geglu_semantics():
    """GatedLinearUnit halves the last dim and gates with the given activation."""
    from braindecode.modules import GatedLinearUnit

    glu = GatedLinearUnit()  # default GELU -> GEGLU
    x = torch.randn(2, 4, 10)
    value, gate = x.chunk(2, dim=-1)
    out = glu(x)
    assert out.shape == (2, 4, 5)
    assert torch.equal(out, value * torch.nn.functional.gelu(gate))


@pytest.mark.parametrize("shape", [(8, 4), (16, 22, 1, 25), (40, 1, 13)])
@pytest.mark.parametrize("max_norm", [0.25, 1.0, 5.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_max_norm_parametrize_matches_renorm(shape, max_norm, dtype):
    """The explicit rescale must match ``Tensor.renorm`` values and gradients."""
    torch.manual_seed(0)
    weight_ref = torch.randn(*shape, dtype=dtype, requires_grad=True)
    weight = weight_ref.detach().clone().requires_grad_()

    expected = weight_ref.renorm(p=2, dim=0, maxnorm=max_norm)
    output = MaxNormParametrize(max_norm)(weight)
    torch.testing.assert_close(output, expected)

    grad_output = torch.randn_like(expected)
    (expected * grad_output).sum().backward()
    (output * grad_output).sum().backward()
    torch.testing.assert_close(weight.grad, weight_ref.grad)

    row_norms = output.detach().reshape(shape[0], -1).norm(dim=1)
    assert (row_norms <= max_norm + 1e-6).all()


def test_max_norm_parametrize_does_not_call_renorm():
    """``renorm`` breaks on Intel Gaudi (HPU), so the forward must avoid it."""
    conv = nn.Conv1d(4, 8, kernel_size=3)
    register_parametrization(conv, "weight", MaxNormParametrize(0.5))
    with patch.object(
        torch.Tensor, "renorm", side_effect=AssertionError("renorm called")
    ):
        output = conv(torch.randn(2, 4, 16))
    assert output.shape == (2, 8, 14)
    row_norms = conv.weight.detach().reshape(8, -1).norm(dim=1)
    assert (row_norms <= 0.5 + 1e-6).all()


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_max_norm_parametrize_is_scriptable(dtype, tmp_path):
    """Save/load preserves the dtype-dependent rescale and empty-input branch."""
    module = MaxNormParametrize(0.5)
    path = tmp_path / "maxnorm.pt"
    torch.jit.script(module).save(str(path))
    scripted = torch.jit.load(str(path))
    for shape in [(8, 4, 1, 3), (0, 3), (3, 0)]:
        weight = torch.randn(shape, dtype=dtype)
        torch.testing.assert_close(scripted(weight), module(weight))


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("max_norm", [0.0, 1.0])
def test_max_norm_parametrize_boundary_values_and_gradients(dtype, max_norm):
    """Zero, tiny, below/at/above-limit rows agree with a full-precision reference."""
    weight = torch.tensor(
        [
            [0.0, 0.0],
            [1e-5, 0.0],
            [0.5, 0.0],
            [1.0, 0.0],
            [1.0 + 1e-8, 0.0],
            [3.0, 4.0],
        ],
        dtype=dtype,
        requires_grad=True,
    )
    reference_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    weight_ref = weight.detach().to(reference_dtype).requires_grad_()
    expected = weight_ref.renorm(p=2, dim=0, maxnorm=max_norm)
    output = MaxNormParametrize(max_norm)(weight)
    assert output.dtype == dtype
    torch.testing.assert_close(output, expected.to(dtype))
    # Nonuniform upstream derivatives exercise tangential as well as radial terms.
    grad_output = torch.tensor([0.25, -0.5], dtype=dtype).expand_as(weight)
    (output * grad_output).sum().backward()
    (expected * grad_output.to(reference_dtype)).sum().backward()
    assert torch.isfinite(output).all()
    assert torch.isfinite(weight.grad).all()
    torch.testing.assert_close(weight.grad, weight_ref.grad.to(dtype))
    if max_norm == 1.0:
        torch.testing.assert_close(output[:4], weight[:4], rtol=0, atol=0)
        torch.testing.assert_close(weight.grad[:4], grad_output[:4], rtol=0, atol=0)
        if dtype == torch.float64:
            assert output[4].norm() <= max_norm


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (2, 0, 4)])
def test_max_norm_parametrize_empty_matches_renorm(dtype, shape):
    weight = torch.empty(shape, dtype=dtype, requires_grad=True)
    output = MaxNormParametrize(1.0)(weight)
    torch.testing.assert_close(output, weight.renorm(p=2, dim=0, maxnorm=1.0))
    output.sum().backward()
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


def test_max_norm_parametrize_rejects_negative_limit():
    with pytest.raises(ValueError, match="max_norm must be >= 0"):
        MaxNormParametrize(-1.0)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("activation", [nn.GELU, nn.SiLU, nn.PReLU])
@pytest.mark.parametrize("precision", ["float32", "float64", "autocast"])
@pytest.mark.parametrize("mode", ["train", "eval", "mixed"])
@pytest.mark.parametrize("drop_p", [0.0, 0.2])
def test_feed_forward_block_compatibility(gated, activation, precision, mode, drop_p):
    """Preserve historical initialization, checkpoints, modes and exact arithmetic."""
    width = 13 if gated else 32
    torch.manual_seed(17)
    if gated:
        reference = nn.Module()
        reference.fc1 = nn.Linear(8, width, bias=False)
        reference.fc_gate = nn.Linear(8, width, bias=False)
        reference.fc2 = nn.Linear(width, 8, bias=False)
        reference.activation = activation()
        reference.dropout1 = nn.Dropout(drop_p)
        reference.dropout2 = nn.Dropout(drop_p)
    else:
        reference = nn.Sequential(
            nn.Linear(8, width), activation(), nn.Dropout(drop_p), nn.Linear(width, 8)
        )
    rng = torch.get_rng_state()
    torch.manual_seed(17)
    options = dict(hidden_features=width, gated=True, bias=False, output_drop_p=drop_p) if gated else {}
    actual = FeedForwardBlock(8, 4, drop_p, activation, **options)
    assert torch.equal(rng, torch.get_rng_state())
    assert list(reference.state_dict()) == list(actual.state_dict())
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(value, actual.state_dict()[key], rtol=0, atol=0)
    actual.load_state_dict(reference.state_dict(), strict=True)
    dtype = torch.float64 if precision == "float64" else torch.float32
    for module in (reference, actual):
        module.to(dtype).train(mode == "train")
        if mode == "mixed":
            (module.dropout1 if gated else module[2]).train()
    assert {n: m.training for n, m in reference.named_modules()} == {
        n: m.training for n, m in actual.named_modules()
    }
    x = torch.randn(2, 3, 8, dtype=dtype)
    results = []
    for module in (reference, actual):
        xx = x.clone().requires_grad_()
        torch.manual_seed(91)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "autocast"):
            if module is reference and gated:
                hidden = module.activation(module.fc_gate(xx)) * module.fc1(xx)
                y = module.dropout2(module.fc2(module.dropout1(hidden)))
            else:
                y = module(xx)
        y.square().sum().backward()
        results.append((y, xx.grad, [p.grad for p in module.parameters()], torch.get_rng_state()))
    for index in (0, 1, 3):
        torch.testing.assert_close(results[0][index], results[1][index], rtol=0, atol=0)
    for expected, observed in zip(results[0][2], results[1][2]):
        torch.testing.assert_close(expected, observed, rtol=0, atol=0)
    scripted = torch.jit.script(actual)
    torch.manual_seed(91)
    expected = actual(x)
    torch.manual_seed(91)
    torch.testing.assert_close(scripted(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("gated", [False, True])
def test_feed_forward_block_options(gated):
    """Explicit width, projection bias and output dropout work in both modes."""
    module = FeedForwardBlock(8, 4, 0.0, hidden_features=13, gated=gated, bias=False, output_drop_p=1.0)
    assert all("bias" not in name for name in module.state_dict())
    assert next(module.parameters()).shape == (13, 8)
    assert torch.count_nonzero(module(torch.randn(2, 3, 8))) == 0
    torch.jit.script(module)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float16])
def test_ema_codebook_large_half_batch_survives_reload(state_dtype):
    codebook = EMACodebook(1, 2, decay=0, threshold_ema_dead_code=0, kmeans_init=False)
    codebook.to(state_dtype)
    codebook.embed.copy_(torch.tensor([[0.0], [10.0]]))
    x = torch.ones(65_536, 1, dtype=torch.float16)
    embeddings, indices = codebook(x)
    assert embeddings.dtype == x.dtype
    assert torch.count_nonzero(embeddings) == torch.count_nonzero(indices) == 0
    torch.testing.assert_close(codebook.cluster_size.float(), torch.tensor([65_536.0, 0.0]))
    torch.testing.assert_close(codebook.embed.float(), torch.tensor([[1.0], [0.0]]))

    restored = EMACodebook(1, 2, decay=0, threshold_ema_dead_code=0, kmeans_init=False)
    restored.load_state_dict(codebook.state_dict(), strict=True)
    restored.half()
    torch.testing.assert_close(restored.cluster_size, codebook.cluster_size)
    embeddings, indices = restored(2 * x[:3])
    torch.testing.assert_close(embeddings, x[:3])
    assert torch.count_nonzero(indices) == 0
    torch.testing.assert_close(restored.cluster_size.float(), torch.tensor([3.0, 0.0]))
    torch.testing.assert_close(restored.embed.float(), torch.tensor([[2.0], [0.0]]))


def test_ema_codebook_kmeans_initializes_from_a_concentrated_half_batch():
    codebook = EMACodebook(1, 1, decay=0, kmeans_iters=1).half()
    x = torch.full((65_536, 1), 100.0, dtype=torch.float16)
    embeddings, indices = codebook(x)
    torch.testing.assert_close(embeddings, x)
    assert indices.count_nonzero() == 0
    assert codebook.embed.item() == 100
    assert codebook.cluster_size.item() == len(x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("n_rows", [0, 1, 64])
def test_ema_codebook_quantize_preserves_distances(dtype, n_rows):
    torch.manual_seed(42)
    codebook = EMACodebook(16, 32, kmeans_init=False).to(dtype)
    # Equal code vectors exercise argmin's first-index tie convention.
    codebook.embed[1].copy_(codebook.embed[0])
    x = torch.randn(n_rows, 32, dtype=dtype)[:, ::2]
    before = x.clone()
    embed_before = codebook.embed.clone()
    work = torch.promote_types(dtype, torch.float32)
    values, embed = x.to(work), codebook.embed.t().to(work)
    distances = (
        values.pow(2).sum(1, keepdim=True)
        - 2 * values @ embed
        + embed.pow(2).sum(0, keepdim=True)
    )
    assert torch.equal(codebook.quantize(x), distances.argmin(dim=-1))
    assert torch.equal(x, before)
    assert torch.equal(codebook.embed, embed_before)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_ema_codebook_quantize_preserves_autocast_distances(dtype):
    codebook = EMACodebook(1, 2, kmeans_init=False)
    codebook.embed.copy_(torch.tensor([[1.0001], [1.0]]))
    x = torch.zeros(1, 1)
    with torch.autocast("cpu", dtype=dtype):
        embed = codebook.embed.t()
        distances = (
            x.pow(2).sum(1, keepdim=True)
            - 2 * x @ embed
            + embed.pow(2).sum(0, keepdim=True)
        )
        expected = distances.argmin(dim=-1)
        assert expected.item() == 1
        assert torch.equal(codebook.quantize(x), expected)


def test_mlp_normalize():
    model = MLP(in_features=8, hidden_features=(16, 12), out_features=4, normalize=True)
    norms = [m for m in model if isinstance(m, nn.LayerNorm)]
    # one LayerNorm after each hidden layer, none after the output layer
    assert [n.normalized_shape for n in norms] == [(16,), (12,)]
    assert model(torch.randn(2, 5, 8)).shape == (2, 5, 4)


@pytest.mark.parametrize("batch_first", [False, True])
def test_crisscross_layer_keeps_samples_independent(batch_first):
    from braindecode.modules.attention import CrissCrossTransformerEncoderLayer

    torch.manual_seed(0)
    layer = CrissCrossTransformerEncoderLayer(
        d_model=8, nhead=4, dim_feedforward=16, batch_first=batch_first
    ).eval()
    x = torch.randn(3, 4, 5, 8)  # (batch, channels, n_patches, patch_size)
    x_perturbed = x.clone()
    x_perturbed[1] += torch.randn(4, 5, 8)
    out, out_perturbed = layer(x), layer(x_perturbed)
    torch.testing.assert_close(out[0], out_perturbed[0])
    torch.testing.assert_close(out[2], out_perturbed[2])


def test_crisscross_layer_norm_first():
    from braindecode.modules.attention import CrissCrossTransformerEncoderLayer

    torch.manual_seed(0)
    pre = CrissCrossTransformerEncoderLayer(8, 4, 16, norm_first=True).eval()
    post = CrissCrossTransformerEncoderLayer(8, 4, 16, norm_first=False).eval()
    post.load_state_dict(pre.state_dict())
    x = torch.randn(2, 4, 5, 8)
    assert not torch.allclose(pre(x), post(x))
    # post-norm: the output is the output of the last LayerNorm
    out = post(x)
    torch.testing.assert_close(
        out.mean(-1), torch.zeros(out.shape[:-1]), atol=1e-5, rtol=0
    )


def test_multihead_attention_boolean_mask_false_ignores_key():
    from braindecode.modules.attention import MultiHeadAttention

    torch.manual_seed(0)
    attention = MultiHeadAttention(8, 2, 0.0).eval()
    x = torch.randn(1, 4, 8)
    x_changed = x.clone()
    x_changed[0, 3] += torch.randn(8)
    mask = torch.ones(4, 4, dtype=torch.bool)
    mask[:3, 3] = False  # rows 0-2 ignore key 3, as documented
    torch.testing.assert_close(
        attention(x, mask)[0, :3], attention(x_changed, mask)[0, :3]
    )


def test_glorot_weight_zero_bias():
    from braindecode.functional import glorot_weight_zero_bias
    from braindecode.models import EEGNet

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(100, 100),
        nn.BatchNorm1d(100, affine=False),  # weight and bias are None
        nn.BatchNorm1d(100),
    )
    model[0].bias.data.fill_(1.0)
    model[2].weight.data.fill_(3.0)
    linear_before = model[0].weight.detach().clone()
    glorot_weight_zero_bias(model)
    # other weights keep their own initialization
    assert torch.equal(model[0].weight, linear_before)
    assert torch.all(model[2].weight == 1) and torch.all(model[2].bias == 0)
    assert torch.all(model[0].bias == 0)
    # EEGNet calls it in __init__, also without BatchNorm affine parameters
    EEGNet(n_chans=4, n_outputs=2, n_times=128, batch_norm_affine=False)



def test_init_weights_():
    from functools import partial

    from torch.nn.utils import parametrize

    from braindecode.functional import init_weights_

    def fresh():
        model = nn.Sequential(
            nn.Linear(50, 50),
            nn.Conv1d(3, 4, 3),
            nn.LayerNorm(50, elementwise_affine=False),  # no weight: skipped
            nn.BatchNorm1d(4),
            nn.Embedding(10, 50),
        )
        for p in model.parameters():
            nn.init.constant_(p, 5.0)
        return model

    torch.manual_seed(0)
    model = fresh()
    model.apply(init_weights_)  # timm default: Linear + LayerNorm only
    assert abs(float(model[0].weight.std()) - 0.02) < 0.002
    assert torch.all(model[0].bias == 0)
    assert torch.all(model[1].weight == 5.0) and torch.all(model[3].weight == 5.0)

    model = fresh()
    rules = {nn.Embedding: partial(nn.init.normal_, std=1.0), nn.Conv1d: nn.init.ones_}
    model.apply(partial(init_weights_, weights=rules, norms=(nn.BatchNorm1d,)))
    assert torch.all(model[0].weight == 5.0)  # Linear not in the rules
    assert torch.all(model[1].weight == 1) and torch.all(model[1].bias == 0)
    assert torch.all(model[3].weight == 1) and torch.all(model[3].bias == 0)
    assert abs(float(model[4].weight.std()) - 1.0) < 0.1

    class Double(nn.Module):  # computed weight = a new tensor, as max-norm
        def forward(self, w):
            return 2 * w

    # a parametrized weight: the computed tensor, or the stored original
    for original in (False, True):
        lin = nn.Linear(4, 4)
        parametrize.register_parametrization(lin, "weight", Double())
        nn.init.constant_(lin.parametrizations.weight.original, 5.0)
        init_weights_(
            lin,
            weights={nn.Linear: nn.init.zeros_},
            init_parametrized_original=original,
        )
        stored = lin.parametrizations.weight.original
        assert torch.all(stored == (0.0 if original else 5.0))


def test_init_weights_rule_pairs_and_lstm():
    from braindecode.functional import init_weights_

    lin, lstm = nn.Linear(4, 4), nn.LSTM(4, 3)
    for p in [*lin.parameters(), *lstm.parameters()]:
        nn.init.constant_(p, 5.0)
    rules = {nn.Linear: (None, nn.init.ones_), nn.LSTM: nn.init.zeros_}
    init_weights_(lin, weights=rules)
    assert torch.all(lin.weight == 5.0) and torch.all(lin.bias == 1.0)
    init_weights_(lstm, weights=rules)  # weight_* -> zeros_, bias_* -> zeros_
    assert all(torch.all(p == 0) for p in lstm.parameters())
    init_weights_(lin, weights={nn.Linear: (nn.init.zeros_, None)})
    assert torch.all(lin.weight == 0) and torch.all(lin.bias == 1.0)


def test_residual_blocks():
    from braindecode.modules import PostNormResidual, Residual

    torch.manual_seed(0)
    fn = nn.Linear(4, 4)
    x = torch.randn(2, 3, 4)
    torch.testing.assert_close(Residual(fn)(x), x + fn(x))
    assert list(Residual(fn).state_dict()) == ["fn.weight", "fn.bias"]
    post = PostNormResidual(fn, 4, 0.0).eval()
    torch.testing.assert_close(post(x), post.layernorm(fn(x) + x))
    dropped = Residual(fn, drop_path=1.0).train()
    torch.testing.assert_close(dropped(x), x)  # the whole branch is dropped


def test_timm_mlp_keys_and_forward():
    from braindecode.modules import TimmMlp

    torch.manual_seed(0)
    mlp = TimmMlp(4, hidden_features=8).eval()
    assert list(mlp.state_dict()) == ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
    x = torch.randn(2, 3, 4)
    torch.testing.assert_close(mlp(x), mlp.fc2(torch.nn.functional.gelu(mlp.fc1(x))))

    mlp_norm = TimmMlp(4, hidden_features=8, norm_layer=nn.LayerNorm).eval()
    assert list(mlp_norm.state_dict()) == [
        "fc1.weight",
        "fc1.bias",
        "norm.weight",
        "norm.bias",
        "fc2.weight",
        "fc2.bias",
    ]
    expected = mlp_norm.fc2(mlp_norm.norm(torch.nn.functional.gelu(mlp_norm.fc1(x))))
    torch.testing.assert_close(mlp_norm(x), expected)


def test_timm_attention_keys_and_weights():
    import math

    from braindecode.modules import TimmAttention

    torch.manual_seed(0)
    attn = TimmAttention(16, num_heads=4).eval()
    assert list(attn.state_dict()) == ["qkv.weight", "proj.weight", "proj.bias"]
    beit = TimmAttention(16, num_heads=4, qv_bias=True, exact=True).eval()
    assert list(beit.state_dict()) == [
        "q_bias",
        "v_bias",
        "qkv.weight",
        "proj.weight",
        "proj.bias",
    ]
    x = torch.randn(2, 5, 16)
    assert attn(x).shape == (2, 5, 16)
    weights = attn(x, need_weights=True)
    assert weights.shape == (2, 4, 5, 5)
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 4, 5))
    # exact: timm's op order, softmax((q * scale) @ k^T) @ v, bit for bit
    q, k, v = beit._heads(x)
    ref = ((q * 0.5) @ k.transpose(-2, -1)).softmax(-1) @ v
    ref = beit.proj(ref.transpose(1, 2).flatten(2))
    assert torch.equal(beit(x), ref)
    assert math.isclose(beit.scale, 0.5)
    with pytest.raises(ValueError, match="num_heads"):
        TimmAttention(16, num_heads=32)


def test_timm_attention_rotary_positions_restart_in_each_run():
    from braindecode.modules import TimmAttention

    torch.manual_seed(0)
    attn = TimmAttention(16, num_heads=2, rotary_runs=2).eval()
    x = torch.randn(2, 6, 16)
    # Two runs of three tokens: swapping the runs keeps every token's position,
    # so the outputs swap with them
    swap_runs = [3, 4, 5, 0, 1, 2]
    torch.testing.assert_close(attn(x[:, swap_runs]), attn(x)[:, swap_runs])
    # Reversing each run moves its tokens to other positions
    reverse_runs = [2, 1, 0, 5, 4, 3]
    assert not torch.allclose(attn(x[:, reverse_runs]), attn(x)[:, reverse_runs])
    with pytest.raises(ValueError, match="divisible by rotary_runs"):
        attn(x[:, :5])
    with pytest.raises(ValueError, match="even"):
        TimmAttention(12, num_heads=4, rotary_runs=1)
    with pytest.raises(ValueError, match="rotary_runs must be positive"):
        TimmAttention(16, rotary_runs=0)
    # A v2.0.0 full-module pickle has no rotary_runs attribute
    plain = TimmAttention(16, num_heads=2).eval()
    expected = plain(x)
    del plain.rotary_runs
    torch.testing.assert_close(plain(x), expected, rtol=0, atol=0)


def test_pre_norm_block_keys_and_forward():
    from braindecode.modules import PreNormBlock, TimmAttention, TimmMlp

    torch.manual_seed(0)
    block = PreNormBlock(16, TimmAttention(16, 4), TimmMlp(16, 32)).eval()
    assert list(block.state_dict())[:3] == [
        "norm1.weight",
        "norm1.bias",
        "attn.qkv.weight",
    ]
    x = torch.randn(2, 5, 16)
    expected = x + block.attn(block.norm1(x))
    expected = expected + block.mlp(block.norm2(expected))
    assert torch.equal(block(x), expected)

    scaled = PreNormBlock(
        16, TimmAttention(16, 4), TimmMlp(16, 32), drop_path=0.1, layer_scale=1e-5
    ).eval()
    assert list(scaled.state_dict())[:2] == ["gamma_1", "gamma_2"]
    assert torch.equal(scaled.gamma_1, torch.full((16,), 1e-5))
    expected = x + scaled.gamma_1 * scaled.attn(scaled.norm1(x))
    expected = expected + scaled.gamma_2 * scaled.mlp(scaled.norm2(expected))
    assert torch.equal(scaled(x), expected)
    assert torch.jit.script(scaled)(x).shape == x.shape


def test_positional_encoding_modules():
    from braindecode.functional import sinusoidal_positional_encoding
    from braindecode.modules import (
        LearnedPositionalEncoding,
        SinusoidalPositionalEncoding,
    )

    torch.manual_seed(0)
    learned = LearnedPositionalEncoding(10, 8, drop_prob=0.5).eval()
    assert list(learned.state_dict()) == ["encoding"]
    assert learned.encoding.shape == (1, 10, 8)
    x = torch.randn(2, 6, 8)
    assert torch.equal(learned(x), x + learned.encoding[:, :6])

    fixed = SinusoidalPositionalEncoding(10, 8).eval()
    assert list(fixed.state_dict()) == []
    assert torch.equal(fixed(x), x + sinusoidal_positional_encoding(10, 8)[None, :6])
    stored = SinusoidalPositionalEncoding(10, 8, persistent=True)
    assert list(stored.state_dict()) == ["pe"]
    assert torch.jit.script(stored)(x).shape == x.shape


def test_transformer_block_modules_match_their_layouts():
    from braindecode.modules import (
        FeedForwardBlock,
        MultiHeadAttention,
        PostNormTransformerBlock,
        PreNormTransformerBlock,
    )

    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)
    pre = PreNormTransformerBlock(
        16, MultiHeadAttention(16, 4, 0.0), FeedForwardBlock(16, 2, 0.0), 0.0
    ).eval()
    assert list(pre.state_dict())[:3] == ["0.fn.0.weight", "0.fn.0.bias", "0.fn.1.keys.weight"]
    h = x + pre[0].fn(x)
    assert torch.equal(pre(x), h + pre[1].fn(h))

    post = PostNormTransformerBlock(
        16, MultiHeadAttention(16, 4, 0.0), FeedForwardBlock(16, 2, 0.0), 0.0
    ).eval()
    assert list(post.state_dict())[0] == "attention.module.keys.weight"
    assert torch.equal(post(x), post.feed_forward(post.attention(x)))
    assert torch.jit.script(post)(x).shape == x.shape


def test_prenorm_transformer_block_takes_eps_drop_path_and_an_attention_mask():
    from braindecode.modules import (
        FeedForwardBlock,
        MultiHeadAttention,
        PreNormTransformerBlock,
    )

    def block(**kwargs):
        attn, ffn = MultiHeadAttention(16, 4, 0.0), FeedForwardBlock(16, 2, 0.0)
        return PreNormTransformerBlock(16, attn, ffn, 0.0, **kwargs)

    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)
    full = block(eps=1e-6, drop_path=0.5).eval()
    assert list(full.state_dict()) == list(block().state_dict())  # same layout
    assert full[0].fn[0].eps == full[1].fn[0].eps == 1e-6
    rms = block(eps=1e-6, norm_layer=nn.RMSNorm)  # both norms, with the same eps
    assert [type(rms[i].fn[0]) for i in (0, 1)] == [nn.RMSNorm, nn.RMSNorm]
    assert rms[0].fn[0].eps == rms[1].fn[0].eps == 1e-6
    # A key hidden by the mask is a key dropped: the other tokens do not see it.
    mask = torch.ones(2, 1, 1, 5, dtype=torch.bool)
    mask[..., -1] = False
    torch.testing.assert_close(full.forward_masked(x, mask)[:, :4], full(x[:, :4]))
    # forward stays the sequential call: a one-argument token mixer still scripts.
    plain = PreNormTransformerBlock(16, nn.Identity(), FeedForwardBlock(16, 2, 0.0), 0.0)
    torch.testing.assert_close(torch.jit.script(plain)(x), plain(x))
    # Stochastic depth drops whole residual branches: with drop_path=1, x is left.
    dropped = block(drop_path=1.0).train()
    assert torch.equal(dropped(x), x) and torch.equal(dropped.forward_masked(x, mask), x)


def test_squeeze_and_excitation_forward():
    module = SqueezeAndExcitation(in_channels=32, reduction_rate=4)
    inputs = torch.rand(2, 32, 1, 64)

    outputs = module(inputs)

    assert module.fc1.out_channels == module.fc2.in_channels
    assert outputs.shape == inputs.shape


@pytest.mark.parametrize("causal", [False, True])
def test_seanet_resblock_matches_encodec_padding(causal):
    """Dilated block with identity skip and no compression, padded as EnCodec's
    pad1d: split around the signal, or all on the left when causal."""
    torch.manual_seed(0)
    block = SEANetResBlock(4, dilation=2, compress=1, true_skip=True, causal=causal)
    conv3, conv1 = block.block[1].conv, block.block[3].conv
    x = torch.randn(2, 4, 9)
    total = 4  # effective kernel (3 - 1) * 2 + 1 = 5, stride 1
    left = total if causal else total - total // 2
    hidden = torch.nn.functional.pad(
        torch.nn.functional.elu(x), (left, total - left), mode="reflect"
    )
    expected = x + conv1(torch.nn.functional.elu(conv3(hidden)))
    assert isinstance(block.shortcut, nn.Identity) and conv3.out_channels == 4
    assert torch.equal(block(x), expected)
    # Strided causal conv: padding_total 2 on the left, the extra 1 on the right.
    conv = SEANetConv1d(4, 3, 4, 2, causal=True)
    expected = conv.conv(torch.nn.functional.pad(x, (2, 1), mode="reflect"))
    assert torch.equal(conv(x), expected)


@pytest.mark.parametrize("cat", [CAT(8, 2, 3), CATLite(8, 2)], ids=["CAT", "CATLite"])
@pytest.mark.parametrize("peak, n_times", [(1000, 32), (100, 32), (0, 1)])
def test_cat_entropy_is_finite_without_spread(cat, peak, n_times):
    """A one-sample artifact or a single time step leaves (almost) no entropy."""
    with torch.no_grad():
        for weight in (p for p in cat.parameters() if p.shape == (1,)):
            weight.fill_(0.5)  # they start at 0, which ignores the entropy
    x = torch.zeros(2, 8, 1, n_times)
    x[..., 0] = peak * (1 + torch.arange(8)[:, None] / 8)
    x.requires_grad_()
    out = cat(x)
    out.sum().backward()
    assert out.isfinite().all() and x.grad.isfinite().all()


def test_cat_spatial_max_is_a_map_over_positions():
    """The spatial max is taken over the channels, so it can weight the time steps."""
    cat = CAT(8, 2, 3)
    with torch.no_grad():
        cat.s_beta.fill_(1.0)  # only the spatial max contributes to the scores
        cat.conv.weight.fill_(1.0)
    x = torch.rand(2, 8, 1, 32)
    peaks = cat.gauss_filter(x.transpose(1, 2)).transpose(1, 2).amax(dim=1)
    # a kernel of ones sums over the 8 equal channels and 3 neighboring time steps
    score = 8 * 3 * torch.nn.functional.avg_pool1d(peaks, 3, stride=1, padding=1)
    scale = 0.5 * 0.5 + 0.5 * torch.sigmoid(score)[:, None]
    torch.testing.assert_close(cat(x), scale * x)


def test_iir_filter_bank_built_on_meta_device_runs_after_to_empty():
    """A meta-device build (then ``to_empty``) keeps the IIR design: it is not a meta tensor."""
    kwargs = dict(
        n_chans=2, sfreq=128, band_filters=[(4, 8)], method="iir", verbose=False
    )
    x = torch.randn(1, 2, 256)
    with torch.device("meta"):
        layer = FilterBankLayer(**kwargs)
    layer.to_empty(device="cpu")
    torch.testing.assert_close(layer(x), FilterBankLayer(**kwargs)(x))
