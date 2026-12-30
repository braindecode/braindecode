# License: BSD (3-clause)
import copy

import pytest
import torch
from einops import rearrange
from torch import nn

from braindecode.modules import CombinedConv


@pytest.mark.parametrize(
    "in_chans,stride,dilation,non_contiguous",
    [
        (128, 1, (1, 1), True),
        (16, 3, (1, 1), False),
        (16, (2, 1), (2, 1), True),
        (1, 1, (1, 1), False),
    ],
    ids=["large_chans_view", "int_stride", "temporal_dilation", "single_chan"],
)
def test_combined_conv_float64_gradients_and_dilation(
    in_chans, stride, dilation, non_contiguous
):
    """Check float64 forward and gradient parity on the 1D fast path."""
    torch.manual_seed(0)
    conv = CombinedConv(
        in_chans=in_chans,
        n_filters_time=6,
        n_filters_spat=5,
        filter_time_length=5,
        bias_time=True,
        bias_spat=True,
        stride=stride,
    ).double()
    conv.conv_time.dilation = dilation
    ref = copy.deepcopy(conv)

    if non_contiguous:
        raw_fast = torch.randn(
            2, in_chans, 30, 1, dtype=torch.float64, requires_grad=True
        )
        raw_ref = raw_fast.detach().clone().requires_grad_(True)
        x_fast = rearrange(raw_fast, "b c t 1 -> b 1 t c")
        x_ref = rearrange(raw_ref, "b c t 1 -> b 1 t c")
        assert not x_fast.is_contiguous()
    else:
        raw_fast = torch.randn(
            2, 1, 30, in_chans, dtype=torch.float64, requires_grad=True
        )
        raw_ref = raw_fast.detach().clone().requires_grad_(True)
        x_fast = raw_fast
        x_ref = raw_ref

    y_fast = conv(x_fast)
    y_ref = ref.conv_spat(ref.conv_time(x_ref))
    assert y_fast.shape == y_ref.shape
    torch.testing.assert_close(y_fast, y_ref, rtol=1e-12, atol=1e-12)

    grad_out = torch.randn_like(y_fast)
    y_fast.backward(grad_out)
    y_ref.backward(grad_out)

    torch.testing.assert_close(raw_fast.grad, raw_ref.grad, rtol=1e-11, atol=1e-11)
    for (_, p_fast), (_, p_ref) in zip(conv.named_parameters(), ref.named_parameters()):
        torch.testing.assert_close(p_fast.grad, p_ref.grad, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize(
    "x_shape,stride,dilation",
    [
        ((2, 1, 20, 10), (2, 3), (1, 1)),
        ((2, 1, 20, 9), (1, 1), (2, 2)),
        ((1, 20, 4), (1, 1), (1, 1)),
    ],
    ids=["wider_spatial", "spatial_dilation", "unbatched_3d"],
)
def test_combined_conv_2d_fallback_paths(x_shape, stride, dilation):
    """Ensure wider spatial inputs, spatial dilation, and 3D inputs match 2D conv."""
    torch.manual_seed(0)
    conv = CombinedConv(
        in_chans=4,
        n_filters_time=3,
        n_filters_spat=5,
        filter_time_length=5,
        bias_time=True,
        bias_spat=True,
        stride=stride,
    ).double()
    conv.conv_time.dilation = dilation
    ref = copy.deepcopy(conv)

    x_new = torch.randn(*x_shape, dtype=torch.float64, requires_grad=True)
    x_ref = x_new.detach().clone().requires_grad_(True)

    y_new = conv(x_new)
    w_ref = (
        (ref.conv_time.weight * ref.conv_spat.weight.permute(1, 0, 2, 3))
        .sum(0)
        .unsqueeze(1)
    )
    b_ref = (
        ref.conv_spat.weight.squeeze(2)
        .sum(-1)
        .mm(ref.conv_time.bias.unsqueeze(-1))
        .squeeze(-1)
        + ref.conv_spat.bias
    )
    y_ref = nn.functional.conv2d(
        x_ref,
        weight=w_ref,
        bias=b_ref,
        stride=ref.conv_spat.stride,
        dilation=ref.conv_time.dilation,
    )

    assert y_new.shape == y_ref.shape
    torch.testing.assert_close(y_new, y_ref, rtol=1e-12, atol=1e-12)

    grad_out = torch.randn_like(y_new)
    y_new.backward(grad_out)
    y_ref.backward(grad_out)
    torch.testing.assert_close(x_new.grad, x_ref.grad, rtol=1e-11, atol=1e-11)
    for (_, p_new), (_, p_ref) in zip(conv.named_parameters(), ref.named_parameters()):
        torch.testing.assert_close(p_new.grad, p_ref.grad, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize(
    "bad_shape,dilation,match",
    [
        ((2, 3, 20, 4), (1, 1), "to have 1 channels"),
        ((2, 1, 20, 2), (1, 1), None),
        ((2, 1, 20, 4), (1, 2), None),
        ((1, 1, 4), (1, 1), None),
    ],
    ids=[
        "wrong_in_channels",
        "too_few_eeg_channels",
        "spatial_dilation_overflow",
        "unbatched_3d_short_time",
    ],
)
def test_combined_conv_invalid_shapes_raise_runtime_error(bad_shape, dilation, match):
    conv = CombinedConv(
        in_chans=4, n_filters_time=3, n_filters_spat=5, filter_time_length=5
    )
    conv.conv_time.dilation = dilation
    with pytest.raises(RuntimeError, match=match):
        conv(torch.randn(*bad_shape))
