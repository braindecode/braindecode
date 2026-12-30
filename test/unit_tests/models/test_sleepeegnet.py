# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Unit and float64 equation-parity tests for SleepEEGNet."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from braindecode.models import SleepEEGNet


def _small_sleepeegnet(**kwargs) -> SleepEEGNet:
    """Compact SleepEEGNet configuration exercising asymmetric TF 'same' padding."""
    params = dict(
        n_chans=2,
        n_outputs=5,
        n_times=35,
        sfreq=100.0,
        small_filters=(4, 6, 6),
        small_first_kernel_size=6,
        small_first_stride=3,
        small_deep_kernel_size=4,
        small_pool_sizes=(4, 2),
        small_pool_strides=(3, 2),
        large_filters=(5, 6),
        large_first_kernel_size=10,
        large_first_stride=4,
        large_deep_kernel_size=3,
        large_pool_sizes=(3, 2),
        large_pool_strides=(2, 2),
        bilstm_hidden_size=5,
        n_layers=2,
        attention_dim=7,
        embed_dim=4,
        drop_prob=0.25,
    )
    return SleepEEGNet(**(params | kwargs))


def _tf_same_pad_1d(x: Tensor, kernel_size: int, stride: int, value: float) -> Tensor:
    """Reference TensorFlow 1-D ``padding='SAME'`` (extra odd sample on the right)."""
    length = x.shape[-1]
    out_len = (length + stride - 1) // stride
    pad_total = max((out_len - 1) * stride + kernel_size - length, 0)
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return F.pad(x, (pad_left, pad_right), value=value)


def _ref_tf_conv1d(x: Tensor, weight: Tensor, bias: Tensor, stride: int) -> Tensor:
    x_pad = _tf_same_pad_1d(x, weight.shape[-1], stride, 0.0)
    return F.conv1d(x_pad, weight, bias, stride=stride)


def _ref_tf_maxpool1d(x: Tensor, kernel_size: int, stride: int) -> Tensor:
    x_pad = _tf_same_pad_1d(x, kernel_size, stride, float("-inf"))
    return F.max_pool1d(x_pad, kernel_size=kernel_size, stride=stride)


def _ref_lstm_step(
    x_t: Tensor,
    h_prev: Tensor,
    c_prev: Tensor,
    w_ih: Tensor,
    w_hh: Tensor,
    b_ih: Tensor,
    b_hh: Tensor,
) -> tuple[Tensor, Tensor]:
    """Explicit textbook LSTM gate equations for one step."""
    gates = x_t @ w_ih.t() + b_ih + h_prev @ w_hh.t() + b_hh
    i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=-1)
    i_t = torch.sigmoid(i_gate)
    f_t = torch.sigmoid(f_gate)
    g_t = torch.tanh(g_gate)
    o_t = torch.sigmoid(o_gate)
    c_t = f_t * c_prev + i_t * g_t
    h_t = o_t * torch.tanh(c_t)
    return h_t, c_t


def _ref_sleepeegnet_forward(model: SleepEEGNet, x: Tensor, act_fn) -> Tensor:
    """Independent float64 equation evaluation of Mousavi et al. (PLOS ONE 2019)."""
    # 1. Small-filter CNN branch
    xs = act_fn(
        _ref_tf_conv1d(
            x,
            model.small_branch.conv1[0].conv.weight,
            model.small_branch.conv1[0].conv.bias,
            model.small_first_stride,
        )
    )
    xs = _ref_tf_maxpool1d(xs, model.small_pool_sizes[0], model.small_pool_strides[0])
    for idx in range(0, len(model.small_branch.deep_convs), 2):
        conv_mod = model.small_branch.deep_convs[idx].conv
        xs = act_fn(_ref_tf_conv1d(xs, conv_mod.weight, conv_mod.bias, 1))
    xs = _ref_tf_maxpool1d(xs, model.small_pool_sizes[1], model.small_pool_strides[1])

    # 2. Large-filter CNN branch
    xl = act_fn(
        _ref_tf_conv1d(
            x,
            model.large_branch.conv1[0].conv.weight,
            model.large_branch.conv1[0].conv.bias,
            model.large_first_stride,
        )
    )
    xl = _ref_tf_maxpool1d(xl, model.large_pool_sizes[0], model.large_pool_strides[0])
    for idx in range(0, len(model.large_branch.deep_convs), 2):
        conv_mod = model.large_branch.deep_convs[idx].conv
        xl = act_fn(_ref_tf_conv1d(xl, conv_mod.weight, conv_mod.bias, 1))
    xl = _ref_tf_maxpool1d(xl, model.large_pool_sizes[1], model.large_pool_strides[1])

    # Concatenate fine + coarse tokens: (batch, S, F)
    seq = torch.cat((xs, xl), dim=-1).transpose(1, 2)
    batch_size, seq_len, _ = seq.shape
    hidden = model.bilstm_hidden_size

    # 3. Stacked Bidirectional LSTM encoder (Eqs. 1-3)
    layer_in = seq
    enc_final_h: list[Tensor] = []
    enc_final_c: list[Tensor] = []
    for layer_idx in range(model.n_layers):
        w_ih_f = getattr(model.encoder, f"weight_ih_l{layer_idx}")
        w_hh_f = getattr(model.encoder, f"weight_hh_l{layer_idx}")
        b_ih_f = getattr(model.encoder, f"bias_ih_l{layer_idx}")
        b_hh_f = getattr(model.encoder, f"bias_hh_l{layer_idx}")

        w_ih_b = getattr(model.encoder, f"weight_ih_l{layer_idx}_reverse")
        w_hh_b = getattr(model.encoder, f"weight_hh_l{layer_idx}_reverse")
        b_ih_b = getattr(model.encoder, f"bias_ih_l{layer_idx}_reverse")
        b_hh_b = getattr(model.encoder, f"bias_hh_l{layer_idx}_reverse")

        h_f = seq.new_zeros(batch_size, hidden)
        c_f = seq.new_zeros(batch_size, hidden)
        fw_steps: list[Tensor] = []
        for t_idx in range(seq_len):
            h_f, c_f = _ref_lstm_step(
                layer_in[:, t_idx], h_f, c_f, w_ih_f, w_hh_f, b_ih_f, b_hh_f
            )
            fw_steps.append(h_f)

        h_b = seq.new_zeros(batch_size, hidden)
        c_b = seq.new_zeros(batch_size, hidden)
        bw_steps: list[Tensor] = []
        for t_idx in range(seq_len - 1, -1, -1):
            h_b, c_b = _ref_lstm_step(
                layer_in[:, t_idx], h_b, c_b, w_ih_b, w_hh_b, b_ih_b, b_hh_b
            )
            bw_steps.append(h_b)
        bw_steps.reverse()

        fw_out = torch.stack(fw_steps, dim=1)
        bw_out = torch.stack(bw_steps, dim=1)
        layer_in = torch.cat((fw_out, bw_out), dim=-1)
        enc_final_h.append(torch.cat((h_f, h_b), dim=-1))
        enc_final_c.append(torch.cat((c_f, c_b), dim=-1))

    encoder_outputs = layer_in

    # 4. <SOD>-seeded stacked LSTMCell decoder
    dec_in = model.decoder.sod_embedding.unsqueeze(0).expand(batch_size, -1)
    dec_h = enc_final_h[0]
    for layer_idx, cell in enumerate(model.decoder.cells):
        dec_h, _ = _ref_lstm_step(
            dec_in,
            enc_final_h[layer_idx],
            enc_final_c[layer_idx],
            cell.weight_ih,
            cell.weight_hh,
            cell.bias_ih,
            cell.bias_hh,
        )
        dec_in = dec_h

    # 5. Bahdanau additive attention (Eqs. 4-6) & context fusion
    w_d = model.decoder.query_proj.weight
    w_e = model.decoder.memory_proj.weight
    v_w = model.decoder.score_proj.weight
    w_c = model.decoder.context_proj.weight

    energy = torch.tanh(
        (dec_h @ w_d.t()).unsqueeze(1) + torch.matmul(encoder_outputs, w_e.t())
    )
    scores = torch.matmul(energy, v_w.t()).squeeze(-1)
    alpha = torch.softmax(scores, dim=-1)
    context = torch.sum(alpha.unsqueeze(-1) * encoder_outputs, dim=1)
    h_tilde = torch.tanh(torch.cat((dec_h, context), dim=-1) @ w_c.t())

    # 6. Final linear classifier
    return h_tilde @ model.final_layer.weight.t() + model.final_layer.bias


def test_sleepeegnet_published_configuration_and_closed_form_tokens():
    """Default 30-s @ 100 Hz Sleep-EDF geometry matches Mousavi et al. (2019)."""
    model = SleepEEGNet(n_chans=1, n_outputs=5, n_times=3000, sfreq=100.0).eval()
    # Small branch: ceil(3000/6)=500 -> ceil(500/8)=63 -> ceil(63/4)=16 tokens
    # Large branch: ceil(3000/50)=60 -> ceil(60/4)=15 -> ceil(15/2)=8 tokens
    # Concatenated: 16 + 8 = 24 tokens x 128 filters = 3072 representation features
    assert model._cnn_sequence_length(3000) == 24
    expected_params = (
        331_328  # small CNN: (1*64*50+64) + (64*128*8+128) + 2*(128*128*8+128)
        + 271_808  # large CNN: (1*64*400+64) + (64*128*6+128) + 2*(128*128*6+128)
        + 659_456  # 2-layer BiLSTM (128 -> 2x128): 264,192 + 395,264
        + 866_378  # <SOD>(10) + LSTMCells(274,432 + 526,336) + Bahdanau(65,600)
        + 325  # final_layer Linear(64 -> 5)
    )
    assert sum(p.numel() for p in model.parameters()) == expected_params == 2_129_295

    with torch.no_grad():
        for length in (400, 401, 777, 3000, 3001):
            x = torch.randn(2, 1, length)
            s_out = model.small_branch(x)
            l_out = model.large_branch(x)
            assert s_out.shape[-1] + l_out.shape[-1] == model._cnn_sequence_length(
                length
            )
            out = model(x)
            assert out.shape == (2, 5)
            assert torch.isfinite(out).all()


def test_sleepeegnet_float64_equation_and_gradient_parity():
    """Outputs, input gradient, and every parameter gradient match Eqs. 1-6 in float64.

    Uses ``nn.ELU`` (which produces negative pre-pooling values) and an odd
    input length ``n_times=35`` so both asymmetric right-biased TF ``'same'``
    padding and ``-inf`` max-pool boundary exclusion are exercised directly.
    """
    torch.manual_seed(19)
    model = _small_sleepeegnet(activation=nn.ELU).double().eval()
    # Negative bias shift ensures negative boundary values reach max-pooling.
    with torch.no_grad():
        model.small_branch.conv1[0].conv.bias.fill_(-1.5)
        model.large_branch.conv1[0].conv.bias.fill_(-1.5)

    x_model = torch.randn(3, 2, 35, dtype=torch.float64, requires_grad=True)
    x_ref = x_model.detach().clone().requires_grad_(True)
    upstream = torch.randn(3, 5, dtype=torch.float64)

    out_model = model(x_model)
    (out_model * upstream).sum().backward()
    model_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    x_model_grad = x_model.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    out_ref = _ref_sleepeegnet_forward(model, x_ref, F.elu)
    (out_ref * upstream).sum().backward()

    torch.testing.assert_close(out_model, out_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(x_model_grad, x_ref.grad, rtol=1e-12, atol=1e-12)
    assert set(model_grads) == {name for name, _ in model.named_parameters()}
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing reference gradient for {name}"
        torch.testing.assert_close(
            model_grads[name], param.grad, rtol=1e-11, atol=1e-11
        )
        assert model_grads[name].abs().max() > 0, f"Zero gradient on {name}"


def test_sleepeegnet_dropouts_and_reset_parameters():
    """All three CNN dropout stages, RNN inter-layer dropout, and <SOD> init bounds work."""
    torch.manual_seed(7)
    model = _small_sleepeegnet(drop_prob=0.5, rnn_drop_prob=0.3, sod_init_bound=0.25)
    assert model.encoder.dropout == pytest.approx(0.3)
    assert model.decoder.sod_embedding.abs().max() <= 0.25

    single_layer = _small_sleepeegnet(n_layers=1, rnn_drop_prob=0.4)
    assert single_layer.encoder.dropout == 0.0

    x = torch.randn(4, 2, 35)
    model.train()
    out_a = model(x)
    out_b = model(x)
    assert not torch.allclose(out_a, out_b)

    # Verify each individual dropout stage is active in train mode.
    for attr_owner, attr_name in (
        (model.small_branch, "dropout"),
        (model.large_branch, "dropout"),
        (model, "feature_dropout"),
    ):
        probe = _small_sleepeegnet(drop_prob=0.0, rnn_drop_prob=0.0).train()
        probe.load_state_dict(model.state_dict())
        setattr(
            probe
            if attr_owner is model
            else getattr(
                probe,
                "small_branch" if attr_owner is model.small_branch else "large_branch",
            ),
            attr_name,
            nn.Dropout(0.75),
        )
        torch.manual_seed(11)
        y1 = probe(x)
        y2 = probe(x)
        assert not torch.allclose(y1, y2), f"Dropout {attr_name} had no effect"

    with torch.no_grad():
        model.decoder.sod_embedding.fill_(9.0)
    model.reset_parameters()
    assert model.decoder.sod_embedding.abs().max() <= 0.25

    zero_sod = _small_sleepeegnet(sod_init_bound=0.0)
    assert torch.count_nonzero(zero_sod.decoder.sod_embedding) == 0


def test_sleepeegnet_features_reset_head_and_config_roundtrip():
    """``return_features``, ``reset_head``, and ``from_config`` preserve behavior."""
    model = _small_sleepeegnet().eval()
    x = torch.randn(3, 2, 35)
    with torch.no_grad():
        logits = model(x)
        feats = model(x, return_features=True)
        assert feats["features"].shape == (3, 7)
        assert feats["embedding"].shape == (3, 7)
        assert feats["cls_token"] is None
        torch.testing.assert_close(model.final_layer(feats["features"]), logits)

    rebuilt = SleepEEGNet.from_config(model.get_config()).eval()
    rebuilt.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(x), logits)

    model.reset_head(3)
    with torch.no_grad():
        assert model(x).shape == (3, 3)
        assert model(torch.randn(3, 2, 61)).shape == (3, 3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"small_pool_sizes": (8, 4), "small_pool_strides": (8,)}, "same length"),
        ({"large_pool_sizes": (4, 2), "large_pool_strides": (4,)}, "same length"),
        (
            {"small_pool_sizes": (8, 4, 2), "small_pool_strides": (8, 4, 2)},
            "small_pool_sizes must contain 2",
        ),
        (
            {"large_pool_sizes": (4,), "large_pool_strides": (4,)},
            "large_pool_sizes must contain 2",
        ),
        (
            {"small_filters": (4, 8), "large_filters": (5, 6)},
            "small_filters\\[-1\\].*large_filters\\[-1\\]",
        ),
        (
            {"small_first_kernel_size": 6, "large_first_kernel_size": 10, "n_times": 9},
            "needs at least 10 time samples",
        ),
        (
            {
                "small_first_kernel_size": 12,
                "large_first_kernel_size": 8,
                "n_times": 11,
            },
            "needs at least 12 time samples",
        ),
    ],
)
def test_sleepeegnet_rejects_invalid_configurations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _small_sleepeegnet(**kwargs)
