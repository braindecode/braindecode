# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for Neuro2Semantic."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from braindecode.models import Neuro2Semantic


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=6,
        n_outputs=5,
        embed_dim=16,
        hidden_dim=12,
        n_layers=2,
        drop_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            vals = 0.13 * torch.sin(flat * 0.31 + (idx + 1) * 0.47)
            if param.ndim >= 2:
                vals = vals + 0.05 * torch.cos(flat * 0.19 - idx * 0.23)
            param.copy_(vals.reshape_as(param))
        for m in module.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.weight.copy_(
                    1.0
                    + 0.1
                    * torch.sin(torch.arange(m.num_features, dtype=m.weight.dtype))
                )
                m.bias.copy_(
                    0.05 * torch.cos(torch.arange(m.num_features, dtype=m.bias.dtype))
                )
                m.running_mean.copy_(
                    0.08 * torch.sin(torch.arange(m.num_features, dtype=m.weight.dtype))
                )
                m.running_var.copy_(
                    0.7
                    + 0.2
                    * torch.cos(torch.arange(m.num_features, dtype=m.weight.dtype))
                )


def test_neuro2semantic_paper_defaults_and_exact_forward():
    with torch.device("meta"):
        paper_model = Neuro2Semantic(n_chans=64, n_outputs=1536)
    assert sum(p.numel() for p in paper_model.parameters()) == 39_622_656
    assert paper_model.rnn.bidirectional is True
    assert paper_model.rnn.num_layers == 2
    assert paper_model.rnn.hidden_size == 1024
    assert paper_model.embed_dim == 1536

    with torch.device("meta"):
        gtr_model = Neuro2Semantic(n_chans=64, n_outputs=768, embed_dim=768)
    assert gtr_model.fc.out_features == 768
    assert gtr_model.final_layer.in_features == 768

    model = Neuro2Semantic(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(3 * 6 * 19, dtype=torch.float64) * 0.21).reshape(
        3, 6, 19
    )

    with torch.no_grad():
        out = model(x)
        feats = model(x, return_features=True)
        rnn_out, _ = model.rnn(x.transpose(1, 2))
        expected_emb = F.normalize(
            model.bn(model.fc(rnn_out.mean(dim=1))),
            p=2.0,
            dim=-1,
            eps=model.norm_eps,
        )
        expected_out = model.final_layer(expected_emb)

    assert out.shape == (3, 5)
    assert feats["features"].shape == (3, 16)
    assert feats["cls_token"] is None
    assert torch.allclose(
        feats["features"].norm(p=2.0, dim=-1),
        torch.ones(3, dtype=torch.float64),
        atol=1e-13,
        rtol=0.0,
    )
    assert torch.allclose(feats["features"], expected_emb, atol=1e-14, rtol=0.0)
    assert torch.equal(out, model.final_layer(feats["features"]))
    assert torch.allclose(out, expected_out, atol=1e-14, rtol=0.0)

    # Free time axis: works on T=1 and arbitrary lengths
    with torch.no_grad():
        assert model(x[:, :, :1]).shape == (3, 5)
        assert model(x[:, :, :11]).shape == (3, 5)


def test_neuro2semantic_masked_mean_pooling_and_zero_mask_safety():
    model = Neuro2Semantic(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(3 * 6 * 14, dtype=torch.float64) * 0.17).reshape(
        3, 6, 14
    )
    mask = torch.zeros(3, 14, dtype=torch.bool)
    mask[0, :4] = True
    mask[1, :9] = True
    mask[2, :14] = True

    with torch.no_grad():
        unmasked = model(x, return_features=True)["features"]
        masked = model(x, return_features=True, mask=mask)["features"]
        masked_float = model(x, return_features=True, mask=mask.double())["features"]

        rnn_out, _ = model.rnn(x.transpose(1, 2))
        mw = mask.double()
        pooled = (rnn_out * mw.unsqueeze(-1)).sum(dim=1) / mw.sum(dim=1, keepdim=True)
        expected = F.normalize(
            model.bn(model.fc(pooled)), p=2.0, dim=-1, eps=model.norm_eps
        )

    assert torch.allclose(masked, expected, atol=1e-14, rtol=0.0)
    assert torch.equal(masked, masked_float)
    # Row 0 and row 1 are truncated by mask, so they must differ from unmasked
    assert not torch.allclose(masked[0], unmasked[0], atol=1e-5)
    assert not torch.allclose(masked[1], unmasked[1], atol=1e-5)
    # Row 2 has all steps valid, so it must match unmasked
    assert torch.allclose(masked[2], unmasked[2], atol=1e-14, rtol=0.0)

    # All-zero mask row must remain finite (clamped denominator)
    zero_mask = mask.clone()
    zero_mask[0].zero_()
    with torch.no_grad():
        out_zero = model(x, return_features=True, mask=zero_mask)["features"]
    assert torch.isfinite(out_zero).all()


def test_neuro2semantic_activation_dropout_bn_and_norm_eps():
    x = torch.sin(torch.arange(4 * 6 * 12, dtype=torch.float64) * 0.27).reshape(
        4, 6, 12
    )

    m_id = Neuro2Semantic(**_small_kwargs(activation=nn.Identity)).double().eval()
    m_relu = Neuro2Semantic(**_small_kwargs(activation=nn.ReLU)).double().eval()
    _det_fill_(m_id)
    m_relu.load_state_dict(m_id.state_dict())
    with torch.no_grad():
        assert not torch.allclose(m_id(x), m_relu(x), atol=1e-4)

    # Train-mode dropout changes outputs across seeds
    m_drop = Neuro2Semantic(**_small_kwargs(drop_prob=0.5)).train()
    _det_fill_(m_drop)
    x_f32 = x.float()
    torch.manual_seed(11)
    y1 = m_drop(x_f32)
    torch.manual_seed(29)
    y2 = m_drop(x_f32)
    assert not torch.allclose(y1, y2)

    # Batch size 1 in train mode succeeds and restores bn.training; eval matches slice
    y_b1_train = m_drop(x_f32[:1])
    assert y_b1_train.shape == (1, 5)
    assert m_drop.bn.training is True
    with torch.no_grad():
        assert torch.allclose(m_id(x[:1]), m_id(x)[:1], atol=1e-13, rtol=0.0)

    # bn_eps, bn_momentum, and norm_eps propagate and affect behavior
    m_bn = (
        Neuro2Semantic(**_small_kwargs(bn_eps=1.5, bn_momentum=0.25, norm_eps=5.0))
        .double()
        .eval()
    )
    assert m_bn.bn.eps == 1.5
    assert m_bn.bn.momentum == 0.25
    m_bn.load_state_dict(m_id.state_dict())
    with torch.no_grad():
        assert not torch.allclose(
            m_bn(x, return_features=True)["features"],
            m_id(x, return_features=True)["features"],
            atol=1e-3,
        )
        # With norm_eps=5.0 dominating the L2 norm, embedding norm is strictly < 1
        emb_small = m_bn(x, return_features=True)["features"]
        assert (emb_small.norm(p=2.0, dim=-1) < 0.8).all()


def test_neuro2semantic_validation_errors():
    with pytest.raises(ValueError, match="activation"):
        Neuro2Semantic(**_small_kwargs(activation=nn.ReLU()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="activation"):
        Neuro2Semantic(**_small_kwargs(activation=int))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="embed_dim"):
        Neuro2Semantic(**_small_kwargs(embed_dim=0))
    with pytest.raises(ValueError, match="hidden_dim"):
        Neuro2Semantic(**_small_kwargs(hidden_dim=0))
    with pytest.raises(ValueError, match="n_layers"):
        Neuro2Semantic(**_small_kwargs(n_layers=0))
    with pytest.raises(ValueError, match="drop_prob"):
        Neuro2Semantic(**_small_kwargs(drop_prob=1.5))
    with pytest.raises(ValueError, match="bn_eps"):
        Neuro2Semantic(**_small_kwargs(bn_eps=0.0))
    with pytest.raises(ValueError, match="norm_eps"):
        Neuro2Semantic(**_small_kwargs(norm_eps=-1.0))

    model = Neuro2Semantic(**_small_kwargs()).eval()
    with pytest.raises(ValueError, match="3-D"):
        model(torch.randn(2, 6))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(2, 4, 10))
    with pytest.raises(ValueError, match="mask"):
        model(torch.randn(2, 6, 10), mask=torch.ones(2, 8))
    with pytest.raises(ValueError, match="mask"):
        model(torch.randn(2, 6, 10), mask=torch.ones(2, 6, 10))
