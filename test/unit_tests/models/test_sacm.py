# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Behavioral and numerical unit tests for SACM."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from braindecode.models import SACM


def _small_kwargs(**overrides):
    cfg = dict(
        n_chans=4,
        n_outputs=3,
        n_times=32,
        sfreq=200.0,
        spatial_dim=6,
        hidden_dim=8,
        embed_dim=10,
        n_blocks=4,
        kernel_size=5,
        dilation_period=3,
        drop_prob=0.0,
    )
    cfg.update(overrides)
    return cfg


def _det_fill_(module: nn.Module) -> None:
    with torch.no_grad():
        for idx, param in enumerate(module.parameters()):
            flat = torch.arange(param.numel(), dtype=param.dtype, device=param.device)
            scale = 0.45 if param.ndim >= 2 else 0.15
            vals = scale * torch.sin(flat * 0.31 + (idx + 1) * 0.47)
            if param.ndim >= 2:
                vals = vals + 0.25 * torch.cos(flat * 0.19 - idx * 0.23)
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
                    0.2
                    * torch.sin(
                        torch.arange(m.num_features, dtype=m.weight.dtype) + 0.5
                    )
                )
                m.running_var.copy_(
                    0.8
                    + 0.2
                    * torch.cos(torch.arange(m.num_features, dtype=m.weight.dtype))
                )


def test_sacm_default_paper_config_dilation_schedule_and_return_features():
    paper_model = SACM(n_chans=45, n_outputs=48, n_times=320, sfreq=200.0).eval()
    assert sum(p.numel() for p in paper_model.parameters()) == 7_002_200
    assert len(paper_model.dilated_stages) == 4

    # Verify exact periodic dilation and padding schedule across all 5 stages:
    # k=0: (1, 2), k=1: (4, 8), k=2: (16, 1), k=3: (2, 4), k=4: (8, 16)
    assert paper_model.stem_stage[0].dilation == (1,)
    assert paper_model.stem_stage[0].padding == (1,)
    assert paper_model.stem_stage[3].dilation == (2,)
    assert paper_model.stem_stage[3].padding == (2,)
    expected_dilations = [(4, 8), (16, 1), (2, 4), (8, 16)]
    for stage, (d1, d2) in zip(paper_model.dilated_stages, expected_dilations):
        assert stage.branch_1[0].dilation == (d1,)
        assert stage.branch_1[0].padding == (d1,)
        assert stage.branch_2[0].dilation == (d2,)
        assert stage.branch_2[0].padding == (d2,)

    model = SACM(**_small_kwargs()).double().eval()
    _det_fill_(model)
    x = torch.sin(torch.arange(2 * 4 * 32, dtype=torch.float64) * 0.21).reshape(
        2, 4, 32
    )
    with torch.no_grad():
        logits = model(x)
        feats = model(x, return_features=True)
        expected_logits = model.final_layer(feats["embedding"])
        feats_long = model(
            torch.randn(2, 4, 64, dtype=torch.float64), return_features=True
        )
    assert logits.shape == (2, 3)
    assert feats["features"].shape == (2, 10, 32)
    assert feats["embedding"].shape == (2, 10)
    assert feats["cls_token"] is None
    assert torch.allclose(
        feats["embedding"], feats["features"].mean(dim=-1), atol=1e-14
    )
    assert torch.equal(logits, expected_logits)
    assert feats_long["features"].shape == (2, 10, 64)
    assert feats_long["embedding"].shape == (2, 10)


def test_sacm_construction_and_input_validation():
    with pytest.raises(ValueError, match="kernel_size"):
        SACM(**_small_kwargs(kernel_size=4))
    with pytest.raises(ValueError, match="kernel_size"):
        SACM(**_small_kwargs(kernel_size=0))
    with pytest.raises(ValueError, match="n_blocks"):
        SACM(**_small_kwargs(n_blocks=0))
    with pytest.raises(ValueError, match="dilation_period"):
        SACM(**_small_kwargs(dilation_period=0))
    with pytest.raises(ValueError, match="spatial_dim"):
        SACM(**_small_kwargs(spatial_dim=0))
    with pytest.raises(ValueError, match="hidden_dim"):
        SACM(**_small_kwargs(hidden_dim=0))
    with pytest.raises(ValueError, match="embed_dim"):
        SACM(**_small_kwargs(embed_dim=0))
    with pytest.raises(ValueError, match="drop_prob"):
        SACM(**_small_kwargs(drop_prob=1.5))
    with pytest.raises(ValueError, match="bn_eps"):
        SACM(**_small_kwargs(bn_eps=0.0))
    with pytest.raises(ValueError, match="bn_momentum"):
        SACM(**_small_kwargs(bn_momentum=-0.1))
    with pytest.raises(ValueError, match="activation"):
        SACM(**_small_kwargs(activation=nn.GELU()))  # type: ignore[arg-type]

    model = SACM(**_small_kwargs()).eval()
    with pytest.raises(ValueError, match="3-D input"):
        model(torch.randn(2, 4))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(2, 5, 32))


def test_sacm_stage_equations_skip_glu_and_temporal_pooling():
    model = SACM(**_small_kwargs()).double().eval()
    _det_fill_(model)

    # With kernel_size=5 (half_k=2) and dilation_period=3:
    # k=0: d=(1, 2), p=(2, 4); k=1: d=(4, 1), p=(8, 2); k=2: d=(2, 4), p=(4, 8); k=3: d=(1, 2), p=(2, 4)
    assert model.stem_stage[0].padding == (2,)
    assert model.stem_stage[3].padding == (4,)
    assert model.dilated_stages[0].branch_1[0].dilation == (4,)
    assert model.dilated_stages[0].branch_1[0].padding == (8,)
    assert model.dilated_stages[0].branch_2[0].dilation == (1,)
    assert model.dilated_stages[0].branch_2[0].padding == (2,)

    x = torch.sin(torch.arange(2 * 4 * 32, dtype=torch.float64) * 0.17).reshape(
        2, 4, 32
    )
    with torch.no_grad():
        # Manual channel_proj -> stem_stage -> dilated_stages -> output_proj -> mean -> final_layer
        h = model.channel_proj[3](model.channel_proj[2](model.channel_proj[0](x)))
        h = model.stem_stage[7](
            model.stem_stage[6](
                model.stem_stage[5](
                    model.stem_stage[4](
                        model.stem_stage[3](
                            model.stem_stage[2](
                                model.stem_stage[1](model.stem_stage[0](h))
                            )
                        )
                    )
                )
            )
        )
        for stage in model.dilated_stages:
            branch = stage.branch_2(stage.branch_1(h))
            # Verify residual skip addition and post_act each materially alter output
            assert not torch.allclose(
                stage.post_act(h + branch), stage.post_act(branch)
            )
            assert not torch.allclose(stage.post_act(h + branch), h + branch)
            h_manual = stage.gated_conv(stage.post_act(h + branch))
            assert torch.allclose(stage(h), h_manual, atol=1e-14, rtol=0.0)
            h = h_manual
        encoded = model.output_proj[2](model.output_proj[1](model.output_proj[0](h)))
        expected = model.final_layer(encoded.mean(dim=-1))
        actual = model(x)
        # Perturbing only the last time step must change the pooled logits
        x_tail = x.clone()
        x_tail[:, :, -1] += 3.0
        actual_tail = model(x_tail)

    assert torch.allclose(actual, expected, atol=1e-14, rtol=0.0)
    assert not torch.allclose(actual, actual_tail, atol=1e-6)


def test_sacm_dropout_batch1_train_single_block_embed_dim_and_reset_head():
    # Dropout stochasticity in train() mode vs determinism in eval()
    m_drop = SACM(**_small_kwargs(drop_prob=0.5)).train()
    _det_fill_(m_drop)
    x = torch.randn(3, 4, 32)
    torch.manual_seed(11)
    y1 = m_drop(x)
    torch.manual_seed(22)
    y2 = m_drop(x)
    assert not torch.allclose(y1, y2)

    # Batch size 1 in training mode must succeed via BatchNorm guard
    y_b1 = m_drop(torch.randn(1, 4, 32))
    assert y_b1.shape == (1, 3) and torch.isfinite(y_b1).all()

    # n_blocks=1 (stem stage only, zero residual stages)
    m_one = SACM(**_small_kwargs(n_blocks=1)).eval()
    assert len(m_one.dilated_stages) == 0
    y_one = m_one(torch.randn(2, 4, 32))
    assert y_one.shape == (2, 3) and torch.isfinite(y_one).all()

    # Standalone embed_dim=128 rebuild and reset_head
    m_emb = SACM(n_chans=4, n_outputs=3, embed_dim=128).eval()
    assert m_emb(torch.randn(2, 4, 24)).shape == (2, 3)
    m_emb.reset_head(7)
    assert m_emb(torch.randn(2, 4, 24)).shape == (2, 7)
