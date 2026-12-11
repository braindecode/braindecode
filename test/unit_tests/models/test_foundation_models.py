# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD-3

import copy
import hashlib
import json
import os
import sys
import warnings
from contextlib import nullcontext
from pathlib import Path
from urllib.error import URLError

import mne
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio.transforms import Resample

import braindecode.models.luna as luna_module
import braindecode.models.zuna as zuna_module

try:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False

from braindecode.models import (
    AXON,
    CORTEG,
    DIVER1,
    LUNA,
    MAPA,
    REVE,
    ZUNA,
    CBraMod,
    CodeBrain,
    DuIN,
    Labram,
    PopulationTransformer,
    Pratibha2,
    SleepFM,
    SleepFMStager,
    STEEGFormer,
)
from braindecode.models.diver1 import _STCPE, channel_metadata_from_chs_info
from braindecode.models.labram import LABRAM_CHANNEL_ORDER
from braindecode.models.luna import _RotarySelfAttentionBlock
from braindecode.models.reve import (
    Attention,
    FourierEmb4D,
    ReveMAE,
    RevePositionBank,
    reve_block_masks,
)
from braindecode.models.steegformer import STEEGFORMER_CHANNEL_ORDER
from braindecode.modules import resolve_channel_positions
from braindecode.modules.channels import _reve_position_bank
from braindecode.util import resolve_montage_name

_ORIGINAL_TORCH_CAT = torch.cat


def _reject_empty_tensors(tensors, *args, **kwargs):
    dim = kwargs.get("dim", args[0] if args else 0)
    if any(tensor.shape[dim] == 0 for tensor in tensors):
        raise RuntimeError("backend does not support empty tensor concatenation")
    return _ORIGINAL_TORCH_CAT(tensors, *args, **kwargs)


@pytest.fixture
def n_times():
    return 1000


@pytest.fixture
def n_chans():
    return 128


@pytest.fixture
def chs_info():
    return [{"ch_name": ch_name} for ch_name in LABRAM_CHANNEL_ORDER]


@pytest.fixture
def ch_names(chs_info):
    return [ch["ch_name"] for ch in chs_info]


@pytest.fixture
def n_outputs():
    return 4


@pytest.fixture
def patch_size():
    return 200


@pytest.fixture
def emb_size():
    return 200


@pytest.fixture
def n_layers():
    return 2


@pytest.fixture
def num_heads():
    return 4


@pytest.fixture
def batch_size():
    return 4


@pytest.fixture
def model_config_tokenizer(
    n_times, n_chans, chs_info, n_outputs, patch_size, emb_size, n_layers, num_heads
):
    return {
        "n_times": n_times,
        "n_chans": n_chans,
        "chs_info": chs_info,
        "n_outputs": n_outputs,
        "patch_size": patch_size,
        "embed_dim": emb_size,
        "num_layers": n_layers,
        "num_heads": num_heads,
        "neural_tokenizer": True,
    }


@pytest.fixture
def model_config_decoder(
    n_times, n_chans, chs_info, n_outputs, patch_size, emb_size, n_layers, num_heads
):
    return {
        "n_times": n_times,
        "n_chans": n_chans,
        "chs_info": chs_info,
        "n_outputs": n_outputs,
        "patch_size": patch_size,
        "embed_dim": emb_size,
        "conv_in_channels": 8,
        "conv_out_channels": 8,
        "num_layers": n_layers,
        "num_heads": num_heads,
        "neural_tokenizer": False,
    }


@pytest.fixture
def model_tokenizer(model_config_tokenizer):
    return Labram(**model_config_tokenizer)


@pytest.fixture
def model_decoder(model_config_decoder):
    return Labram(**model_config_decoder)


# ==============================================================================
# Tests for Labram with neural_tokenizer=True (default)
# ==============================================================================


def _labram_embedded_tokens(model, x, ch_names):
    """Tokens once the position and time embeddings are added (input of ``pos_drop``)."""
    seen = {}
    handle = model.pos_drop.register_forward_pre_hook(
        lambda _module, args: seen.update(tokens=args[0].detach().clone())
    )
    with torch.no_grad():
        model(x, ch_names=ch_names)
    handle.remove()
    return seen["tokens"]


def _labram_numbered_time_slots(n_slots=16, emb_dim=200):
    """A time embedding whose slot ``i`` holds the value ``i`` in every dimension."""
    slots = torch.arange(n_slots, dtype=torch.float32).view(1, n_slots, 1)
    return slots.expand(1, n_slots, emb_dim).clone()


@pytest.mark.parametrize("n_times", [600, 800, 3000])
def test_labram_uses_pretrained_time_slots_at_any_window(n_times):
    # The original LaBraM keeps 16 absolute time slots whatever the window
    # (``time_embed`` in modeling_finetune.py), and a window of P patches adds
    # slot p to every token of patch p. The released weights hold those 16
    # slots (saved at 15 s), so they must load into a model built for any
    # window, and the slots it uses must be the first P ones.
    names = list(LABRAM_CHANNEL_ORDER[:3])
    released = Labram(n_chans=3, n_times=3000, n_outputs=0).state_dict()
    released["temporal_embedding"] = _labram_numbered_time_slots()
    model = Labram(n_chans=3, n_times=n_times, n_outputs=0).eval()

    model.load_state_dict(released)

    x = torch.randn(2, 3, n_times)
    with_slots = _labram_embedded_tokens(model, x, names)
    with torch.no_grad():
        model.temporal_embedding.zero_()
    without_slots = _labram_embedded_tokens(model, x, names)
    added = with_slots - without_slots
    n_patches = n_times // 200
    # Tokens are channel-major: (channel, patch) -> channel * n_patches + patch.
    per_patch = added[:, 1:].reshape(2, 3, n_patches, 200)
    expected = torch.arange(n_patches, dtype=torch.float32).view(1, 1, n_patches, 1)
    assert torch.allclose(per_patch, expected.expand_as(per_patch), atol=1e-5)
    assert torch.equal(added[:, 0], torch.zeros(2, 200))  # [CLS] has no time slot


def test_labram_long_window_keeps_pretrained_time_slots():
    # A window longer than the 16 released slots still builds; the first 16
    # slots come from the checkpoint, the others keep their initialization,
    # and the user is told that some of the slots in use are not pretrained.
    model = Labram(n_chans=3, n_times=6000, n_outputs=0)  # 30 patches
    own = model.temporal_embedding.detach().clone()
    released = Labram(n_chans=3, n_times=3000, n_outputs=0).state_dict()
    released["temporal_embedding"] = _labram_numbered_time_slots()

    with pytest.warns(UserWarning, match="time slots"):
        model.load_state_dict(released)

    loaded = model.temporal_embedding.detach()
    assert torch.equal(loaded[:, :16], _labram_numbered_time_slots())
    assert torch.equal(loaded[:, 16:30], own[:, 16:30])


def test_labram_loads_time_embedding_saved_with_one_slot_per_patch():
    # braindecode <= 1.8 sized the time embedding to the window (patches + 1
    # slots). Such checkpoints must keep loading and give the same outputs.
    names = list(LABRAM_CHANNEL_ORDER[:3])
    saved = Labram(n_chans=3, n_times=800, n_outputs=2).eval()
    state = saved.state_dict()
    state["temporal_embedding"] = state["temporal_embedding"][:, :5]
    x = torch.randn(2, 3, 800)
    with torch.no_grad():
        expected = saved(x, ch_names=names)

    reloaded = Labram(n_chans=3, n_times=800, n_outputs=2).eval()
    reloaded.load_state_dict(state)

    with torch.no_grad():
        assert torch.allclose(reloaded(x, ch_names=names), expected, atol=1e-6)


def test_labram_default_readout_is_mean_of_patch_tokens():
    # The original LaBraM fine-tunes on LayerNorm(mean of the patch tokens)
    # (use_mean_pooling=True in modeling_finetune.py and in
    # run_class_finetuning.py); its pretraining loss never uses [CLS].
    names = list(LABRAM_CHANNEL_ORDER[:3])
    model = Labram(n_chans=3, n_times=800, n_outputs=0).eval()
    seen = {}
    model.blocks[-1].register_forward_hook(
        lambda _module, _inputs, output: seen.update(tokens=output)
    )
    x = torch.randn(2, 3, 800)

    with torch.no_grad():
        features = model(x, ch_names=names)

    patch_mean = seen["tokens"][:, 1:].mean(1)
    expected = torch.nn.functional.layer_norm(patch_mean, (200,), eps=1e-6)
    assert torch.allclose(features, expected, atol=1e-5)


@pytest.mark.parametrize("with_token_norm", [True, False])
def test_labram_mean_pooling_loads_pretraining_checkpoint(with_token_norm):
    # The released weights come from pretraining: they hold the per-token
    # final ``norm`` and no pooling ``fc_norm``. The original fine-tuning script
    # leaves ``norm`` unused and starts ``fc_norm`` from its initialization.
    # A strict load must do the same, also when the state dict was already
    # filtered to the keys the model has (so without ``norm``).
    pretraining = Labram(
        n_chans=3, n_times=800, n_outputs=0, use_mean_pooling=False
    ).state_dict()
    if not with_token_norm:
        pretraining = {
            k: v for k, v in pretraining.items() if not k.startswith("norm.")
        }
    model = Labram(n_chans=3, n_times=800, n_outputs=0, use_mean_pooling=True)

    model.load_state_dict(pretraining)

    assert torch.equal(model.fc_norm.weight, torch.ones(200))
    assert torch.equal(model.fc_norm.bias, torch.zeros(200))
    assert torch.equal(model.cls_token, pretraining["cls_token"])


def test_labram_mean_pooling_rejects_cls_finetuned_checkpoint():
    # A checkpoint fine-tuned with the [CLS] readout has a head trained on
    # [CLS]; it must not load silently into a mean-pooling model.
    finetuned = Labram(
        n_chans=3, n_times=800, n_outputs=2, use_mean_pooling=False
    ).state_dict()
    model = Labram(n_chans=3, n_times=800, n_outputs=2, use_mean_pooling=True)

    with pytest.raises(RuntimeError, match="fc_norm"):
        model.load_state_dict(finetuned)


def test_labram_neural_tokenizer_initialization(model_tokenizer):
    """Test that the model initializes correctly in tokenizer mode."""
    assert model_tokenizer is not None
    assert model_tokenizer.neural_tokenizer is True
    assert model_tokenizer.n_chans == 128
    assert model_tokenizer.n_times == 1000
    assert model_tokenizer.n_outputs == 4


def test_labram_neural_tokenizer_gradient_flow(model_tokenizer, n_chans, n_times):
    """Test that gradients flow correctly through the model in tokenizer mode."""
    x = torch.randn(4, n_chans, n_times, requires_grad=True)
    output = model_tokenizer(x)
    loss = output.sum()
    loss.backward()

    # Check that gradients exist
    assert model_tokenizer.cls_token.grad is not None
    assert any(p.grad is not None for p in model_tokenizer.blocks[0].parameters())


# ==============================================================================
# Tests for Labram with neural_tokenizer=False (decoder mode)
# ==============================================================================


def test_labram_neural_decoder_initialization(model_decoder):
    """Test that the model initializes correctly in decoder mode."""
    assert model_decoder is not None
    assert model_decoder.neural_tokenizer is False
    assert model_decoder.n_chans == 128
    assert model_decoder.n_times == 1000
    assert model_decoder.n_outputs == 4


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "n_chans could not be inferred"),
        ({"n_chans": 4, "conv_in_channels": 3}, "divisible by in_channels"),
    ],
)
def test_labram_neural_decoder_rejects_bad_channels_at_construction(kwargs, match):
    """The decoder averages n_chans / conv_in_channels channels into each token."""
    with pytest.raises(ValueError, match=match):
        Labram(n_times=800, n_outputs=2, neural_tokenizer=False, **kwargs)


@pytest.mark.network
@pytest.mark.huggingface
def test_labram_can_load_pretrained_weights():
    """Ensure that Labram can load pre-trained weights from HuggingFace Hub."""
    mne_data_dir = mne.get_config("MNE_DATA")
    if mne_data_dir is None:
        mne_data_dir = str(Path.home() / "mne_data")
    cache_dir = Path(mne_data_dir) / "labram_pretrained"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = str(cache_dir)

    try:
        model = Labram.from_pretrained(
            "braindecode/labram-pretrained",
            cache_dir=cache_dir,
        )
    except (URLError, OSError) as err:
        pytest.skip(f"Could not download pretrained Labram checkpoint: {err}")

    # Verify model was loaded and can run a forward pass
    x = torch.randn(1, model.n_chans, model.n_times)
    output = model(x)
    assert output.shape[0] == 1


def test_labram_neural_decoder_gradient_flow(model_decoder, n_chans, n_times):
    """Test that gradients flow correctly through the model in decoder mode."""
    x = torch.randn(4, n_chans, n_times, requires_grad=True)
    output = model_decoder(x)
    loss = output.sum()
    loss.backward()

    # Check that gradients exist
    assert model_decoder.cls_token.grad is not None
    assert any(p.grad is not None for p in model_decoder.blocks[0].parameters())


def test_labram_neural_decoder_temporal_embeddings_match_time_patches(
    chs_info, n_times
):
    """Decoder mode adds one temporal embedding per temporal patch token."""
    model = Labram(
        n_times=n_times,
        chs_info=chs_info,
        n_outputs=4,
        patch_size=200,
        embed_dim=4,
        conv_in_channels=8,
        num_layers=0,
        num_heads=1,
        use_abs_pos_emb=False,
        # The [CLS] readout ends in ``norm``, replaced by Identity below, so
        # ``return_all_tokens`` gives the tokens as they enter the readout.
        use_mean_pooling=False,
        neural_tokenizer=False,
    )
    batch_size = 2
    x = torch.zeros(batch_size, len(chs_info), n_times)
    input_chans = torch.arange(len(LABRAM_CHANNEL_ORDER) + 1)
    model.norm = nn.Identity()
    model.pos_drop = nn.Identity()

    with torch.no_grad():
        model.cls_token.zero_()
        model.patch_embed[0].proj.weight.zero_()
        model.patch_embed[0].proj.bias.zero_()
        model.temporal_embedding.zero_()
        expected_time_embed = torch.arange(
            1,
            model.patch_embed[0].n_patchs * model.embed_dim + 1,
            dtype=model.temporal_embedding.dtype,
        ).reshape(1, model.patch_embed[0].n_patchs, model.embed_dim)
        model.temporal_embedding[:, 1:, :] = expected_time_embed

    features = model.forward_features(
        x, input_chans=input_chans, return_all_tokens=True
    )

    assert features.shape == (
        batch_size,
        model.patch_embed[0].n_patchs + 1,
        model.embed_dim,
    )
    assert torch.equal(features[:, 0], torch.zeros_like(features[:, 0]))
    assert torch.equal(
        features[:, 1:],
        expected_time_embed.expand(batch_size, -1, -1),
    )


# ==============================================================================
# Tests for Dimensionality Consistency between modes
# ==============================================================================


def test_labram_output_shapes_consistency_between_modes(n_times, chs_info, n_outputs):
    """Ensure that both modes produce compatible outputs."""
    batch_size = 2

    model_tokenizer = Labram(
        n_times=n_times,
        chs_info=chs_info,
        n_outputs=n_outputs,
        neural_tokenizer=True,
    )

    model_decoder = Labram(
        n_times=n_times,
        chs_info=chs_info,
        n_outputs=n_outputs,
        neural_tokenizer=False,
    )

    x = torch.randn(batch_size, len(chs_info), n_times)

    output_tokenizer = model_tokenizer(x)
    output_decoder = model_decoder(x)

    # Both should have the same output shape
    assert output_tokenizer.shape == output_decoder.shape == (batch_size, n_outputs)


# ==============================================================================
# Tests for Edge Cases
# ==============================================================================


def test_labram_small_input_size(chs_info):
    """Test with small input size."""
    model = Labram(
        n_times=400,
        chs_info=chs_info,
        n_outputs=4,
        patch_size=200,
        neural_tokenizer=True,
    )

    x = torch.randn(2, len(chs_info), 400)
    output = model(x)

    assert output.shape == (2, 4)


def test_labram_large_patch_size_warning():
    """Test that warning is issued when patch_size > n_times."""
    with pytest.warns(UserWarning, match="patch_size.*n_times"):
        model = Labram(
            n_times=400,
            n_chans=32,
            n_outputs=4,
            patch_size=500,  # Larger than n_times
            neural_tokenizer=True,
        )


# ==============================================================================
# Tests for Input Validation
# ==============================================================================


def test_labram_wrong_input_shape(model_tokenizer):
    """Test that wrong input shape raises error."""
    # Wrong shape (missing channel dimension)
    x = torch.randn(2, 1000)

    with pytest.raises((RuntimeError, ValueError, IndexError)):
        model_tokenizer(x)


def test_labram_wrong_channel_count(model_tokenizer, n_times):
    """Test with wrong number of channels."""
    # Wrong number of channels
    x = torch.randn(2, 32, n_times)

    # This might not raise immediately but could cause issues
    # depending on how the model is implemented
    try:
        output = model_tokenizer(x)
        # If it doesn't raise, the shape might be unexpected
        assert output is not None
    except (RuntimeError, IndexError, ValueError):
        # Expected behavior
        pass


# ==============================================================================
# Tests for Labram Channel Reordering
# ==============================================================================


@pytest.mark.parametrize("qkv_bias", [False, True])
def test_labram_attention_calls_qkv_module(qkv_bias):
    # Adapters such as LoRA hook or replace ``attn.qkv``; the attention has to call
    # the module, not only read its weight, or they have no effect.
    ch_names = list(LABRAM_CHANNEL_ORDER[:4])
    model = Labram(n_chans=4, n_outputs=2, n_times=800, qkv_bias=qkv_bias).eval()
    attentions = [block.attn for block in model.blocks]
    if qkv_bias:  # non-zero biases, as in the checkpoint
        for attn in attentions:
            torch.nn.init.normal_(attn.q_bias)
            torch.nn.init.normal_(attn.v_bias)
    x = torch.randn(2, 4, 800)
    reference = model(x, ch_names=ch_names)

    calls = []
    handles = [
        attn.qkv.register_forward_hook(lambda *_: calls.append(None))
        for attn in attentions
    ]
    assert torch.equal(model(x, ch_names=ch_names), reference)
    assert len(calls) == len(attentions)
    for handle in handles:
        handle.remove()

    for attn in attentions:  # an adapter that changes the projection
        attn.qkv.register_forward_hook(lambda _m, _i, out: 2 * out)
    assert not torch.allclose(model(x, ch_names=ch_names), reference)


def test_labram_channel_order_constant_exported():
    """Test that LABRAM_CHANNEL_ORDER is exported and has expected format."""
    assert LABRAM_CHANNEL_ORDER is not None
    assert isinstance(LABRAM_CHANNEL_ORDER, (list, tuple))
    assert len(LABRAM_CHANNEL_ORDER) > 100  # Should have 100+ channels
    assert "FP1" in LABRAM_CHANNEL_ORDER
    assert "CZ" in LABRAM_CHANNEL_ORDER
    assert "O2" in LABRAM_CHANNEL_ORDER


# ==============================================================================
# Tests for Labram.forward(ch_names=...) subset / case / error paths
# ==============================================================================


def _small_labram_for_ch_names(chs_info, n_outputs):
    """Build a tiny tokenizer-mode Labram on the full canonical bank."""
    return Labram(
        n_times=400,
        chs_info=chs_info,
        n_outputs=n_outputs,
        patch_size=200,
        embed_dim=64,
        num_layers=1,
        num_heads=4,
        neural_tokenizer=True,
    )


def test_labram_forward_with_ch_names_subset(chs_info, n_outputs):
    """Forward an arbitrary subset of canonical channels via ch_names."""
    model = _small_labram_for_ch_names(chs_info, n_outputs)
    model.eval()

    # Pick 8 canonical channels in non-canonical order
    subset = [LABRAM_CHANNEL_ORDER[i] for i in (10, 0, 30, 5, 60, 15, 90, 20)]
    x = torch.randn(2, len(subset), 400)

    with torch.no_grad():
        out = model(x, ch_names=subset)

    assert out.shape == (2, n_outputs)


def test_labram_forward_ch_names_is_case_insensitive(chs_info, n_outputs):
    """Mixed-case ch_names should match LABRAM_CHANNEL_ORDER case-insensitively."""
    model = _small_labram_for_ch_names(chs_info, n_outputs)
    model.eval()

    upper = [LABRAM_CHANNEL_ORDER[i] for i in (0, 10, 20)]
    mixed = [name.title() for name in upper]  # e.g. "Fp1", "Fpz", ...
    x = torch.randn(1, len(mixed), 400)

    with torch.no_grad():
        out_upper = model(x, ch_names=upper)
        out_mixed = model(x, ch_names=mixed)

    # Same channels under either casing -> identical outputs.
    assert torch.allclose(out_upper, out_mixed)


def test_labram_forward_ch_names_unknown_channel_raises(chs_info, n_outputs):
    """Unknown channel names should produce a clear ValueError."""
    model = _small_labram_for_ch_names(chs_info, n_outputs)
    bad_names = [LABRAM_CHANNEL_ORDER[0], "NOT_A_REAL_CHANNEL"]
    x = torch.randn(1, len(bad_names), 400)

    with pytest.raises(ValueError, match="LABRAM_CHANNEL_ORDER"):
        model(x, ch_names=bad_names)


def test_labram_forward_ch_names_length_mismatch_raises(chs_info, n_outputs):
    """len(ch_names) must equal x.shape[1]."""
    model = _small_labram_for_ch_names(chs_info, n_outputs)
    names = [LABRAM_CHANNEL_ORDER[i] for i in (0, 1, 2)]
    x = torch.randn(1, 4, 400)  # 4 channels, 3 names

    with pytest.raises(ValueError, match="len.ch_names"):
        model(x, ch_names=names)


def test_labram_forward_none_ch_names_wrong_count_raises(chs_info, n_outputs):
    """ch_names=None with a non-canonical channel count must raise early."""
    model = _small_labram_for_ch_names(chs_info, n_outputs)
    x = torch.randn(1, 22, 400)  # not 128

    with pytest.raises(ValueError, match="built for n_chans=128 and got 22 channels"):
        model(x)


def test_labram_forward_return_flags_remain_positional(chs_info, n_outputs, n_chans):
    """Back-compat: return_* flags can still be passed positionally."""
    model = _small_labram_for_ch_names(chs_info, n_outputs)
    model.eval()
    x = torch.randn(1, n_chans, 400)

    with torch.no_grad():
        out_default = model(x)
        # Positional: return_patch_tokens=False, return_all_tokens=True.
        # ch_names comes after the return flags, so this triggers the all-tokens path
        # without forcing callers to switch to kwargs for the return flags.
        out_all = model(x, False, True)

    assert out_default.shape == (1, n_outputs)
    # all_tokens returns one token per CLS + (n_chans * n_patches) patch
    # tokens; only the trailing dim has to equal n_outputs.
    assert out_all.dim() == 3
    assert out_all.shape[0] == 1
    assert out_all.shape[-1] == n_outputs
    assert out_all.shape[1] > 1  # more than just the CLS token


# ==============================================================================
# Tests for LUNA Model Variants (Base, Large, Huge)
# ==============================================================================


@pytest.fixture
def luna_base_config():
    """Configuration for LUNA Base variant."""
    return {
        "n_outputs": 2,
        "n_chans": 22,
        "n_times": 1000,
        "embed_dim": 64,
        "num_queries": 4,
        "depth": 8,
        "num_heads": 2,
    }


@pytest.fixture
def luna_large_config():
    """Configuration for LUNA Large variant."""
    return {
        "n_outputs": 2,
        "n_chans": 22,
        "n_times": 1000,
        "embed_dim": 96,
        "num_queries": 6,
        "depth": 10,
        "num_heads": 2,
    }


@pytest.fixture
def luna_huge_config():
    """Configuration for LUNA Huge variant."""
    return {
        "n_outputs": 2,
        "n_chans": 22,
        "n_times": 1000,
        "embed_dim": 128,
        "num_queries": 8,
        "depth": 24,
        "num_heads": 2,
    }


@pytest.fixture
def luna_base_model(luna_base_config):
    """Create LUNA Base model."""
    return LUNA(**luna_base_config)


@pytest.fixture
def luna_large_model(luna_large_config):
    """Create LUNA Large model."""
    return LUNA(**luna_large_config)


@pytest.fixture
def luna_huge_model(luna_huge_config):
    """Create LUNA Huge model."""
    return LUNA(**luna_huge_config)


@pytest.fixture
def luna_base_pretrained_model():
    """Load LUNA Base pretrained model from HuggingFace Hub.

    This fixture downloads and caches the base model. Uses mne_data folder
    for persistence across CI runs.

    Model located at: https://huggingface.co/thorir/LUNA

    Available variants:
    - LUNA_base.safetensors (embed_dim=64, num_queries=4, depth=8)
    - LUNA_large.safetensors (embed_dim=96, num_queries=6, depth=10)
    - LUNA_huge.safetensors (embed_dim=128, num_queries=8, depth=24)
    """
    if not HAS_SAFETENSORS:
        pytest.skip("safetensors and huggingface_hub are required")

    # Set cache directory to mne_data for CI persistence
    mne_data_dir = mne.get_config("MNE_DATA")
    if mne_data_dir is None:
        mne_data_dir = str(Path.home() / "mne_data")
    cache_dir = str(Path(mne_data_dir) / "luna_pretrained")

    # Load from HuggingFace Hub with mne_data cache
    try:
        # Download the safetensors file
        model_path = hf_hub_download(
            repo_id="thorir/LUNA",
            filename="LUNA_base.safetensors",
            cache_dir=cache_dir,
        )

        # Create model instance for classification (fine-tuning)
        model = LUNA(
            n_outputs=2,
            n_chans=22,
            n_times=1000,
            embed_dim=64,
            num_queries=4,
            depth=8,
        )

        # Load weights using safetensors
        state_dict = load_file(model_path)
        # load_state_dict applies model.mapping automatically
        model.load_state_dict(state_dict, strict=False)

        return model
    except Exception as e:
        # Skip tests if model not available
        pytest.skip(
            f"Pretrained model not available: {type(e).__name__}: {str(e)[:100]}"
        )


# ==============================================================================
# Tests for LUNA Base Variant
# ==============================================================================


def test_luna_base_initialization(luna_base_model, luna_base_config):
    """Test LUNA Base initialization with correct architecture."""
    assert luna_base_model is not None
    assert luna_base_model.embed_dim == 64
    assert luna_base_model.num_queries == 4
    assert luna_base_model.depth == 8
    assert len(luna_base_model.blocks) == 8


def test_luna_base_parameter_count(luna_base_model):
    """Test LUNA Base has expected parameter count."""
    total_params = sum(p.numel() for p in luna_base_model.parameters())
    # Base should have roughly 7M parameters
    assert 5_000_000 < total_params < 10_000_000


def test_luna_base_gradient_flow(luna_base_model):
    """Test that gradients flow correctly through LUNA Base."""
    x = torch.randn(2, 22, 1000, requires_grad=True)
    output = luna_base_model(x)
    loss = output.sum()
    loss.backward()

    # Check that gradients exist in transformer blocks
    assert any(p.grad is not None for p in luna_base_model.blocks[0].parameters())
    # Check gradient in final classification head
    assert luna_base_model.final_layer.decoder_ffn.fc1.weight.grad is not None


def test_luna_full_rotary_attention_avoids_empty_concatenation(monkeypatch):
    """Full-head RoPE does not concatenate zero-width tensor views."""
    monkeypatch.setattr(torch, "cat", _reject_empty_tensors)
    attention = _RotarySelfAttentionBlock(dim=32, num_heads=4)
    signal = torch.randn(2, 10, 32, requires_grad=True)

    output = attention(signal)
    output.sum().backward()

    assert output.shape == signal.shape
    assert signal.grad is not None


def test_luna_rotary_embedding_is_native_and_checkpoint_compatible():
    """LUNA uses Braindecode-native RoPE without changing checkpoint keys."""
    attention = _RotarySelfAttentionBlock(dim=32, num_heads=4)

    assert type(attention.rotary_emb).__module__ == luna_module.__name__
    assert "rotary_emb.freqs" in attention.state_dict()
    expected = 1.0 / (10000 ** (torch.arange(0, 8, 2).float() / 8))
    torch.testing.assert_close(attention.rotary_emb.freqs, expected)


def test_luna_upstream_norm_checkpoint_loads():
    model = LUNA(n_outputs=2, n_chans=4, n_times=256, sfreq=256).eval()
    rev = {v: k for k, v in model.mapping.items()}
    upstream = {rev.get(k, k): v.clone() for k, v in model.state_dict().items()}
    upstream["channel_location_embedder.0.norm.weight"].fill_(2.0)
    upstream["cross_attn.ffn.norm.weight"].fill_(3.0)
    reloaded = LUNA(n_outputs=2, n_chans=4, n_times=256, sfreq=256).eval()
    reloaded.load_state_dict(upstream, strict=True)
    assert torch.all(reloaded.channel_location_embedder.norm.weight == 2.0)
    assert torch.all(reloaded.cross_attn.ffn.norm.weight == 3.0)


@pytest.mark.parametrize("axis_dim", [2, 4, 8])
def test_zuna_builds_rotary_frequency_table_natively(axis_dim):
    """ZUNA's native table matches rotary-embedding-torch semantics."""
    positions = torch.arange(5, dtype=torch.float32)
    table = zuna_module._build_rotary_frequency_table(
        positions, axis_dim=axis_dim, theta=10000.0
    )

    embedding_dim = max(axis_dim, 4)
    inverse_frequencies = 1.0 / (
        10000.0 ** (torch.arange(0, embedding_dim, 2).float() / embedding_dim)
    )
    expected = torch.outer(positions, inverse_frequencies).repeat_interleave(2, dim=1)
    torch.testing.assert_close(table, expected[:, :axis_dim])


def _pairwise_rope_kernel(x, cos, sin, position_ids, offset, mode):
    """Stand-in for Gaudi's ``apply_rotary_pos_emb`` in PAIRWISE mode (no autograd)."""
    assert position_ids is None and offset == 0 and mode == "PAIRWISE"
    with torch.no_grad():
        real, imag = x[..., 0::2], x[..., 1::2]
        c, s = cos[..., 0::2], sin[..., 0::2]
        return torch.stack((real * c - imag * s, imag * c + real * s), -1).flatten(-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zuna_hpu_fused_rotary_matches_the_formula(monkeypatch, dtype):
    """The HPU rotary path (fused kernel forward, inverse rotation backward)
    gives the formula's outputs and gradients."""
    import types

    kernels = types.ModuleType("habana_frameworks.torch.hpex.kernels")
    kernels.apply_rotary_pos_emb = _pairwise_rope_kernel
    kernels.RotaryPosEmbeddingMode = types.SimpleNamespace(PAIRWISE="PAIRWISE")
    monkeypatch.setitem(sys.modules, kernels.__name__, kernels)

    model = ZUNA(chs_info=_zuna_chs_info(), n_times=256, **_ZUNA_SMALL)
    cos, sin = model.encoder.rotary_cosine, model.encoder.rotary_sine
    rope = model.encoder.layers[0].attention.rotary_embedding
    shape = (2, cos.shape[0], 2, cos.shape[1])
    gen = torch.Generator().manual_seed(0)
    query, key, grad_q, grad_k = (
        torch.randn(shape, generator=gen).to(dtype) for _ in range(4)
    )

    outputs, grads = [], []
    for rotate in (rope, lambda q, k, c, s: zuna_module._hpu_fused_rotary(q, k, c, s)):
        q, k = query.clone().requires_grad_(), key.clone().requires_grad_()
        out = rotate(q, k, cos, sin)
        torch.autograd.backward(out, [grad_q, grad_k])
        outputs.append(out)
        grads.append((q.grad, k.grad))

    for expected, actual in zip(outputs[0] + grads[0], outputs[1] + grads[1]):
        assert actual.dtype == expected.dtype
        if dtype == torch.float32:
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        else:  # the formula rounds each gradient term to bfloat16, the kernel once
            torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1.6e-2)


# ==============================================================================
# Tests for ZUNA's on_non_divisible option
# ==============================================================================

_ZUNA_SMALL = dict(n_outputs=2, sfreq=250.0, dim=64, n_layers=1, n_heads=2, head_dim=32)


def _zuna_chs_info():
    info = mne.create_info(["Fz", "Cz", "Pz", "C3", "C4", "O1"], 250.0, "eeg")
    info.set_montage("colin27_1020")
    return info["chs"]


def test_zuna_pads_non_divisible_n_times_by_default():
    """The default ``on_non_divisible="pad"`` accepts any window (with a warning);
    ``"error"`` restores the strict behavior."""
    with pytest.warns(UserWarning, match="not divisible"):
        model = ZUNA(chs_info=_zuna_chs_info(), n_times=1000, **_ZUNA_SMALL)
    out = model(torch.randn(1, len(_zuna_chs_info()), 1000))
    assert torch.isfinite(out).all()
    with pytest.raises(ValueError, match="divisible"):
        ZUNA(
            chs_info=_zuna_chs_info(),
            n_times=1000,
            on_non_divisible="error",
            **_ZUNA_SMALL,
        )


def test_zuna_rejects_invalid_on_non_divisible():
    """An unknown ``on_non_divisible`` value raises, even for a divisible n_times."""
    with pytest.raises(ValueError, match="on_non_divisible"):
        ZUNA(
            chs_info=_zuna_chs_info(),
            n_times=1024,
            on_non_divisible="bogus",
            **_ZUNA_SMALL,
        )


def test_zuna_pad_equals_explicit_zero_padding():
    """``"pad"`` matches the same weights built with a padded ``n_times``."""
    torch.manual_seed(0)
    padded = ZUNA(
        chs_info=_zuna_chs_info(), n_times=1000, on_non_divisible="pad", **_ZUNA_SMALL
    ).eval()
    reference = ZUNA(chs_info=_zuna_chs_info(), n_times=1024, **_ZUNA_SMALL).eval()
    reference.load_state_dict(padded.state_dict())
    x = torch.randn(2, 6, 1000)
    torch.testing.assert_close(
        padded(x), reference(torch.nn.functional.pad(x, (0, 24))), rtol=0, atol=0
    )


def test_zuna_crop_drops_trailing_samples():
    """``"crop"`` matches the same weights built with a cropped ``n_times``."""
    torch.manual_seed(0)
    cropped = ZUNA(
        chs_info=_zuna_chs_info(), n_times=1000, on_non_divisible="crop", **_ZUNA_SMALL
    ).eval()
    reference = ZUNA(chs_info=_zuna_chs_info(), n_times=992, **_ZUNA_SMALL).eval()
    reference.load_state_dict(cropped.state_dict())
    x = torch.randn(2, 6, 1000)
    torch.testing.assert_close(cropped(x), reference(x[..., :992]), rtol=0, atol=0)



def test_zuna_names_without_locations_take_their_montage_position():
    chs = _zuna_chs_info()
    names_only = [{"ch_name": ch["ch_name"], "loc": [0.0] * 12} for ch in chs]
    kw = dict(n_times=1024, **_ZUNA_SMALL)
    with pytest.warns(UserWarning, match="standard 10-05 position"):
        filled = ZUNA(chs_info=names_only, **kw)
    info = mne.create_info([ch["ch_name"] for ch in chs], 250.0, "eeg")
    info.set_montage("colin27_1005")
    reference = ZUNA(chs_info=info["chs"], **kw)
    torch.testing.assert_close(
        filled.encoder.rotary_cosine, reference.encoder.rotary_cosine
    )
    names_only[0]["ch_name"] = "XYZ"
    with pytest.raises(ValueError, match="XYZ"):
        ZUNA(chs_info=names_only, **kw)
    with pytest.warns(UserWarning, match="pretrained at 256 Hz"):
        ZUNA(chs_info=chs, **kw)  # _ZUNA_SMALL is at 250 Hz
    in_mm = [dict(ch, loc=ch["loc"] * 1000) for ch in chs]
    with pytest.warns(UserWarning, match="in metres"):
        ZUNA(chs_info=in_mm, **kw)


# ==============================================================================
# Tests for ZUNA's registers option
# ==============================================================================


def _zuna_pair(**kwargs):
    """A ZUNA with registers and one without, with the same weights."""
    kw = dict(chs_info=_zuna_chs_info(), n_times=1024, **_ZUNA_SMALL, **kwargs)
    torch.manual_seed(0)
    with pytest.warns(UserWarning, match="pretrained at 256 Hz"):
        with_registers = ZUNA(**kw).eval()
        without = ZUNA(registers=False, **kw).eval()
    torch.nn.init.normal_(with_registers.encoder.registers)
    without.load_state_dict(with_registers.state_dict())  # strict: same keys
    return with_registers, without


def test_zuna_default_keeps_the_registers():
    """``registers=True`` (the default) is the published encoder: same buffers,
    two tokens per patch, output identical to a model built without the option."""
    kw = dict(chs_info=_zuna_chs_info(), n_times=1024, **_ZUNA_SMALL)
    torch.manual_seed(0)
    with pytest.warns(UserWarning, match="pretrained at 256 Hz"):
        default = ZUNA(**kw).eval()
        explicit = ZUNA(registers=True, **kw).eval()
    explicit.load_state_dict(default.state_dict())
    n_tokens = 6 * 1024 // 32
    assert default.encoder.rotary_cosine.shape[0] == 2 * n_tokens
    assert default.encoder.registers.requires_grad
    x = torch.randn(2, 6, 1024)
    torch.testing.assert_close(default(x), explicit(x), rtol=0, atol=0)


def test_zuna_without_registers_runs_on_the_patch_tokens():
    """``registers=False``: the same parameters, the patch rows of the rotary
    tables, and the encoder applied to the patch tokens alone."""
    with_registers, without = _zuna_pair()
    assert without.encoder.rotary_cosine.shape[0] == 6 * 1024 // 32
    torch.testing.assert_close(
        without.encoder.rotary_cosine,
        with_registers.encoder.rotary_cosine[1::2],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        without.encoder.rotary_sine,
        with_registers.encoder.rotary_sine[1::2],
        rtol=0,
        atol=0,
    )

    x = torch.randn(2, 6, 1024)
    encoder = with_registers.encoder
    hidden = encoder.tok_embeddings(with_registers.patch_embedding(x))
    for layer in encoder.layers:
        hidden = layer(
            hidden, encoder.rotary_cosine[1::2], encoder.rotary_sine[1::2]
        )
    latents = encoder.output(encoder.norm(hidden)).reshape(2, 6, -1, 32).mean(dim=2)
    expected = with_registers.final_layer(latents)
    torch.testing.assert_close(without(x), expected)
    assert not torch.allclose(without(x), with_registers(x))


def test_zuna_without_registers_trains_without_the_register_parameter():
    """The register parameter is loaded but unused: no gradient, frozen."""
    _, without = _zuna_pair()
    without.train()
    assert not without.encoder.registers.requires_grad
    without(torch.randn(2, 6, 1024)).sum().backward()
    assert without.encoder.registers.grad is None
    grads = [
        p.grad for n, p in without.named_parameters() if n != "encoder.registers"
    ]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)

def test_reve_attention_matches_explicit_attention():
    attention = Attention(dim=16, heads=2, head_dim=8)
    x = torch.randn(2, 5, 16, requires_grad=True)
    q, k, v = (
        t.reshape(2, 5, 2, 8).transpose(1, 2)
        for t in attention.to_qkv(attention.norm(x)).chunk(3, dim=-1)
    )
    weights = (q @ k.transpose(-1, -2) / 8**0.5).softmax(dim=-1)
    expected = attention.to_out((weights @ v).transpose(1, 2).reshape(2, 5, 16))
    actual = attention(x)
    torch.testing.assert_close(actual, expected)
    parameters = (x, *attention.parameters())
    actual_grads = torch.autograd.grad(
        actual.square().sum(), parameters, retain_graph=True
    )
    expected_grads = torch.autograd.grad(expected.square().sum(), parameters)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


# ==============================================================================
# Tests for LUNA Large Variant
# ==============================================================================


def test_luna_large_initialization(luna_large_model, luna_large_config):
    """Test LUNA Large initialization with correct architecture."""
    assert luna_large_model is not None
    assert luna_large_model.embed_dim == 96
    assert luna_large_model.num_queries == 6
    assert luna_large_model.depth == 10
    assert len(luna_large_model.blocks) == 10


def test_luna_large_parameter_count(luna_large_model):
    """Test LUNA Large has expected parameter count."""
    total_params = sum(p.numel() for p in luna_large_model.parameters())
    # Large should have roughly 43M parameters
    assert 30_000_000 < total_params < 60_000_000


def test_luna_large_gradient_flow(luna_large_model):
    """Test that gradients flow correctly through LUNA Large."""
    x = torch.randn(2, 22, 1000, requires_grad=True)
    output = luna_large_model(x)
    loss = output.sum()
    loss.backward()

    # Check that gradients exist in transformer blocks
    assert any(p.grad is not None for p in luna_large_model.blocks[0].parameters())
    # Check gradient in final classification head
    assert luna_large_model.final_layer.decoder_ffn.fc1.weight.grad is not None


# ==============================================================================
# Tests for LUNA Huge Variant
# ==============================================================================


def test_luna_huge_initialization(luna_huge_model, luna_huge_config):
    """Test LUNA Huge initialization with correct architecture."""
    assert luna_huge_model is not None
    assert luna_huge_model.embed_dim == 128
    assert luna_huge_model.num_queries == 8
    assert luna_huge_model.depth == 24
    assert len(luna_huge_model.blocks) == 24


def test_luna_huge_parameter_count(luna_huge_model):
    """Test LUNA Huge has expected parameter count."""
    total_params = sum(p.numel() for p in luna_huge_model.parameters())
    # Huge should have roughly 312M parameters
    assert 250_000_000 < total_params < 350_000_000


def test_luna_huge_gradient_flow(luna_huge_model):
    """Test that gradients flow correctly through LUNA Huge."""
    x = torch.randn(2, 22, 1000, requires_grad=True)
    output = luna_huge_model(x)
    loss = output.sum()
    loss.backward()

    # Check that gradients exist in transformer blocks
    assert any(p.grad is not None for p in luna_huge_model.blocks[0].parameters())
    # Check gradient in final classification head
    assert luna_huge_model.final_layer.decoder_ffn.fc1.weight.grad is not None


# ==============================================================================
# Tests for LUNA Variant Comparisons
# ==============================================================================


def test_luna_channel_embed_batch_ordering(luna_base_config):
    # channel embeddings should be consistent within each batch element
    luna_base_config["n_chans"] = 3
    luna_base_config["n_times"] = 80
    luna_base_config["patch_size"] = 20
    model = LUNA(**luna_base_config)
    model.eval()

    B, C, num_patches = 2, 3, 4
    channel_locations = torch.zeros(B, C, 3)
    for c in range(C):
        channel_locations[0, c, 0] = c / (C - 1)
        channel_locations[1, c, 1] = c / (C - 1)

    x_signal = torch.randn(B, C, 80)
    with torch.no_grad():
        x_tok, ch_emb = model.prepare_tokens(x_signal, channel_locations, mask=None)

    # each batch's patches should have identical channel embeddings
    b0 = ch_emb[:num_patches, 1, :]
    b1 = ch_emb[num_patches:, 1, :]
    for i in range(1, num_patches):
        assert torch.allclose(b0[0], b0[i], atol=1e-5)
    for i in range(1, num_patches):
        assert torch.allclose(b1[0], b1[i], atol=1e-5)

    # embeddings for different batches (with different channel_locations)
    # should not be identical
    assert not torch.allclose(b0[0], b1[0], atol=1e-5)


def test_luna_reconstruction_batch_independent():
    # Each sample of a batch must give the output it gives alone.
    model = LUNA(n_chans=3, n_outputs=0, n_times=80, patch_size=20, embed_dim=32)
    model.eval()

    x = torch.randn(2, 3, 80)
    channel_names = torch.tensor([[0, 1, 2], [10, 11, 12]])
    with torch.no_grad():
        batched = model(x, channel_names=channel_names)
        for i in range(2):
            alone = model(x[i : i + 1], channel_names=channel_names[i : i + 1])
            torch.testing.assert_close(batched[i], alone[0], atol=1e-5, rtol=0)
        # One (C,) id vector is shared by every sample.
        shared = model(x, channel_names=channel_names[0])
        expanded = model(x, channel_names=channel_names[0].expand(2, -1))
    torch.testing.assert_close(shared, expanded)


def test_luna_mapping_includes_temperature_typo():
    # pretrained weights have typo key, mapping should handle it
    model = LUNA(
        n_outputs=2, n_chans=22, n_times=1000, embed_dim=64, num_queries=4, depth=8
    )
    assert "cross_attn.temparature" in model.mapping


@pytest.mark.parametrize(
    "patch_size, embed_dim, message",
    [
        (0, 16, "patch_size must be a positive multiple of 4"),
        (34, 16, "patch_size must be a positive multiple of 4"),
        (40, 0, "embed_dim must be a positive multiple of 16"),
        (40, 18, "embed_dim must be a positive multiple of 16"),
    ],
)
def test_luna_rejects_incompatible_patch_geometry(patch_size, embed_dim, message):
    with pytest.raises(ValueError, match=message):
        LUNA(
            n_chans=3,
            n_times=max(2 * patch_size, 8),
            n_outputs=2,
            patch_size=patch_size,
            embed_dim=embed_dim,
            num_queries=2,
            depth=1,
        )


@pytest.mark.parametrize("patch_size, embed_dim", [(4, 16), (36, 32)])
def test_luna_custom_patch_geometry(patch_size, embed_dim):
    model = LUNA(
        n_chans=3,
        n_times=2 * patch_size,
        n_outputs=2,
        patch_size=patch_size,
        embed_dim=embed_dim,
        num_queries=2,
        depth=1,
    )
    x = torch.randn(2, 3, 2 * patch_size, requires_grad=True)
    predictions = model(x)
    assert predictions.shape == (2, 2)
    predictions.square().mean().backward()
    assert torch.isfinite(x.grad).all()


def test_luna_variants_parameter_count_hierarchy(
    luna_base_model, luna_large_model, luna_huge_model
):
    """Test that parameter counts follow the hierarchy Base < Large < Huge."""
    base_params = sum(p.numel() for p in luna_base_model.parameters())
    large_params = sum(p.numel() for p in luna_large_model.parameters())
    huge_params = sum(p.numel() for p in luna_huge_model.parameters())

    assert base_params < large_params
    assert large_params < huge_params


def test_luna_variants_device_compatibility(
    luna_base_model, luna_large_model, luna_huge_model
):
    """Test LUNA variants give the CPU output on the available accelerators."""
    x = torch.randn(2, 22, 1000)
    devices = [
        device
        for device, available in [
            ("cuda", torch.cuda.is_available()),
            ("mps", torch.backends.mps.is_available()),
        ]
        if available
    ]

    for model_name, model in [
        ("Base", luna_base_model),
        ("Large", luna_large_model),
        ("Huge", luna_huge_model),
    ]:
        model.eval()
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 2), f"LUNA {model_name} output shape incorrect"

        for device in devices:
            with torch.no_grad():
                output_device = model.to(device)(x.to(device))
            assert output_device.device.type == device
            # GPU FFT noise must not flip the DC/Nyquist phase (a flip moves
            # outputs by ~1e-2; float32 GPU arithmetic, by ~1e-5).
            torch.testing.assert_close(output_device.cpu(), output, rtol=0, atol=5e-4)
            model.to("cpu")


@pytest.mark.parametrize("patch_size", [40, 33])
def test_luna_phase_ignores_fft_noise_on_real_bins(patch_size, monkeypatch):
    """Sign noise in the DC/Nyquist imaginary part must not flip the phase.

    CUDA and MPS FFTs leave such noise; CPU gives an exact +0. This injects
    the noise on CPU, so CI checks the fix without a GPU.
    """
    torch.manual_seed(0)
    embedder = luna_module._FrequencyFeatureEmbedder(
        patch_size=patch_size, embed_dim=16
    ).eval()
    x = torch.randn(2, 3, 4 * patch_size)
    x[0, 0, :patch_size] = -1.0  # a negative DC bin, phase pi
    with torch.no_grad():
        expected = embedder(x)

    real_rfft = luna_module.fft.rfft

    def noisy_rfft(tensor, dim=-1):
        freq = real_rfft(tensor, dim=dim)
        noise = torch.zeros_like(freq.imag)
        noise[..., 0] = -1e-7
        if patch_size % 2 == 0:
            noise[..., -1] = -1e-7
        return torch.complex(freq.real, freq.imag + noise)

    monkeypatch.setattr(luna_module.fft, "rfft", noisy_rfft)
    with torch.no_grad():
        torch.testing.assert_close(embedder(x), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
@pytest.mark.parametrize("patch_size, dtype", [(12, torch.float32), (11, torch.float16)])
def test_luna_mps_phase_and_input_gradient(patch_size, dtype):
    generator = torch.Generator().manual_seed(12)
    signal = torch.randn(1, 2, patch_size, generator=generator).to(dtype)
    signal[:, 0] = 0  # A silent channel must also have a finite gradient.
    cpu_x = signal.requires_grad_()
    mps_x = signal.detach().to("mps").requires_grad_()

    spectrum = torch.fft.rfft(cpu_x.float())
    expected = torch.angle(spectrum).to(dtype)
    embedder = luna_module._FrequencyFeatureEmbedder(patch_size, 1)
    embedder.frequency_to_embed = torch.nn.Identity()
    features = embedder.to("mps")(mps_x)
    phase = features[..., expected.shape[-1] :]

    torch.testing.assert_close(phase.cpu(), expected)
    (expected_grad,) = torch.autograd.grad(expected.sum(), cpu_x)
    (actual_grad,) = torch.autograd.grad(phase.sum(), mps_x)
    torch.testing.assert_close(actual_grad.cpu(), expected_grad)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="requires Apple MPS"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "n_times", [81, 120], ids=["padded_by_luna", "padded_before_luna"]
)
def test_luna_impulse_patch_has_real_spectrum(device, n_times):
    # The last 40-sample patch holds one sample, an impulse at t=0 of the patch:
    # LUNA's own pad policy (81 samples) and padding added before it (120) agree.
    model = LUNA(
        n_chans=3,
        n_times=n_times,
        n_outputs=2,
        patch_size=40,
        embed_dim=16,
        num_queries=2,
        depth=1,
        num_heads=2,
    ).to(device).eval()
    signal = torch.randn(1, 3, n_times, device=device)
    signal[0, :, 80:] = 0
    signal[0, :, 80] = torch.tensor([-2.0, 2.0, 0.0], device=device)
    signal.requires_grad_()
    captured = []
    model.freq_embed.frequency_to_embed.register_forward_pre_hook(
        lambda module, args: captured.append(args[0])
    )
    model(signal, pos=torch.ones(1, 3, 3, device=device))

    magnitude, phase = captured[0][0, :, -1].chunk(2, dim=-1)
    expected = torch.tensor([torch.pi, 0, 0], device=device)[:, None]
    torch.testing.assert_close(phase, expected.expand_as(phase))
    torch.testing.assert_close(magnitude, signal[0, :, 80:81].abs().expand_as(magnitude))
    if n_times == 81:  # padded by LUNA: its zeros are no inputs, so the phase is constant
        (gradient,) = torch.autograd.grad(phase.sum(), signal)
        torch.testing.assert_close(gradient, torch.zeros_like(signal))


def test_luna_variants_different_channel_counts(luna_base_config):
    """Test LUNA handles different channel counts (the variants differ only in
    width and depth; test_luna_variants_output_consistency forwards each)."""
    for n_chans in [1, 4, 8, 16, 32, 64]:
        luna_base_config["n_chans"] = n_chans
        model = LUNA(**luna_base_config)
        model.eval()

        x = torch.randn(2, n_chans, 1000)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 2)


def test_luna_default_locations_without_n_chans():
    """The channel count may first be known at forward, and the default
    locations add no key to the state dict, so checkpoints still load."""
    model = LUNA(n_outputs=2, n_times=80, patch_size=20).eval()
    assert not any("channel_locations" in key for key in model.state_dict())
    with torch.no_grad():
        assert model(torch.randn(2, 5, 80)).shape == (2, 2)


def test_luna_matches_explicit_locations_when_channel_count_changes():
    positions = torch.tensor([[0.1, 0.2, 0.3], [-0.1, 0.3, 0.4], [0.0, -0.2, 0.2]])
    chs = [{"ch_name": str(i), "loc": row.numpy()} for i, row in enumerate(positions)]
    model = LUNA(chs_info=chs, n_outputs=2, n_times=80, patch_size=20, depth=1).eval()
    fallback = torch.zeros(4, 3)
    fallback[:, 0] = torch.linspace(-1, 1, 4)
    for expected in (positions[:2], fallback):
        x = torch.randn(2, len(expected), 80)
        explicit = expected.expand(len(x), -1, -1)
        with torch.no_grad():
            torch.testing.assert_close(model(x), model(x, pos=explicit))


@pytest.mark.parametrize("assign", [False, True], ids=["to_empty", "assign"])
@pytest.mark.parametrize("measured", [False, True], ids=["fallback", "measured"])
def test_luna_materializes_default_positions_from_checkpoint(assign, measured):
    chs = None
    if measured:
        chs = [{"ch_name": str(i), "loc": [i + 0.1, 0.3, -0.2]} for i in range(3)]
    kwargs = dict(
        n_chans=3, chs_info=chs, n_outputs=2, n_times=80, patch_size=20, depth=1
    )
    reference = LUNA(**kwargs).eval()
    with torch.device("meta"):
        restored = LUNA(**kwargs).eval()
    if not assign:
        restored.to_empty(device="cpu")
        # Make reads from uninitialized floating buffers deterministic.
        for buffer in restored.buffers():
            if buffer.is_floating_point():
                buffer.fill_(float("nan"))
    restored.load_state_dict(reference.state_dict(), strict=True, assign=assign)
    x = torch.randn(2, 3, 80)
    with torch.no_grad():
        torch.testing.assert_close(restored(x), reference(x))


def test_luna_loads_full_model_with_legacy_location_cache(tmp_path):
    model = LUNA(n_chans=3, n_outputs=2, n_times=80, patch_size=20, depth=1).eval()
    x = torch.randn(2, 3, 80)
    with torch.no_grad():
        expected = model(x)
    model._channel_location_cache = {3: model._default_channel_locations}
    del model._default_channel_locations
    model._load_state_dict_post_hooks.clear()
    checkpoint = tmp_path / "luna.pt"
    torch.save(model, checkpoint)
    restored = torch.load(checkpoint, weights_only=False)  # nosec B614 - own file
    with torch.no_grad():
        torch.testing.assert_close(restored(x), expected)


def test_luna_variants_output_consistency(
    luna_base_config, luna_large_config, luna_huge_config
):
    """Test that all LUNA variants produce consistent output shapes."""
    configs = [luna_base_config, luna_large_config, luna_huge_config]
    test_input = torch.randn(2, 22, 1000)

    for config in configs:
        model = LUNA(**config)
        model.eval()

        with torch.no_grad():
            output = model(test_input)

        assert output.shape == (2, 2), f"Output shape mismatch for config {config}"


# ==============================================================================
# Tests for Pretrained Models
# ==============================================================================


@pytest.mark.network
@pytest.mark.huggingface
def test_luna_base_pretrained_loads(luna_base_pretrained_model):
    """Test that LUNA base pretrained model loads successfully from HuggingFace."""
    assert luna_base_pretrained_model is not None
    assert isinstance(luna_base_pretrained_model, LUNA)


@pytest.mark.network
@pytest.mark.huggingface
def test_luna_base_pretrained_forward_pass(luna_base_pretrained_model):
    """Test pretrained base model forward pass."""
    model = luna_base_pretrained_model
    model.eval()

    x = torch.randn(2, 22, 1000)
    with torch.no_grad():
        output = model(x)

    assert output.shape == (2, 2)


@pytest.mark.network
@pytest.mark.huggingface
def test_luna_base_pretrained_parameter_count(luna_base_pretrained_model):
    """Test pretrained base model has expected parameter count."""
    total_params = sum(p.numel() for p in luna_base_pretrained_model.parameters())
    # Base should have roughly 7M parameters
    assert 5_000_000 < total_params < 10_000_000


@pytest.mark.network
@pytest.mark.huggingface
def test_luna_base_pretrained_different_batch_sizes(luna_base_pretrained_model):
    """Test pretrained base model with different batch sizes."""
    model = luna_base_pretrained_model
    model.eval()

    for batch_size in [1, 2, 4, 8]:
        x = torch.randn(batch_size, 22, 1000)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (batch_size, 2)


@pytest.mark.network
@pytest.mark.huggingface
def test_luna_base_pretrained_caching(luna_base_pretrained_model):
    """Test that pretrained model weights are cached in mne_data."""

    # Check that cache directory exists and has files
    mne_data_dir = mne.get_config("MNE_DATA")
    if mne_data_dir is None:
        mne_data_dir = str(Path.home() / "mne_data")
    cache_dir = Path(mne_data_dir) / "luna_pretrained"

    if cache_dir.exists():
        # Check that model files were downloaded
        cache_files = list(cache_dir.rglob("*"))
        assert len(cache_files) > 0, "Cache directory should contain downloaded files"


# ==============================================================================
# Tests for REVE Model
# ==============================================================================

# Check if HF token for REVE is available
HF_TOKEN_REVE_MISSING = (
    os.getenv("HF_TOKEN_REVE") is None or os.getenv("HF_TOKEN_REVE") == ""
)

# REVE test constants
REVE_BATCH_SIZE = 2
REVE_N_CHANS = 32
REVE_N_TIMES = 1000
REVE_N_OUTPUTS = 10
REVE_MODEL_ID = "brain-bzh/reve-base"
REVE_POSITIONS_ID = "brain-bzh/reve-positions"


def _get_reve_cache_dir():
    """Get cache directory for REVE pretrained models."""
    mne_data_dir = mne.get_config("MNE_DATA")
    if mne_data_dir is None:
        mne_data_dir = str(Path.home() / "mne_data")
    return str(Path(mne_data_dir) / "reve_pretrained")


@pytest.mark.network
@pytest.mark.huggingface
def test_reve_positions_match():
    """The bank has the released names, in the release's order, at its positions."""
    with open(
        hf_hub_download(
            REVE_POSITIONS_ID,
            "positions.json",
            revision="befa5b57a455b77cf302daf610c2e9ed8140bace",
        )
    ) as f:
        released = json.load(f)
    bank = RevePositionBank()
    assert bank.get_all_positions() == list(released)
    np.testing.assert_allclose(
        bank.embedding.numpy(), np.array(list(released.values())), rtol=0, atol=2e-8
    )


@pytest.mark.skipif(HF_TOKEN_REVE_MISSING, reason="HF token for REVE is missing")
@pytest.mark.network
@pytest.mark.huggingface
def test_reve_model_outputs_match():
    """Test that the outputs from both implementations match."""
    try:
        from transformers import AutoModel
    except ImportError:
        pytest.skip("transformers not installed")

    try:
        import flash_attn  # noqa: F401
    except ImportError:
        pytest.skip("flash_attn not installed - outputs differ without it")

    cache_dir = _get_reve_cache_dir()

    # Load HuggingFace models
    pos_bank_hf = AutoModel.from_pretrained(
        REVE_POSITIONS_ID,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    model_hf = AutoModel.from_pretrained(
        REVE_MODEL_ID,
        cache_dir=cache_dir,
        trust_remote_code=True,
        token=os.getenv("HF_TOKEN_REVE"),
    )

    # Load Braindecode model
    model_bd = REVE.from_pretrained(
        REVE_MODEL_ID,
        cache_dir=cache_dir,
        n_times=REVE_N_TIMES,
        n_chans=REVE_N_CHANS,
        n_outputs=REVE_N_OUTPUTS,
        token=os.getenv("HF_TOKEN_REVE"),
    )

    ch_list = [f"E{i + 1}" for i in range(REVE_N_CHANS)]

    torch.manual_seed(42)
    eeg_input = torch.randn(REVE_BATCH_SIZE, REVE_N_CHANS, REVE_N_TIMES)

    pos_hf = pos_bank_hf(ch_list)
    pos_hf = pos_hf.unsqueeze(0).repeat(REVE_BATCH_SIZE, 1, 1)

    pos_bd = model_bd.get_positions(ch_list)
    pos_bd = pos_bd.unsqueeze(0).repeat(REVE_BATCH_SIZE, 1, 1)

    assert torch.allclose(pos_hf, pos_bd)

    # return_output is True to bypass the last layer
    output_bd = model_bd(eeg_input, pos_bd, return_output=True)[-1]
    output_hf = model_hf(eeg_input, pos_hf, return_output=True)[-1]

    assert torch.allclose(output_hf, output_bd)


# ==============================================================================
# Offline robustness of the REVE position bank (no network required)
# ==============================================================================


def test_reve_position_bank_has_the_released_names_and_positions():
    """543 names in the release's order, with coordinates copied from the release."""
    bank = _reve_position_bank()
    names = list(bank)
    assert len(names) == 543
    assert names[:6] == ["A1", "A2", "C3", "C4", "CZ", "F3"]
    assert names[-4:] == [f"biosemi128_D{i}" for i in (29, 30, 31, 32)]
    released = {  # metres, from brain-bzh/reve-positions
        "Cz": [0.0004008999967481941, -0.009166999720036983, 0.10024400055408478],
        "E129": [0.0004008999967481941, -0.009166999720036983, 0.10024400055408478],
        "biosemi128_A1": [0.0, 0.0, 0.0949999988079071],
        "CZ": [0.0004008999967481941, -0.009166999720036983, 0.10024400055408478],
    }
    for name, xyz in released.items():
        np.testing.assert_allclose(bank[name], xyz, rtol=0, atol=1e-7)


def test_reve_position_bank_lookup_is_exact_then_ignores_case():
    bank = RevePositionBank()
    assert bank.mapping[bank.position_names[0]] == 0  # exact names, as in 2.0.0
    pos = bank(["Cz", "CZ", "cz", "AFz", "afz"])
    torch.testing.assert_close(pos[0], pos[2])
    torch.testing.assert_close(pos[3], pos[4])
    with pytest.raises(ValueError, match="X1"):
        bank(["X1"])
    with pytest.warns(FutureWarning, match="no longer downloads"):
        RevePositionBank(url="https://example.invalid/positions.json", timeout=1)


@pytest.mark.network
@pytest.mark.huggingface
@pytest.mark.parametrize(
    "repo, revision, extra",
    [
        ("brain-bzh/reve-positions", "befa5b57a455b77cf302daf610c2e9ed8140bace", {}),
        ("MannasAI/pratibha-2", "863edc940d82a02744776a7820641bf1bc32310b", None),
    ],
    ids=["REVE", "Pratibha2"],
)
def test_reve_position_bank_matches_the_release(repo, revision, extra):
    from braindecode.models.pratibha2 import _EXTRA_POSITIONS

    with open(hf_hub_download(repo, "positions.json", revision=revision)) as f:
        released = json.load(f)
    bank = {**_reve_position_bank(), **(_EXTRA_POSITIONS if extra is None else extra)}
    pos, kept = resolve_channel_positions([{"ch_name": n} for n in released], bank)
    assert len(kept) == len(released)
    np.testing.assert_allclose(pos, np.array(list(released.values())), atol=1e-7)


def test_reve_fourier_emb_4d_computes_in_float32():
    """Intel Gaudi (HPU) autocast feeds sin/cos bf16 position x frequency products.

    CPU autocast leaves elementwise ``mul`` alone, so bf16 positions reproduce it.
    ``_embed`` is the unguarded computation.
    """
    torch.manual_seed(0)
    electrodes = torch.randn(2, 16, 3)
    positions = FourierEmb4D.add_time_patch(
        electrodes / electrodes.norm(dim=-1, keepdim=True), 3
    )
    module = FourierEmb4D(dimension=64, freqs=4)
    reference = module._embed(positions)
    assert torch.equal(module(positions), reference)

    def rel_error(out):
        return ((out.float() - reference).norm() / reference.norm()).item()

    bf16 = positions.to(torch.bfloat16)
    out = module(bf16)
    assert out.dtype == torch.bfloat16
    assert rel_error(out) < 0.01 < 0.02 < rel_error(module._embed(bf16))


def test_reve_drop_channel_index_follows_device_without_saving_state():
    chs = [{"ch_name": "Cz"}, {"ch_name": "NOT_A_CH"}, {"ch_name": "F3"}]
    with pytest.warns(UserWarning, match="NOT_A_CH"):
        model = REVE(
            n_outputs=2,
            chs_info=chs,
            n_times=400,
            embed_dim=32,
            depth=1,
            heads=2,
            head_dim=16,
            on_missing="drop",
        ).eval()
    assert "channel_index" not in model.state_dict()
    assert model.channel_index is not None
    model.to("meta")
    assert model.channel_index.is_meta
    out = model(torch.empty(1, 3, 400, device="meta"))
    assert out.is_meta and out.shape == (1, 2)


def _masker_pos(montage):
    """Bank positions of the 19 10-20 electrodes or of EGI HydroCel-129."""
    egi = [f"E{i}" for i in range(1, 129)] + ["Cz"]
    return RevePositionBank()(_TEN_TWENTY if montage == "10-20" else egi).numpy()


@pytest.mark.parametrize(
    "montage, kwargs, sha256",
    [
        ("10-20", {}, "8083a2d66a026ae0f08d8b2a5b8b63553219b41132fb3d08cb7b7c2fdbc5b8d7"),
        ("egi", {}, "3be4e70758acee8b4386bac1a277e549e17bfae96a9101975236c252f533700e"),
        (
            "egi",
            dict(n_patches=7, mask_ratio=0.4, radius=0.05, block_patches=2, dropout_ratio=0.2, dropout_radius=0.05),
            "bc070bb6d0570bc77f38b50ea1a8c27ccdecc46607a63aeeb5b76765b9cb2a1e",
        ),
    ],
)
def test_reve_block_masks_match_reve_eeg(montage, kwargs, sha256):
    """sha256 of the sorted hidden tokens of reve_eeg 06a7059's create_block_masks
    with the fixes of the docstring, after np.random.seed(0), at these positions
    (the port gave the reference's tokens for seeds 0 to 299, 0 to 99 for the
    third row)."""
    kwargs = dict(n_patches=11) | kwargs
    masked, _ = reve_block_masks(_masker_pos(montage), rng=np.random.RandomState(0), **kwargs)
    assert hashlib.sha256(masked.numpy().astype("<i8").tobytes()).hexdigest() == sha256


@pytest.mark.parametrize("montage, n_hidden", [("10-20", 110), ("egi", 770)])
def test_reve_block_masks_hide_blocks_and_dropped_channels(montage, n_hidden):
    pos = _masker_pos(montage)
    n_chans = len(pos)
    quota = int(0.55 * n_chans)

    def grid(**kwargs):  # (channel, patch) hidden tokens, and the indices
        masked, unmasked = reve_block_masks(pos, n_patches=11, **kwargs)
        hidden = np.zeros(n_chans * 11, dtype=bool)
        hidden[masked.numpy()] = True
        return hidden.reshape(n_chans, 11), masked, unmasked

    for seed in range(5):
        hidden, masked, unmasked = grid(rng=np.random.default_rng(seed))
        assert torch.equal(masked, grid(rng=np.random.default_rng(seed))[1])
        assert len(masked) == n_hidden
        tokens = torch.cat([masked, unmasked]).sort().values
        assert torch.equal(tokens, torch.arange(n_chans * 11))
        assert (hidden.sum(0) == quota).all()
        for t in (0, 3, 6):  # three-patch blocks, then patches 9 and 10 alone
            assert (hidden[:, t : t + 3] == hidden[:, [t]]).all()
        assert hidden.all(1).sum() >= int(0.1 * n_chans)  # the dropped channels
        # Dropping as many channels as a patch hides hides them in every patch.
        hidden, _, _ = grid(dropout_ratio=0.55, rng=np.random.default_rng(seed))
        assert hidden.all(1).sum() == quota


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(n_patches=0), "n_patches"),
        (dict(block_patches=0), "block_patches"),
        (dict(mask_ratio=0), "mask_ratio"),
        (dict(mask_ratio=1), "mask_ratio"),
        (dict(mask_ratio=0.05, dropout_ratio=0), "mask_ratio"),  # no channel of 19
        (dict(dropout_ratio=-0.1), "dropout_ratio"),
        (dict(dropout_ratio=0.6), "dropout_ratio"),
        (dict(radius=-0.01), "radius"),
        (dict(dropout_radius=-0.01), "dropout_radius"),
        (dict(pos=np.zeros((19, 2))), "pos"),
        (dict(pos=np.full((19, 3), np.nan)), "pos"),
    ],
)
def test_reve_block_masks_reject_invalid_values(kwargs, match):
    kwargs = dict(pos=_masker_pos("10-20"), n_patches=11) | kwargs
    with pytest.raises(ValueError, match=match):
        reve_block_masks(**kwargs)


def _reve_encoder(**kwargs):
    kwargs = dict(n_chans=5, n_times=560, sfreq=200, depth=2) | kwargs
    return REVE(n_outputs=None, embed_dim=32, heads=2, head_dim=16, **kwargs)


def _reve_mae(encoder=None, **kwargs):
    """A small ReveMAE; with fill, the weights of the reve_eeg MAE behind the
    expected losses: every parameter, in name order, N(0, 1/16) from seed 0."""
    kwargs = dict(decoder_depth=1, decoder_heads=2, decoder_head_dim=16) | kwargs
    mae = ReveMAE(_reve_encoder() if encoder is None else encoder, **kwargs)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _, p in sorted(mae.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=g) / 4)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 5, 560, generator=g)  # 3 patches: 15 tokens
    pos = torch.rand(2, 5, 3, generator=g) / 10
    perm = torch.stack([torch.randperm(15, generator=g) for _ in range(2)])
    return mae, (x, pos, perm[:, :8], perm[:, 8:])


@pytest.mark.parametrize(
    "kwargs, eval_loss, train_loss, grad_norm",
    [
        ({}, 0.9696584343910217, 1.4082086086273193, 0.5546115636825562),
        (
            dict(decoder_embed_dim=16, secondary_loss_weight=0),
            0.9536175727844238,
            0.9536175727844238,
            0.3370002210140228,
        ),
    ],
)
def test_reve_mae_loss_matches_reve_eeg(kwargs, eval_loss, train_loss, grad_norm):
    """reve_eeg 06a7059's MAE (noise_ratio 0; token_avg with token_avg_lambda 0.1,
    or token_avg=False with a 16-wide decoder) loaded with strict=True into the
    same ReveMAE, same inputs: the train loss and gradient norm equal, the eval
    losses equal or 6e-8 off."""
    mae, inputs = _reve_mae(position_noise=0.0, **kwargs)
    assert mae.eval()(*inputs).item() == pytest.approx(eval_loss, abs=1e-6)
    loss = mae.train()(*inputs)
    loss.backward()
    grads = [p.grad.flatten() for _, p in sorted(mae.named_parameters())]
    assert loss.item() == pytest.approx(train_loss, abs=1e-6)
    assert torch.cat(grads).norm().item() == pytest.approx(grad_norm, abs=1e-6)
    if not kwargs:  # two tokens in neither mask: zero decoder input, as reve_eeg
        x, pos, masked, unmasked = inputs
        loss = mae.eval()(x, pos, masked, unmasked[:, :5]).item()
        assert loss == pytest.approx(0.9709963798522949, abs=1e-6)


def test_reve_mae_jitters_positions_in_training_only():
    """position_noise * randn(n_chans, 3), one draw shared by the batch."""
    mae, (x, pos, masked, unmasked) = _reve_mae(position_noise=0.05, secondary_loss_weight=0)
    torch.manual_seed(0)
    jittered = pos + 0.05 * torch.randn(5, 3)
    expected = mae.eval()(x, jittered, masked, unmasked)
    torch.manual_seed(0)
    assert torch.equal(mae.train()(x, pos, masked, unmasked), expected)
    assert not torch.equal(mae.eval()(x, pos, masked, unmasked), expected)


def test_reve_mae_pads_as_the_encoder():
    """600 samples padded to 4 patches (740 samples), as REVE.forward pads."""
    mae, (_, pos, _, _) = _reve_mae(_reve_encoder(n_times=600, on_non_divisible="pad"))
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 5, 600, generator=g)
    perm = torch.randperm(20, generator=g)[None]
    masked, unmasked = perm[:, :11], perm[:, 11:]
    loss = mae.eval()(x, pos[:1], masked, unmasked)
    padded = F.pad(x, (0, 140))
    assert torch.equal(loss, mae(padded, pos[:1], masked, unmasked))


def test_reve_mae_trains_every_parameter_and_exports_the_encoder(tmp_path):
    mae, inputs = _reve_mae()
    mae.train()(*inputs).backward()
    for name, p in mae.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    torch.optim.SGD(mae.parameters(), lr=0.1).step()
    mae.encoder.save_pretrained(tmp_path)
    loaded = REVE.from_pretrained(tmp_path)
    assert loaded.state_dict().keys() == mae.encoder.state_dict().keys()
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, mae.encoder.state_dict()[key]), key


def test_reve_mae_builds_the_configured_widths_and_initialization():
    torch.manual_seed(0)
    kwargs = dict(decoder_mlp_dim_ratio=1.5, secondary_mlp_ratio=2, init_std=0.01, init_cutoff_factor=2.0)
    mae = ReveMAE(_reve_encoder(), decoder_depth=1, decoder_heads=2, decoder_head_dim=16, **kwargs)
    assert mae.decoder.layers[0][1].net[3].in_features == 48  # int(32 * 1.5)
    assert mae.cls_to_pixels[0].out_features == 64  # 2 * 32
    narrow = ReveMAE(_reve_encoder(), decoder_embed_dim=16, secondary_loss_weight=0)
    assert narrow.enc_to_dec.out_features == narrow.pos_enc_to_dec.out_features == 16
    assert not hasattr(narrow, "cls_to_pixels")

    def initialized(model):  # what the truncated normal draws
        transformers = (model.encoder.transformer, model.decoder)
        linears = [m.weight for t in transformers for m in t.modules() if isinstance(m, nn.Linear)]
        return [*linears, model.mask_token, model.cls_query_token]

    # Drawn (none left at 0), within init_cutoff_factor * init_std = 0.02.
    for weight in initialized(mae):
        assert weight.abs().min() > 0 and weight.abs().max() <= 0.02
    # With a far cutoff the values follow init_std: none beyond 10 std (seeded).
    small = dict(decoder_depth=1, decoder_heads=2, decoder_head_dim=16)
    far = ReveMAE(_reve_encoder(), init_std=0.001, init_cutoff_factor=100.0, **small)
    for weight in initialized(far):
        assert weight.abs().max() <= 0.01


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(decoder_embed_dim=0, secondary_loss_weight=0),
        dict(decoder_depth=0),
        dict(decoder_heads=0),
        dict(decoder_head_dim=0),
        dict(decoder_mlp_dim_ratio=0),
        dict(secondary_mlp_ratio=0),
        dict(init_std=0),
        dict(init_cutoff_factor=0),
        dict(secondary_loss_weight=-0.1),
        dict(position_noise=-0.1),
        dict(decoder_embed_dim=16),  # the secondary loss needs the encoder's width
    ],
)
def test_reve_mae_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        ReveMAE(_reve_encoder(depth=1), **kwargs)


@pytest.mark.parametrize("kwargs", [dict(n_outputs=2), dict(n_outputs=None, attention_pooling=True)])
def test_reve_mae_rejects_an_encoder_with_a_head_or_pooling(kwargs):
    encoder = REVE(n_chans=5, n_times=560, embed_dim=32, depth=1, heads=2, head_dim=16, **kwargs)
    with pytest.raises(ValueError, match="n_outputs=None and attention_pooling=False"):
        ReveMAE(encoder)


# ==============================================================================
# Tests for CBraMod Model
# ==============================================================================


@pytest.mark.network
@pytest.mark.huggingface
def test_cbramod_load_weights():
    model = CBraMod()  # headless: n_outputs=None
    state_dict = torch.hub.load_state_dict_from_url(
        "https://huggingface.co/braindecode/cbramod-pretrained/resolve/main/pytorch_model.bin",
        map_location="cpu",
    )
    load_result = model.load_state_dict(state_dict)
    assert not load_result.missing_keys
    assert not load_result.unexpected_keys


# ==============================================================================
# Tests for CodeBrain Model
# ==============================================================================


def test_codebrain_pretrain_mode():
    model = CodeBrain(n_chans=19, n_outputs=2, n_times=6000, pretrain_mode=True)
    x = torch.randn(2, 19, 6000)
    x_t, x_f = model(x)
    # seq_len = 6000 // 200 = 30, output shape: (batch, n_chans, seq_len, codebook_size)
    assert x_t.shape == (2, 19, 30, 4096)
    assert x_f.shape == (2, 19, 30, 4096)


def test_codebrain_mask_with_non_default_patch_size():
    # patch_size=128 gives emb_dim=150, so mask_encoding must follow patch_size.
    model = CodeBrain(
        n_chans=4,
        n_outputs=2,
        n_times=512,
        patch_size=128,
        num_res_layers=1,
        s4_lmax=16,
        pretrain_mode=True,
    )
    x = torch.randn(2, 4, 512)
    mask = torch.zeros(2, 4, 4, dtype=torch.long)
    mask[0, 1, 2] = 1
    x_t, x_f = model(x, mask=mask)
    assert x_t.shape == (1, 4096)
    assert x_f.shape == (1, 4096)


def test_codebrain_return_features():
    model = CodeBrain(n_chans=19, n_outputs=2, n_times=6000)
    x = torch.randn(2, 19, 6000)
    out = model(x, return_features=True)
    assert isinstance(out, dict)
    assert "features" in out
    assert "cls_token" in out
    # features shape: (batch, n_chans, seq_len, out_channels)
    assert out["features"].shape == (2, 19, 30, 200)
    assert out["cls_token"] is None


def test_codebrain_residual_group_skip_sum_equivalence_fp64():
    # On HPU lazy mode _ResidualGroup aggregates the block skips with one
    # n-ary torch.stack(skips).sum(0) (Gaudi's lazy graph compiler fails on
    # the sequential sum's backward); elsewhere it keeps the sequential sum.
    # The two forms must agree within fp64 rounding, outputs and grads.
    from braindecode.models.codebrain import _ResidualGroup

    torch.manual_seed(0)
    group = _ResidualGroup(
        8, 8, 4, s4_lmax=64, s4_d_state=8, s4_dropout=0.0,
        s4_bidirectional=True, s4_layernorm=False,
    ).double()
    x = torch.randn(2, 8, 32, dtype=torch.float64, requires_grad=True)
    out_seq = group(x)
    loss_seq = out_seq.square().mean()
    # allow_unused: e.g. SGConv layernorm weights when s4_layernorm=False.
    grads_seq = torch.autograd.grad(
        loss_seq, list(group.parameters()) + [x], allow_unused=True
    )
    # Reference: same blocks, n-ary stack-sum aggregation (the HPU formula).
    x2 = x.detach().clone().requires_grad_(True)
    h, noise, skips = x2, x2, []
    for block in group.residual_blocks:
        h, skip_n = block((h, noise))
        skips.append(skip_n)
    out_stack = torch.stack(skips, dim=0).sum(dim=0) * (1.0 / 4) ** 0.5
    loss_stack = out_stack.square().mean()
    grads_stack = torch.autograd.grad(
        loss_stack, list(group.parameters()) + [x2], allow_unused=True
    )
    scale = out_seq.detach().abs().max()
    assert ((out_seq - out_stack).abs().max() / scale) < 1e-12
    for g_seq, g_stack in zip(grads_seq, grads_stack):
        assert (g_seq is None) == (g_stack is None)
        if g_seq is None:
            continue
        denom = max(g_seq.detach().abs().max().item(), 1e-300)
        assert ((g_seq - g_stack).abs().max().item() / denom) < 1e-10


def test_codebrain_trains_after_inference_mode():
    # The lazily initialised kernel norm must not become an inference tensor.
    model = CodeBrain(n_chans=2, n_outputs=2, n_times=400).eval()
    x = torch.randn(2, 2, 400)
    with torch.inference_mode():
        model(x)
    model.train()
    model(x).sum().backward()
    assert all(not b.is_inference() for b in model.buffers())


def test_codebrain_one_wide_attention_train_equals_multihead_attention():
    # The CPU one-wide window path vs nn.MultiheadAttention with its mask, in
    # training (dropout 0.5): same output, gradients and RNG stream.
    class _NotOne(int):  # == 1 is False, so the block takes the masked path
        def __eq__(self, other):
            return False

        __hash__ = int.__hash__

    model = CodeBrain(n_chans=2, n_outputs=2, n_times=400, drop_prob=0.5).train()
    ref = copy.deepcopy(model)
    for block in ref.residual_layer.residual_blocks:
        block.swa_window_size = _NotOne(1)
    x = torch.randn(3, 2, 400)
    outs = []
    for m in (model, ref):
        torch.manual_seed(0)
        out = m(x)
        out.square().sum().backward()
        grads = {n: p.grad for n, p in m.named_parameters() if p.grad is not None}
        outs.append((out, torch.get_rng_state(), grads))
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])
    assert outs[0][2].keys() == outs[1][2].keys()
    assert all(torch.equal(g, outs[1][2][n]) for n, g in outs[0][2].items())


# ==============================================================================
# Tests for SleepFM and SleepFMStager: masks and the release's two-stage
# pipeline (shapes, features and compilation are in the shared suites)
# ==============================================================================


def _small(cls, **kwargs):
    """Reduced model: 20 patches of 64 samples; stager chunks of 8, 8 and 4."""
    config = dict(n_chans=3, n_times=1280, n_outputs=5, sfreq=128.0, patch_size=64)
    config |= dict(embed_dim=16, drop_prob=0.0, max_seq_length=32)
    if cls is SleepFM:
        config |= dict(num_heads=4, num_layers=1, pooling_heads=4)
    else:
        config |= dict(channel_modalities=["A", "A", "B"], encoder_chunk_patches=8)
        config |= dict(encoder_num_heads=4, encoder_num_layers=1)
        config |= dict(encoder_pooling_heads=4, staging_pooling_heads=4)
    return cls(**(config | kwargs))


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize(
    "cls,masked",
    [(SleepFM, "channel"), (SleepFMStager, "channel"), (SleepFMStager, "patch")],
)
def test_sleepfm_masked_input_is_ignored(cls, masked, training):
    """Masked channels or patches reach neither the output nor BatchNorm."""
    model = _small(cls).train(training)
    x = torch.randn(2, 3, 1280)
    corrupted = x.clone()
    if masked == "channel":
        missing = torch.tensor([[False, False, True], [False, True, False]])
        corrupted[missing] = 1e3
        kwargs = {"ch_mask": ~missing}
    else:
        mask = torch.zeros(2, 20, dtype=torch.bool)
        mask[1, 12:] = True  # ends inside a chunk
        corrupted[1, :, 12 * 64 :] = 1e3
        kwargs = {"temporal_mask": mask}
    runs = []
    for signal in (x, corrupted):
        net = copy.deepcopy(model)
        stats = [v for k, v in net.state_dict().items() if "running" in k]
        runs.append((net(signal, **kwargs), stats))
    torch.testing.assert_close(runs[0], runs[1])


def _cpu_bf16_lstm_runs():
    """Whether a one-step ``nn.LSTM`` trains under CPU bfloat16 autocast here.

    Some CPUs have no oneDNN bfloat16 LSTM training kernel (gh-1664).
    """
    lstm = nn.LSTM(2, 2)
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out, _ = lstm(torch.zeros(1, 1, 2))  # (time, batch, features)
        out.float().sum().backward()
    except RuntimeError:
        return False
    return True


_CPU_BF16_LSTM = _cpu_bf16_lstm_runs()


@pytest.mark.parametrize(
    "cls",
    [
        SleepFM,
        pytest.param(
            SleepFMStager,
            marks=pytest.mark.skipif(
                not _CPU_BF16_LSTM, reason="no CPU bfloat16 LSTM training kernel"
            ),
        ),
    ],
)
def test_sleepfm_masked_training_with_autocast(cls):
    model = _small(cls).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    before = model.final_layer.weight.detach().clone()
    x = torch.randn(2, 3, 1280, requires_grad=True)
    # Every sample lacks modality B; no row of that tokenizer call is valid.
    real = torch.tensor([[True, False, False], [True, True, False]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(x, ch_mask=real)
        loss = logits.float().square().mean()
    loss.backward()
    assert torch.isfinite(logits).all()
    assert x.grad[~real].count_nonzero() == 0
    assert x.grad[real].abs().sum() > 0
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert not torch.equal(before, model.final_layer.weight)


def test_sleepfm_scripted_encode_matches_eager_with_ch_mask():
    model = _small(SleepFM).eval()
    x = torch.randn(2, 3, 1280)
    real = torch.tensor([[True, False, True], [True, False, False]])
    with torch.no_grad():
        expected = model.encode(x, ch_mask=real)
        scripted = torch.jit.script(model).encode(x, ch_mask=real)
    torch.testing.assert_close(scripted, expected)


@pytest.mark.parametrize(
    "cls,n_real", [(SleepFM, 1), (SleepFMStager, 2)], ids=["SleepFM", "SleepFMStager"]
)
def test_sleepfm_padded_sample_gives_its_unpadded_output(cls, n_real):
    """A sample padded with masked channels gives the output it gives without them.

    The stager keeps the release's attention over a padded set, so it is
    checked with two real channels, where the release and SleepFM agree.
    """

    def build(n_chans):
        kwargs = {"channel_modalities": ["A"] * n_chans} if cls is SleepFMStager else {}
        return _small(cls, n_chans=n_chans, **kwargs).eval()

    unpadded, padded = build(n_real), build(3)
    padded.load_state_dict(unpadded.state_dict())
    x = torch.randn(2, n_real, 1280)
    x_padded = torch.cat([x, torch.full((2, 3 - n_real, 1280), float("nan"))], dim=1)
    ch_mask = (torch.arange(3) < n_real).expand(2, 3)
    with torch.no_grad():
        torch.testing.assert_close(padded(x_padded, ch_mask=ch_mask), unpadded(x))


@pytest.mark.parametrize("n_valid", [16, 12], ids=["chunk_aligned", "inside_chunk"])
def test_sleepfm_stager_matches_the_two_stage_pipeline(n_valid):
    """Stager = SleepFM.encode per modality and chunk, then the staging head."""
    encoder = _small(SleepFM, max_seq_length=128).eval()
    # The release's pooling: a modality left with one real channel runs the
    # attention (SleepFM alone is padding-invariant, the stager's slots are not).
    encoder.spatial_pooling.pad_invariant = False
    stager = _small(SleepFMStager).eval()
    shared = {
        k: v
        for k, v in encoder.state_dict().items()
        if k in stager.state_dict() and not k.startswith("final_layer.")
    }
    stager.load_state_dict(shared, strict=False)
    x = torch.randn(2, 3, 1280)
    missing = torch.tensor([[False, True, False], [False, False, False]])
    temporal_mask = torch.zeros(2, 20, dtype=torch.bool)
    temporal_mask[1, n_valid:] = True

    def embed(chans):
        out = torch.zeros(2, 20, 16)
        for i, stop in enumerate((20, n_valid)):
            for start in range(0, stop, 8):
                end = min(start + 8, stop)
                signal = x[i : i + 1, chans, start * 64 : end * 64]
                out[i, start:end] = encoder.encode(
                    signal, ch_mask=~missing[i : i + 1, chans]
                )[1][0]
        return out

    with torch.no_grad():
        embeddings = torch.stack(
            [embed([0, 1]), embed([2])] + [torch.zeros(2, 20, 16)] * 2, 1
        )
        modality_mask = torch.tensor([[False, False, True, True]] * 2)
        features = stager.staging_head(embeddings, modality_mask, temporal_mask)
        expected = stager.final_layer(features).transpose(1, 2)
        output = stager(x, ch_mask=~missing, temporal_mask=temporal_mask)
        permuted = _small(SleepFMStager, channel_modalities=["B", "A", "A"]).eval()
        permuted.load_state_dict(stager.state_dict())
        torch.testing.assert_close(permuted(x[:, [2, 0, 1]]), stager(x))

    assert output.shape == (2, 5, 20)
    torch.testing.assert_close(output[0], expected[0])
    torch.testing.assert_close(output[1, :, :n_valid], expected[1, :, :n_valid])


@pytest.mark.skipif(not HAS_SAFETENSORS, reason="safetensors is required")
def test_sleepfm_stager_completes_a_head_only_checkpoint(tmp_path):
    """Older stager mirror revisions hold the tokenizer and head only."""
    from safetensors.torch import save_file

    stager, encoder = _small(SleepFMStager), _small(SleepFM, max_seq_length=128)
    stager.save_pretrained(tmp_path / "stager")
    encoder.save_pretrained(tmp_path / "encoder")
    head = ("patch_embedding.", "staging_head.", "final_layer.")
    head_only = {k: v for k, v in stager.state_dict().items() if k.startswith(head)}
    save_file(head_only, tmp_path / "stager" / "model.safetensors")

    loaded = SleepFMStager.from_pretrained(
        tmp_path / "stager", encoder_model_name_or_path=tmp_path / "encoder"
    )
    expected = encoder.state_dict() | head_only
    for key, value in loaded.state_dict().items():
        torch.testing.assert_close(value, expected[key], msg=key)


def test_sleepfm_stager_loads_a_v2_state_dict():
    """A state dict saved by braindecode 2.0.0 loads with strict=True.

    The file lists the keys and shapes of the reduced stager that 2.0.0 saved
    (``_small(SleepFMStager)``); strict loading checks nothing else.
    """
    layout = Path(__file__).parent / "data" / "sleepfm_stager_v2.0.0.txt"
    state = {}
    for line in layout.read_text().splitlines():
        key, shape = line.split(" ", 1)
        state[key] = torch.zeros(json.loads(shape))
    _small(SleepFMStager).load_state_dict(state)


@pytest.mark.network
@pytest.mark.huggingface
def test_sleepfm_pretrained_loads():
    kwargs = dict(n_chans=3, n_times=1280, n_outputs=5, sfreq=128.0)
    encoder = SleepFM.from_pretrained(**kwargs)
    kwargs["channel_modalities"] = ["BAS", "BAS", "EKG"]
    stager, reference = SleepFMStager.from_pretrained(**kwargs), SleepFMStager(**kwargs)
    with torch.no_grad():
        features = encoder.eval()(torch.randn(2, 3, 1280), return_features=True)
        assert features["features"].shape == (2, 128)
        assert stager.eval()(torch.randn(2, 3, 1280)).shape == (2, 5, 2)
    for name in (
        "patch_embedding.tokenizer.0.weight",
        "transformer_encoder.layers.5.linear2.weight",
        "staging_head.lstm.weight_ih_l0",
        "final_layer.weight",
    ):
        assert not torch.equal(
            stager.get_parameter(name), reference.get_parameter(name)
        )


# ==============================================================================
# Tests for AXON Model
# ==============================================================================


@pytest.mark.network
@pytest.mark.huggingface
def test_axon_pretrained_loads():
    chs_info = [{"ch_name": n, "kind": "eeg"} for n in ["Fz", "C3", "Cz", "C4", "Pz"]]
    model = AXON.from_pretrained(
        "MannasAI/axon-eeg", chs_info=chs_info, n_outputs=2, n_times=800
    )
    out = model(torch.randn(2, 5, 800))
    assert out.shape == (2, 2)


_AXON_SMALL = dict(embed_dim=64, depth=2, num_heads=4)
_AXON_NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "Cz", "C4", "P3", "P4", "O1", "O2"]


def _axon_chs(names=_AXON_NAMES):
    info = mne.create_info(names, sfreq=200.0, ch_types="eeg")
    info.set_montage(resolve_montage_name("standard_1005"), match_case=False)
    return info["chs"]


def _axon_model(chs_info, **kw):
    torch.manual_seed(0)
    return AXON(chs_info=chs_info, n_outputs=3, sfreq=200.0, **{**_AXON_SMALL, **kw}).eval()


def test_axon_channel_order_does_not_matter():
    """Electrodes are identified by position, so permuting channels together
    with chs_info must leave the pooled embedding unchanged."""
    chs = _axon_chs()
    model = _axon_model(chs)
    perm = torch.randperm(len(_AXON_NAMES))
    permuted = _axon_model([chs[i] for i in perm])
    permuted.load_state_dict(model.state_dict())
    x = torch.randn(2, len(_AXON_NAMES), 1000)
    with torch.no_grad():
        a = model(x, return_features=True)["features"]
        b = permuted(x[:, perm], return_features=True)["features"]
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_axon_positions_from_channel_names():
    """Without 'loc', standard channel names resolve to the same positions."""
    with_loc = _axon_model(_axon_chs())
    without_loc = _axon_model([{"ch_name": n, "kind": "eeg"} for n in _AXON_NAMES])
    torch.testing.assert_close(
        with_loc.encoder.channel_positions, without_loc.encoder.channel_positions
    )


def test_axon_unknown_channel_without_position_raises():
    chs = [{"ch_name": "Fp1", "kind": "eeg"}, {"ch_name": "NOT_A_CHANNEL", "kind": "eeg"}]
    with pytest.raises(ValueError, match="NOT_A_CHANNEL"):
        _axon_model(chs)


def test_axon_weights_load_onto_another_montage():
    """Channel positions are not stored in the weights."""
    source = _axon_model(_axon_chs())
    target = _axon_model(_axon_chs(["C3", "Cz", "C4", "FC3", "CP4"]))
    target.load_state_dict(source.state_dict(), strict=True)
    assert "encoder.channel_positions" not in source.state_dict()


def test_axon_input_unit_does_not_matter():
    """Microvolts and volts (MNE's default) give the same output."""
    model = _axon_model(_axon_chs())
    x_uv = 20.0 * torch.randn(2, len(_AXON_NAMES), 600) + 5.0
    with torch.no_grad():
        torch.testing.assert_close(model(x_uv), model(x_uv * 1e-6), atol=1e-4, rtol=1e-4)


def test_axon_block_without_band_equals_all_true_band():
    # Windows of <= temporal_window + 1 patches run the blocks with band=None.
    block = _axon_model(_axon_chs()).encoder.blocks[0]
    tokens = torch.randn(2, 3, 5, _AXON_SMALL["embed_dim"])
    band = torch.ones(5, 5, dtype=torch.bool)
    with torch.no_grad():
        torch.testing.assert_close(block(tokens, None), block(tokens, band))


def test_axon_two_scale_attention_equals_gated_branches():
    # One score matrix and one product with the values give the scale-gated
    # sum of the banded and the full attention (the gate weights sum to one).
    attn = _axon_model(_axon_chs()).encoder.blocks[0].attn
    projected = torch.randn(6, 9, 3 * _AXON_SMALL["embed_dim"])
    index = torch.arange(9)
    band = (index[None] - index[:, None]).abs() <= 2
    weights = torch.randn(6, 9, 2).softmax(-1)
    expected = weights[..., :1] * attn._attend(projected, band) + weights[
        ..., 1:
    ] * attn._attend(projected, None)
    with torch.no_grad():
        torch.testing.assert_close(
            attn._attend_two_scales(projected, band, weights), expected
        )


def test_axon_too_short_window_raises():
    with pytest.raises(ValueError, match="patch_size"):
        AXON(chs_info=_axon_chs(), n_outputs=2, n_times=100, **_AXON_SMALL)


def test_axon_warns_on_non_200_hz():
    with pytest.warns(UserWarning, match="200 Hz"):
        AXON(chs_info=_axon_chs(), n_outputs=2, sfreq=250.0, **_AXON_SMALL)


# ==============================================================================
# Tests for Pratibha2 Model
# ==============================================================================


@pytest.mark.network
@pytest.mark.huggingface
def test_pratibha2_pretrained_matches_the_release():
    """The re-hosted encoder gives the features of MannasAI/pratibha-2 (863edc9)."""
    chs_info = [{"ch_name": n} for n in ("Fp1", "Cz", "O2", "AFZ")]
    model = Pratibha2.from_pretrained(
        "braindecode/pratibha2-pretrained",
        revision="c21b8c51eb6089452acb7f7d911748e64f3eb00c",
        chs_info=chs_info,
        n_outputs=2,
        n_times=400,
    ).eval()
    x = torch.arange(4 * 400.0).reshape(1, 4, 400).mul(0.05).sin()
    with torch.no_grad():
        features = model(x, return_features=True)["features"]
    expected = torch.tensor([-0.257265, 0.106954, 0.051851, -0.371086, 0.046977])
    torch.testing.assert_close(features[0, :5], expected, rtol=0, atol=1e-5)


_PRATIBHA2_SMALL = dict(embed_dim=32, n_freqs=2, depth=2, num_heads=4)
_PRATIBHA2_NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "Cz", "C4", "P3", "P4", "O1", "O2"]


def _pratibha2_model(names=_PRATIBHA2_NAMES, **kw):
    torch.manual_seed(0)
    chs = [{"ch_name": n, "kind": "eeg"} for n in names]
    return Pratibha2(
        chs_info=chs, n_outputs=3, sfreq=200.0, **{**_PRATIBHA2_SMALL, **kw}
    ).eval()


def test_pratibha2_positions():
    """Its own AFZ and IZ for those spellings and for a name equal to them only
    ignoring case (the last matching entry); other names from REVE's bank."""
    from braindecode.models.pratibha2 import _EXTRA_POSITIONS

    bank = _reve_position_bank()
    names = ["AFZ", "AFz", "afz", "EEG afz-REF", "IZ", "iz", "EEG T3-REF", "C3-C4"]
    model = _pratibha2_model(names)
    expected = [
        _EXTRA_POSITIONS["AFZ"],
        bank["AFz"],
        _EXTRA_POSITIONS["AFZ"],
        _EXTRA_POSITIONS["AFZ"],
        _EXTRA_POSITIONS["IZ"],
        _EXTRA_POSITIONS["IZ"],
        bank["T7"],
        (bank["C3"] + bank["C4"]) / 2,
    ]
    expected = 100 * torch.tensor(np.array(expected), dtype=torch.float32)
    torch.testing.assert_close(model.channel_positions, expected)


def test_pratibha2_is_montage_agnostic():
    """Positions are not weights: the weights run on any order, any number of
    channels and any unit."""
    model = _pratibha2_model()
    state = model.state_dict()
    assert "channel_positions" not in state
    assert "pos_enc.freq_matrix" not in state
    other = _pratibha2_model(["C3", "Cz", "C4", "FC3", "CP4"])
    other.load_state_dict(state, strict=True)
    perm = torch.randperm(len(_PRATIBHA2_NAMES))
    permuted = _pratibha2_model([_PRATIBHA2_NAMES[i] for i in perm])
    permuted.load_state_dict(state, strict=True)
    x = 20.0 * torch.randn(2, len(_PRATIBHA2_NAMES), 600) + 5.0
    with torch.no_grad():
        torch.testing.assert_close(permuted(x[:, perm]), model(x), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model(x * 1e-6), model(x), atol=1e-4, rtol=1e-4)


def test_pratibha2_constant_channel_value_does_not_matter():
    """A constant channel z-scores to 0 at any finite value, also at 0.37
    and 123.456, whose float32 mean is not exactly the value; an inf channel
    still gives NaN."""
    model = _pratibha2_model(["Fp1", "Cz"])
    noisy = 20.0 * torch.randn(1, 1, 400)
    with torch.no_grad():
        tokens = [
            model.encode(torch.cat([torch.full((1, 1, 400), value), noisy], dim=1))
            for value in (0.0, 0.37, 123.456, float("inf"))
        ]
    torch.testing.assert_close(tokens[1], tokens[0], rtol=0, atol=0)
    torch.testing.assert_close(tokens[2], tokens[0], rtol=0, atol=0)
    assert tokens[3][:, 0].isnan().all()


def test_pratibha2_drops_unplaced_channels():
    with pytest.raises(ValueError, match="BAD"):
        _pratibha2_model(["Fp1", "BAD", "Cz"])
    with pytest.raises(ValueError, match="patch_size"):
        _pratibha2_model(n_times=100)
    with pytest.warns(UserWarning, match="BAD"):
        model = _pratibha2_model(["Fp1", "BAD", "Cz"], on_missing="drop")
    x = torch.randn(2, 3, 600)
    with torch.no_grad():
        assert model.encode(x).shape[1] == 2
        torch.testing.assert_close(
            model.encode(x), _pratibha2_model(["Fp1", "Cz"]).encode(x[:, [0, 2]])
        )
        with pytest.raises(ValueError, match="3 channels"):
            model.encode(torch.cat([x, x[:, :1]], dim=1))


def test_pratibha2_warns_on_non_200_hz():
    chs = [{"ch_name": n, "kind": "eeg"} for n in _PRATIBHA2_NAMES]
    with pytest.warns(UserWarning, match="200 Hz"):
        Pratibha2(chs_info=chs, n_outputs=2, sfreq=250.0, **_PRATIBHA2_SMALL)


def test_pratibha2_short_window_from_seconds_raises():
    chs = [{"ch_name": "Cz", "kind": "eeg"}]
    with pytest.raises(ValueError, match="patch_size"):
        Pratibha2(
            chs_info=chs,
            n_outputs=2,
            input_window_seconds=0.5,
            sfreq=200.0,
            **_PRATIBHA2_SMALL,
        )


def test_pratibha2_autocast_preserves_fourier_features():
    model = _pratibha2_model(["Cz"])
    pos_enc = model.pos_enc
    xyz = model.channel_positions.expand(3, -1)
    coords = torch.cat((xyz, torch.tensor([[0.0], [4.0], [80.0]])), dim=1)
    features = []
    handle = pos_enc.fourier_linear.register_forward_pre_hook(
        lambda _module, args: features.append(args[0].detach().clone())
    )
    try:
        with torch.no_grad():
            pos_enc(coords)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                pos_enc(coords)
    finally:
        handle.remove()
    torch.testing.assert_close(features[1], features[0], rtol=0, atol=0)


def test_pratibha2_invalid_head_keeps_classifier():
    model = _pratibha2_model(["Cz"])
    head = model.final_layer
    with pytest.raises(ValueError, match="n_outputs must be positive"):
        model.reset_head(-1)
    assert model.final_layer is head
    assert model.n_outputs == model.get_config()["n_outputs"] == 3


def test_pratibha2_scripted_returns_features():
    """A scripted model returns the feature dict with ``return_features``, not the logits."""
    model = _pratibha2_model(["Cz"])
    x = torch.randn(2, 1, 400)
    with torch.no_grad():
        scripted = torch.jit.script(model)(x, True)
        assert isinstance(scripted, dict)
        torch.testing.assert_close(
            scripted["features"], model(x, return_features=True)["features"]
        )


@pytest.fixture
def diver1_model():
    info = mne.create_info([f"A{i}" for i in range(6)], 500.0, "seeg")
    for i, ch in enumerate(info["chs"]):
        ch["loc"][:3] = [0.01 * i, 0.02, -0.03]
    return DIVER1(
        n_outputs=4,
        chs_info=info["chs"],
        n_times=1000,
        sfreq=500.0,
        pooling="mean",
        d_model=64,
        n_layers=2,
    ).eval()


@pytest.mark.parametrize(
    "kind,located,slots", [("ecog", True, [1.0, 0.0]), ("eeg", False, [0.0, -1.0])]
)
def test_diver1_channel_metadata(kind, located, slots):
    info = mne.create_info(["A0", "A1"], 500.0, kind)
    if located:
        for i, ch in enumerate(info["chs"]):
            ch["loc"][:3] = [0.01 * i, 0.02, -0.03]
    metadata = channel_metadata_from_chs_info(info["chs"])
    assert metadata.shape == (2, 5)
    torch.testing.assert_close(metadata[:, 3:], torch.tensor([slots, slots]))
    if located:
        torch.testing.assert_close(metadata[1, :3], torch.tensor([10.0, 20.0, -30.0]))
    else:
        assert torch.isnan(metadata[:, :3]).all()


@pytest.mark.parametrize(
    "kind, slots",
    [("eeg", [0, -1]), ("ecog", [1, 0]), ("seeg", [1, 2]), ("dbs", [1, 2])],
)
def test_diver1_channel_metadata_from_chs_info(kind, slots):
    """Standalone metadata retains MNE units and DIVER-1 type slots."""
    info = mne.create_info(["A1", "A2"], 500.0, kind)
    info["chs"][0]["loc"][:3] = [0.01, 0.02, -0.03]
    metadata = channel_metadata_from_chs_info(info["chs"])
    torch.testing.assert_close(metadata[0, :3], torch.tensor([10.0, 20.0, -30.0]))
    assert torch.isnan(metadata[1, :3]).all()
    assert metadata[:, 3:].tolist() == [slots, slots]
    with pytest.raises(ValueError, match="cannot determine"):
        channel_metadata_from_chs_info([dict(kind="unknown")])


def test_diver1_channel_metadata_rejects_unknown_modality():
    info = mne.create_info(["A0", "A1"], 500.0, "misc")
    with pytest.raises(ValueError, match="cannot determine the recording modality"):
        channel_metadata_from_chs_info(info["chs"])


def test_diver1_montage_switching_and_permutation(diver1_model):
    model = diver1_model
    other = mne.create_info([f"B{i}" for i in range(9)], 500.0, "ecog")
    for i, ch in enumerate(other["chs"]):
        ch["loc"][:3] = [0.01 * i, 0.02, -0.03]
    metadata = channel_metadata_from_chs_info(other["chs"])
    xa, xb = torch.randn(2, 6, 1000), torch.randn(2, 9, 1000)
    perm = torch.tensor([4, 0, 3, 1, 5, 2])
    with torch.no_grad():
        first_a, first_b = model(xa), model(xb, metadata)
        assert first_b.shape == (2, 4)
        torch.testing.assert_close(model(xb, metadata), first_b)
        torch.testing.assert_close(model(xa), first_a)
        torch.testing.assert_close(model(xa, model.default_chan_metadata), first_a)
        torch.testing.assert_close(
            model(xa[:, perm], model.default_chan_metadata[perm]),
            first_a,
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize(
    "metadata,pooling,match",
    [
        (None, "mean", "built for n_chans=6 and got 9 channels"),
        (torch.zeros(3, 5), "mean", r"shape \(9, 5\)"),
        (torch.zeros(9, 4), "mean", r"shape \(9, 5\)"),
        (torch.full((9, 5), 7.0), "mean", "modality column"),
        (
            torch.zeros(9, 5).index_fill_(1, torch.tensor([4]), 3.0),
            "mean",
            "sub-modality",
        ),
        (torch.zeros(9, 5), "flatten", "built for n_chans=6 and got 9 channels"),
    ],
)
def test_diver1_rejects_incompatible_montage(diver1_model, metadata, pooling, match):
    model = diver1_model
    if pooling == "flatten":
        model = DIVER1(
            n_outputs=4,
            chs_info=model.chs_info,
            n_times=1000,
            sfreq=500.0,
            pooling=pooling,
            d_model=64,
            n_layers=2,
        ).eval()
    with pytest.raises(ValueError, match=match):
        model(torch.randn(1, 9, 1000), metadata)


def test_diver1_real_dft_amplitude_matches_fft(diver1_model):
    # The HPU path (no complex tensors) equals the FFT amplitude, zero grad at 0.
    tokens = torch.randn(2, 6, 2, 64, dtype=torch.float64)
    tokens[0, 0, 0] = 0.0
    tokens.requires_grad_(True)
    amplitude = diver1_model.double()._amplitude_real_dft(tokens)
    expected = torch.fft.rfft(tokens, dim=-1, norm="forward").abs()
    torch.testing.assert_close(amplitude, expected, rtol=0, atol=1e-12)
    (grad,) = torch.autograd.grad(amplitude.sum(), tokens)
    (expected_grad,) = torch.autograd.grad(expected.sum(), tokens)
    torch.testing.assert_close(grad, expected_grad, rtol=0, atol=1e-10)


@pytest.mark.parametrize("n_outputs", [0, 5])
def test_diver1_reset_head_preserves_zero_outputs(diver1_model, n_outputs):
    diver1_model.reset_head(n_outputs)
    assert diver1_model.final_layer.out_features == n_outputs
    assert diver1_model.get_config()["n_outputs"] == n_outputs


# The bfloat16 ``fold`` kernel crashes the Windows CI runners' Python process
# with 0xC000001D (illegal instruction); pytest-xdist then reports a lost
# worker. It happens on master too, so it is the runner/CPU path, not DIVER-1.
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="bfloat16 fold crashes Windows CI runners (0xC000001D, illegal instruction)",
)
def test_diver1_stcpe_matches_unfold_fold(monkeypatch):
    # Gathered windows and the index_add overlap-add equal F.unfold / F.fold
    # (outputs and input grads, bit for bit).
    fn = torch.nn.functional
    model = _STCPE(16, 4, 7, torch.nn.SiLU, 6).eval()
    x = torch.randn(2, 3, 6, 16, requires_grad=True)
    b, c, p, _ = x.shape
    h = model.down(x)
    d = h.shape[-1]
    kw = dict(kernel_size=(c, 7), padding=(0, 6))
    cols = fn.unfold(h.permute(0, 3, 1, 2).reshape(b * d, 1, c, p), **kw)
    n_win = cols.shape[-1]
    windows = cols.view(b, d, c * 7, n_win).permute(0, 3, 2, 1).reshape(-1, c * 7, d)
    var_id, time_id = torch.arange(c).repeat_interleave(7), torch.arange(7).repeat(c)
    enc = model.encoder(windows, var_id=var_id, time_id=time_id)
    cols = enc.view(b, n_win, c * 7, d).permute(0, 3, 2, 1).reshape(b * d, c * 7, n_win)
    overlap = fn.fold(torch.ones(1, c * 7, n_win), (c, p), **kw)
    folded = fn.fold(cols, (c, p), **kw) / overlap
    expected = model.up(folded.view(b, d, c, p).permute(0, 2, 3, 1))
    actual = model(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.autograd.grad(actual.sum(), x, retain_graph=True)[0]
    torch.testing.assert_close(
        grad, torch.autograd.grad(expected.sum(), x)[0], rtol=0, atol=0
    )

    # BF16 counts 257 overlapping windows to 256 (as BF16 sums do), not 257.
    model = _STCPE(8, 4, 257, torch.nn.SiLU, 1).bfloat16().eval()
    monkeypatch.setattr(
        model.encoder, "forward", lambda w, var_id, time_id: torch.ones_like(w)
    )
    monkeypatch.setattr(model.up, "forward", lambda t: t)
    out = model(torch.randn(1, 1, 1, 8, dtype=torch.bfloat16))
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)


@pytest.mark.parametrize("patch_size", [50, 500])
@pytest.mark.parametrize("out_size", [8, 16, 32])
def test_diver1_cnn_out_size(patch_size, out_size, tmp_path):
    """Output-size HPO preserves token width and survives config/Hub cloning."""
    info = mne.create_info(["A0", "A1"], 500.0, "seeg")
    kwargs = dict(
        chs_info=info["chs"],
        n_outputs=2,
        n_times=2 * patch_size - 1,
        patch_size=patch_size,
        d_model=64,
        n_layers=1,
        pooling="mean",
        cnn_out_size=out_size,
    )
    torch.manual_seed(21)
    model = DIVER1(**kwargs).eval()
    init_rng = torch.get_rng_state()
    assert model.cnn_out_size == out_size
    assert model.get_config()["cnn_out_size"] == out_size
    padded = 1 << (patch_size - 1).bit_length()
    assert model.patch_cnn.proj_in[0].stride == (1, padded // out_size)
    assert model.patch_cnn.proj_in[0].out_channels == 64 // out_size
    # The pre-existing explicit-stride path remains exactly equivalent.
    kwargs.pop("cnn_out_size")
    torch.manual_seed(21)
    legacy = DIVER1(**kwargs, cnn_stride=padded // out_size).eval()
    assert torch.equal(init_rng, torch.get_rng_state())
    assert model.state_dict().keys() == legacy.state_dict().keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, legacy.state_dict()[key], rtol=0, atol=0)
    x = torch.randn(1, 2, 2 * patch_size - 1, requires_grad=True)
    tokens = model.patch_cnn(model.patch_tokenizer(x))
    assert tokens.shape == (1, 2, 2, 64)
    actual = model(x)
    assert actual.shape == (1, 2)
    torch.testing.assert_close(actual, legacy(x), rtol=0, atol=0)
    actual.sum().backward()
    assert torch.isfinite(x.grad).all()
    # Standard module deepcopy, config reconstruction, and local Hub roundtrip.
    import copy

    cloned = copy.deepcopy(model)
    rebuilt = DIVER1.from_config(model.get_config()).eval()
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    model.save_pretrained(tmp_path)
    restored = DIVER1.from_pretrained(tmp_path).eval()
    scripted = torch.jit.script(model)
    for candidate in (cloned, rebuilt, restored, scripted):
        torch.testing.assert_close(candidate(x), actual, rtol=0, atol=0)
    for candidate in (cloned, rebuilt, restored):
        assert candidate.get_config()["cnn_out_size"] == out_size


@pytest.mark.parametrize(
    "options,match",
    [
        ({"cnn_out_size": 0}, "positive integer divisor"),
        ({"cnn_out_size": -8}, "positive integer divisor"),
        ({"cnn_out_size": 3}, "positive integer divisor"),
        ({"cnn_out_size": 1024}, "positive integer divisor"),
        ({"cnn_out_size": 8.0}, "positive integer divisor"),
        ({"cnn_out_size": True}, "positive integer divisor"),
        ({"cnn_out_size": 32, "d_model": 48, "num_heads": 2}, "d_model.*divisible"),
        ({"cnn_out_size": 8, "cnn_stride": 64}, "mutually exclusive"),
        ({"cnn_out_size": 8, "cnn_stride": 32}, "mutually exclusive"),
    ],
)
def test_diver1_cnn_out_size_validation(options, match):
    info = mne.create_info(["A0", "A1"], 500.0, "seeg")
    kwargs = dict(
        chs_info=info["chs"], n_outputs=2, n_times=500, d_model=64, n_layers=1
    )
    with pytest.raises(ValueError, match=match):
        DIVER1(**(kwargs | options))


def test_diver1_mup_attention_scale():
    """The released DIVER-1 checkpoints need attention scaled by 1 / head_dim."""
    info = mne.create_info(["C3", "Cz", "C4"], 500.0, "eeg")
    info.set_montage("colin27_1020")
    for mup in (True, False):
        model = DIVER1(
            chs_info=info["chs"], n_outputs=2, n_times=1000, mup_attention=mup
        )
        attention = [m for m in model.modules() if hasattr(m, "head_dim")]
        assert attention
        for module in attention:
            assert module.scale == (1.0 / module.head_dim if mup else None)


@pytest.mark.parametrize(
    "names, explicit, expected, warning, n_chans_pos",
    [
        (["oz", "FP1", "Cz"], None, ["Oz", "Fp1", "Cz"], None, 145),
        (["E1", "fp1", "E2"], None, ["Oz", "Fp1", "T8"], "nearest 10-05 site", 145),
        (["E1", "fp1", "E2"], [5, 4, 3], [5, 4, 3], None, 145),
        (["oz", "FP1", "Cz"], None, ["Oz", "Fp1", "Cz"], None, 256),
        # Slots of HBN_MODEL_CHANIDX in the authors' largeV2 code.
        (["E129", "e22", "E1"], None, [110, 6, 142], None, 256),
        (["E1", "fp1", "X2"], None, [142, "Fp1", "T8"], "nearest 10-05 site", 256),
    ],
    ids=[
        "known-names", "mixed-positions", "explicit-override",
        "largeV2-known-names", "largeV2-hbn-names", "largeV2-mixed-positions",
    ],
)  # fmt: skip
@pytest.mark.filterwarnings("error")
def test_steegformer_channel_mapping(names, explicit, expected, warning, n_chans_pos):
    info = mne.create_info(["Oz", "Cz", "T8"], 250, "eeg")
    info.set_montage(
        mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    )
    chs = [dict(ch, ch_name=name) for ch, name in zip(info["chs"], names)]
    # Unknown electrodes are slightly displaced; fp1 must ignore its Cz position.
    chs[0]["loc"][:3] += [0.003, 0, 0.002]
    chs[2]["loc"][:3] += [0, 0.004, -0.003]
    with pytest.warns(UserWarning, match=warning) if warning else nullcontext():
        model = STEEGFormer(
            n_chans=3,
            n_outputs=2,
            n_times=64,
            chs_info=chs,
            chan_pos_idx=explicit,
            n_chans_pos=n_chans_pos,
            embed_dim=32,
            depth=1,
            num_heads=2,
        )
    slots = [STEEGFORMER_CHANNEL_ORDER.index(e) if isinstance(e, str) else e for e in expected]
    assert model.channel_indices.tolist() == slots


def test_steegformer_reload_keeps_channel_frame(tmp_path):
    """Channels outside the head frame reload with the slots they were built with."""
    pytest.importorskip("huggingface_hub")
    info = mne.create_info(["Oz", "Fp1", "Cz"], 250, "eeg")
    info.set_montage(
        mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    )
    mri = mne.io.constants.FIFF.FIFFV_COORD_MRI
    chs = [
        dict(ch, ch_name=f"X{i}", coord_frame=mri) for i, ch in enumerate(info["chs"])
    ]
    with pytest.warns(UserWarning, match="identity"):
        model = STEEGFormer(
            chs_info=chs, n_outputs=2, n_times=64, embed_dim=32, depth=1, num_heads=2
        )
    model.save_pretrained(tmp_path)
    restored = STEEGFormer.from_pretrained(tmp_path, strict=True)
    assert restored.channel_indices.tolist() == model.channel_indices.tolist()


def test_steegformer_encoder_keeps_the_keys_of_v2_0_0_checkpoints():
    """``encoder.{i}.0`` is the attention residual, ``.1`` the feed-forward one."""
    model = STEEGFormer(
        n_chans=2, n_outputs=2, n_times=32, patch_size=16, embed_dim=16, depth=1,
        num_heads=2, chan_pos_idx=[0, 1],
    )  # fmt: skip
    attention = ["keys", "queries", "values", "projection"]
    expected = [f"encoder.0.0.fn.0.{p}" for p in ("weight", "bias")]
    expected += [f"encoder.0.0.fn.1.{a}.{p}" for a in attention for p in ("weight", "bias")]
    expected += [f"encoder.0.1.fn.{n}.{p}" for n in ("0", "1.0", "1.3") for p in ("weight", "bias")]
    assert [k for k in model.state_dict() if k.startswith("encoder.")] == expected


@pytest.mark.parametrize(
    "n_chans, fallback, n_chans_pos",
    [
        (3, "unlocated", 145),
        (146, "unlocated", 145),
        (256, "hydrocel", 145),
        (3, "absent", 145),
        (146, "absent", 145),
        (3, "other-vocabulary", 200),
        (201, "other-vocabulary", 200),
    ],
)
def test_steegformer_montage_fallback(n_chans, fallback, n_chans_pos):
    info = mne.create_info([f"E{i + 1}" for i in range(n_chans)], 250, "eeg")
    if fallback == "hydrocel":
        info.set_montage(mne.channels.make_standard_montage("GSN-HydroCel-256"))
    overflow = n_chans > n_chans_pos and fallback != "hydrocel"
    expectation = (
        pytest.raises(ValueError, match="identity mapping.*chan_pos_idx")
        if overflow
        else pytest.warns(
            UserWarning,
            match="nearest 10-05 site" if fallback == "hydrocel" else "identity",
        )
    )
    with expectation:
        model = STEEGFormer(
            n_chans=n_chans,
            n_outputs=2,
            n_times=64,
            chs_info=None if fallback == "absent" else info["chs"],
            n_chans_pos=n_chans_pos,
            embed_dim=32,
            depth=1,
            num_heads=2,
        )
    if not overflow:
        if fallback == "hydrocel":
            slots = model.channel_indices
            assert slots.shape == (256,)
            assert 0 <= int(slots.min()) <= int(slots.max()) < len(STEEGFORMER_CHANNEL_ORDER)
        else:
            assert model.channel_indices.tolist() == list(range(n_chans))


# ==============================================================================
# Tests for CORTEG
# ==============================================================================

_CORTEG_SMALL = dict(embed_dim=32, depth=2, num_heads=2, n_merge_blocks=1)


def _corteg_chs_info(positions):
    info = mne.create_info([f"E{i}" for i in range(len(positions))], 128.0, "ecog")
    for ch, xyz in zip(info["chs"], positions):
        ch["loc"][:3] = xyz
    return info["chs"]


_CORTEG_CHS = _corteg_chs_info([[-0.04, -0.02, 0.06], [-0.03, 0.0, 0.07], [0.05, 0.01, 0.05]])


def test_corteg_high_gamma_embedding_starts_from_the_low_frequency_one():
    model = CORTEG(chs_info=_CORTEG_CHS, n_outputs=2, n_times=64, **_CORTEG_SMALL)
    lo, hi = model.patch_embed.proj, model.patch_embed_hi.proj
    torch.testing.assert_close(
        hi.weight, F.interpolate(lo.weight[None], size=25, mode="linear")[0]
    )
    torch.testing.assert_close(hi.bias, lo.bias)


def test_corteg_rejects_fewer_temporal_positions_than_patches():
    """4 patches and the CLS token need 5 positions: 5 build and run, 4 raise."""
    kwargs = dict(chs_info=_CORTEG_CHS, n_outputs=2, n_times=64, **_CORTEG_SMALL)
    model = CORTEG(n_temporal_positions=5, **kwargs).eval()
    assert model(torch.randn(2, 3, 64)).shape == (2, 2)
    with pytest.raises(ValueError, match="n_temporal_positions"):
        CORTEG(n_temporal_positions=4, **kwargs)


def test_corteg_mlp_ratio_accepts_a_whole_float_and_refuses_a_fraction():
    """STEEGFormer's config stores ``mlp_ratio`` as 4.0, which builds the model of 4."""
    kwargs = dict(chs_info=_CORTEG_CHS, n_outputs=2, n_times=64, **_CORTEG_SMALL)
    shapes = [
        {k: v.shape for k, v in CORTEG(mlp_ratio=r, **kwargs).state_dict().items()}
        for r in (4, 4.0)
    ]
    assert shapes[0] == shapes[1]
    with pytest.raises(ValueError, match="mlp_ratio must be a whole number"):
        CORTEG(mlp_ratio=2.5, **kwargs)


def test_corteg_reset_parameters_in_float64():
    """The kNN prior of the channel adapter follows the dtype of the model."""
    model = CORTEG(chs_info=_CORTEG_CHS, n_outputs=2, n_times=64, **_CORTEG_SMALL)
    model = model.double()
    model.reset_parameters()
    assert model.eval()(torch.randn(2, 3, 64, dtype=torch.float64)).dtype == torch.float64


def test_corteg_norm_eps_reaches_the_layer_norms():
    """A non-default ``norm_eps``, alone, changes the seeded model's output."""
    x = torch.randn(2, 3, 64)
    outputs = []
    for extra in ({}, {"norm_eps": 0.1}):
        torch.manual_seed(0)
        model = CORTEG(
            chs_info=_CORTEG_CHS, n_outputs=2, n_times=64, **_CORTEG_SMALL, **extra
        )
        outputs.append(model.eval()(x))
    assert not torch.equal(*outputs)


def test_corteg_channel_codebook_is_frozen():
    model = CORTEG(chs_info=_CORTEG_CHS, n_outputs=2, n_times=64, **_CORTEG_SMALL)
    assert model.channel_codebook.shape == (len(model.vocab_positions), 32)
    assert not model.channel_codebook.requires_grad


@pytest.mark.parametrize("merge_strategy", ["average", "layerwise_gate"])
def test_corteg_gate_starts_closed(merge_strategy):
    torch.manual_seed(0)
    model = CORTEG(
        chs_info=_CORTEG_CHS, n_outputs=2, n_times=64, merge_strategy=merge_strategy,
        **_CORTEG_SMALL,
    ).eval()
    x, x_hi = torch.randn(2, 3, 64), torch.randn(2, 3, 100)
    with torch.no_grad():
        same = torch.allclose(model(x, x_hi), model(x))
    assert same == (merge_strategy == "layerwise_gate")


def test_corteg_soft_branch_starts_at_the_nearest_scalp_slots():
    vocab = CORTEG(
        chs_info=_CORTEG_CHS, n_outputs=2, n_times=64, **_CORTEG_SMALL
    ).vocab_positions
    # MNE's 10-05 montage gives the reference's table (first and last slots).
    torch.testing.assert_close(
        vocab[[0, -1]],
        torch.tensor([[-0.036158, -0.009984, 0.089752], [0.013923, -0.092694, 0.066958]]),
        rtol=0, atol=1e-6,
    )
    model = CORTEG(
        chs_info=_corteg_chs_info([vocab[0].tolist()]), n_outputs=2, n_times=64,
        **_CORTEG_SMALL,
    )
    logits = model.channel_adapter.soft.net[-1].bias
    assert int(logits.argmax()) == 0
    assert int((logits > -10).sum()) == model.knn_k, "the k nearest slots only"


@pytest.mark.network
@pytest.mark.huggingface
def test_corteg_released_adapter_reproduces_the_reference_outputs():
    """The authors' Stanford model gives their outputs.

    ``braindecode/corteg-stanford-pooled`` holds their adapter on ST-EEGFormer-small,
    its LoRA factors on blocks 4-7 folded into the frozen weights. The expected
    values were computed with the authors' code (LiuyinYang1101/CORTEG at caafb78)
    on the same inputs. Run with ``pytest -k corteg_released --run-network``.
    """
    pytest.importorskip("huggingface_hub")
    try:
        model = CORTEG.from_pretrained(
            "braindecode/corteg-stanford-pooled",
            revision="71141b05adba626a195de9e8c1a5021f23f2464e",
            n_chans=8,
            strict=True,
        ).eval()
    except (URLError, OSError) as err:
        pytest.skip(f"Could not download the CORTEG weights: {err}")

    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 8, 128, generator=g)
    x_hi = torch.randn(2, 8, 200, generator=g)
    pos = torch.tensor([[-0.04 + 0.004 * i, -0.02 + 0.003 * i, 0.06 - 0.002 * i]
                        for i in range(8)])
    with torch.no_grad():
        out = model(x, x_hi, pos=pos)
    expected = torch.tensor(
        [
            [-0.238790, -0.272281, -0.239645, -0.154676, -0.178600],
            [-0.206597, -0.287198, -0.219428, -0.211392, 0.090932],
        ]
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-4)


# ==============================================================================
# Tests for MAPA Model
# ==============================================================================


MAPA_SUBJECT_A = ["LA1", "LA2", "LA5", "LB3", "LB7"]
MAPA_SUBJECT_B = ["RH2", "RH3", "RH8", "LT1", "LT2", "LT3", "LT4", "RX5"]


@pytest.fixture
def mapa_model():
    return MAPA(
        n_outputs=4,
        n_chans=len(MAPA_SUBJECT_A),
        n_times=2048,
        sfreq=2048,
        contact_labels=MAPA_SUBJECT_A,
        d_model=64,
    ).eval()


def test_mapa_sensor_indices_reads_array_and_contact_number():
    indices = MAPA.sensor_indices(MAPA_SUBJECT_A, ["ctx-lh-insula"] + [None] * 4)
    assert indices.tolist() == [
        [0, 1, 7],
        [0, 2, 74],
        [0, 5, 74],
        [1, 3, 74],
        [1, 7, 74],
    ]


# The region table as released, frozen here only to prove the MNE-derived
# helper reproduces it exactly; this tuple is test-only evidence, not a
# definition braindecode's source code owns (see test below and
# ``dkt_region_slots`` in ``braindecode/models/util.py``).
_RELEASED_MAPA_DKT_REGIONS = (
    "ctx-lh-caudalanteriorcingulate",
    "ctx-lh-caudalmiddlefrontal",
    "ctx-lh-cuneus",
    "ctx-lh-entorhinal",
    "ctx-lh-fusiform",
    "ctx-lh-inferiorparietal",
    "ctx-lh-inferiortemporal",
    "ctx-lh-insula",
    "ctx-lh-isthmuscingulate",
    "ctx-lh-lateraloccipital",
    "ctx-lh-lateralorbitofrontal",
    "ctx-lh-lingual",
    "ctx-lh-medialorbitofrontal",
    "ctx-lh-middletemporal",
    "ctx-lh-paracentral",
    "ctx-lh-parahippocampal",
    "ctx-lh-parsopercularis",
    "ctx-lh-parsorbitalis",
    "ctx-lh-parstriangularis",
    "ctx-lh-pericalcarine",
    "ctx-lh-postcentral",
    "ctx-lh-posteriorcingulate",
    "ctx-lh-precentral",
    "ctx-lh-precuneus",
    "ctx-lh-rostralanteriorcingulate",
    "ctx-lh-rostralmiddlefrontal",
    "ctx-lh-superiorfrontal",
    "ctx-lh-superiorparietal",
    "ctx-lh-superiortemporal",
    "ctx-lh-supramarginal",
    "ctx-lh-transversetemporal",
    "ctx-rh-caudalanteriorcingulate",
    "ctx-rh-caudalmiddlefrontal",
    "ctx-rh-cuneus",
    "ctx-rh-entorhinal",
    "ctx-rh-fusiform",
    "ctx-rh-inferiorparietal",
    "ctx-rh-inferiortemporal",
    "ctx-rh-insula",
    "ctx-rh-isthmuscingulate",
    "ctx-rh-lateraloccipital",
    "ctx-rh-lateralorbitofrontal",
    "ctx-rh-lingual",
    "ctx-rh-medialorbitofrontal",
    "ctx-rh-middletemporal",
    "ctx-rh-paracentral",
    "ctx-rh-parahippocampal",
    "ctx-rh-parsopercularis",
    "ctx-rh-parsorbitalis",
    "ctx-rh-parstriangularis",
    "ctx-rh-pericalcarine",
    "ctx-rh-postcentral",
    "ctx-rh-posteriorcingulate",
    "ctx-rh-precentral",
    "ctx-rh-precuneus",
    "ctx-rh-rostralanteriorcingulate",
    "ctx-rh-rostralmiddlefrontal",
    "ctx-rh-superiorfrontal",
    "ctx-rh-superiorparietal",
    "ctx-rh-superiortemporal",
    "ctx-rh-supramarginal",
    "ctx-rh-transversetemporal",
    "Left-Hippocampus",
    "Left-Amygdala",
    "Left-Caudate",
    "Left-Putamen",
    "Left-Pallidum",
    "Left-Thalamus-Proper",
    "Right-Hippocampus",
    "Right-Amygdala",
    "Right-Caudate",
    "Right-Putamen",
    "Right-Pallidum",
    "Right-Thalamus-Proper",
)


def test_mapa_regions_are_freesurfer_labels_sourced_from_util():
    """The region vocabulary is the shared util helper, anchored to MNE's LUT.

    MAPA owns only the reference and the released slot order; the names are
    standard FreeSurfer labels, so each must be a key of MNE's bundled colour
    table (``mne.read_freesurfer_lut``, no download) rather than hard-coded in
    the model file. ``dkt_region_slots`` must still reproduce the exact
    released slot order (``_RELEASED_MAPA_DKT_REGIONS``, frozen before this
    refactor) even though it now derives the vocabulary from MNE's ids
    instead of typing it out.
    """
    from braindecode.models.mapa import MAPA_DKT_REGIONS
    from braindecode.models.util import dkt_region_slots

    assert MAPA_DKT_REGIONS == dkt_region_slots()
    assert MAPA_DKT_REGIONS == _RELEASED_MAPA_DKT_REGIONS
    assert len(MAPA_DKT_REGIONS) == 74
    lut_names, _ = mne.read_freesurfer_lut()
    assert set(MAPA_DKT_REGIONS) <= set(lut_names)


@pytest.mark.parametrize("n_times", [448, 2048, 4096])
def test_mapa_one_model_reads_another_subject(mapa_model, n_times):
    """A montage and a window the mapa_model was not built for both go through."""
    x = torch.randn(2, len(MAPA_SUBJECT_B), n_times)
    with torch.no_grad():
        y = mapa_model(x, MAPA.sensor_indices(MAPA_SUBJECT_B))
    assert y.shape == (2, 4)


def test_mapa_channel_order_does_not_change_the_output(mapa_model):
    perm = torch.tensor([4, 0, 3, 1, 2])
    x = torch.randn(2, len(MAPA_SUBJECT_A), 2048)
    with torch.no_grad():
        expected = mapa_model(x)
        permuted = mapa_model(x[:, perm], mapa_model.default_sensor_indices[perm])
    torch.testing.assert_close(expected, permuted, atol=1e-5, rtol=1e-5)


def test_mapa_switching_subjects_does_not_leak_between_calls(mapa_model):
    """The cached token layout must not survive a change of montage."""
    xa = torch.randn(2, len(MAPA_SUBJECT_A), 2048)
    xb = torch.randn(2, len(MAPA_SUBJECT_B), 2048)
    indices_b = MAPA.sensor_indices(MAPA_SUBJECT_B)
    with torch.no_grad():
        first_a, first_b = mapa_model(xa), mapa_model(xb, indices_b)
        again_b, again_a = mapa_model(xb, indices_b), mapa_model(xa)
    torch.testing.assert_close(first_a, again_a)
    torch.testing.assert_close(first_b, again_b)


def test_mapa_flatten_pooling_stays_tied_to_its_montage():
    mapa_model = MAPA(
        n_outputs=4,
        n_chans=len(MAPA_SUBJECT_A),
        n_times=2048,
        sfreq=2048,
        contact_labels=MAPA_SUBJECT_A,
        d_model=64,
        pooling="flatten",
    ).eval()
    with pytest.raises(ValueError, match="built for n_chans=5 and got 8 channels"):
        mapa_model(torch.randn(1, len(MAPA_SUBJECT_B), 2048), MAPA.sensor_indices(MAPA_SUBJECT_B))


@pytest.mark.parametrize(
    "sensor_indices,match",
    [
        (None, "built for n_chans=5 and got 8 channels"),
        (torch.zeros(3, 3, dtype=torch.long), r"shape \(8, 3\)"),
        (torch.zeros(8, 3), "must hold integers"),
        (torch.full((8, 3), 75), "region slots below 75"),
        (torch.full((8, 3), -1), "must be non-negative"),
    ],
)
def test_mapa_bad_sensor_indices_are_rejected(mapa_model, sensor_indices, match):
    with pytest.raises(ValueError, match=match):
        mapa_model(torch.randn(1, len(MAPA_SUBJECT_B), 2048), sensor_indices)


def test_mapa_window_shorter_than_one_slow_token_is_rejected(mapa_model):
    with pytest.raises(ValueError, match="needs at least 448 time samples"):
        mapa_model(torch.randn(1, len(MAPA_SUBJECT_A), 256))


def test_mapa_resamples_another_rate(mapa_model):
    """A 250 Hz window is resampled to 2048 Hz in the model: same frames and
    output as the 2048 Hz model on the torchaudio-resampled window. At 2048 Hz
    nothing is resampled and the state dict is the same."""
    assert isinstance(mapa_model.resample, nn.Identity)
    with pytest.warns(UserWarning, match="resampled inside the model"):
        at_250 = MAPA(
            n_outputs=4,
            n_chans=len(MAPA_SUBJECT_A),
            n_times=250,
            sfreq=250,
            contact_labels=MAPA_SUBJECT_A,
            d_model=64,
        )
    at_250.load_state_dict(mapa_model.state_dict())
    at_250.eval()
    assert at_250.n_frames == mapa_model.n_frames
    x = torch.randn(2, len(MAPA_SUBJECT_A), 250)
    with torch.no_grad():
        torch.testing.assert_close(at_250(x), mapa_model(Resample(250, 2048)(x)))
    with pytest.raises(ValueError, match="integer rates only"):
        MAPA(n_outputs=4, n_chans=5, n_times=250, sfreq=250.5)
    with pytest.raises(ValueError, match="needs sfreq=32 Hz"):
        MAPA(n_outputs=4, n_chans=5, n_times=32, sfreq=250, normalization="session")


def _mapa_session_model(**kwargs):
    return MAPA(
        n_outputs=4,
        n_chans=len(MAPA_SUBJECT_A),
        n_times=32,
        sfreq=32,
        contact_labels=MAPA_SUBJECT_A,
        d_model=64,
        normalization="session",
        **kwargs,
    ).eval()


def test_mapa_session_normalization_matches_window_normalization_on_its_bands(mapa_model):
    """Handed the bands window normalization computes, session mode is identical."""
    session = _mapa_session_model()
    session.load_state_dict(mapa_model.state_dict())
    x = torch.randn(2, len(MAPA_SUBJECT_A), 2048)
    frames = torch.cat(mapa_model.frontend._stft_bands(x), dim=2)
    with torch.no_grad():
        torch.testing.assert_close(session(frames), mapa_model(x))


def test_mapa_session_normalization_input_and_output_shape():
    model = _mapa_session_model()
    assert model.input_shape == (1, len(MAPA_SUBJECT_A), 20, 32)
    assert model.get_output_shape() == (1, 4)


def test_mapa_window_normalization_input_shape_is_raw(mapa_model):
    assert mapa_model.input_shape == (1, mapa_model.n_chans, mapa_model.n_times)


def test_mapa_session_normalization_reads_another_subject():
    frames = torch.randn(2, len(MAPA_SUBJECT_B), 20, 64)
    with torch.no_grad():
        y = _mapa_session_model()(frames, MAPA.sensor_indices(MAPA_SUBJECT_B))
    assert y.shape == (2, 4)


@pytest.mark.parametrize(
    "shape,match",
    [
        ((1, 5, 2048), "takes a spectrogram"),
        ((1, 5, 19, 32), "takes a spectrogram"),
        ((1, 5, 20, 4), "needs at least 8 time samples"),
    ],
)
def test_mapa_session_normalization_rejects_bad_input(shape, match):
    with pytest.raises(ValueError, match=match):
        _mapa_session_model()(torch.randn(shape))


def test_mapa_raw_normalization_rejects_a_spectrogram(mapa_model):
    with pytest.raises(ValueError, match="normalization='session'"):
        mapa_model(torch.randn(1, len(MAPA_SUBJECT_A), 20, 32))


def test_mapa_token_layout_tracks_the_montage(mapa_model):
    indices = MAPA.sensor_indices(MAPA_SUBJECT_A)
    first = mapa_model._token_layout(indices, mapa_model.n_frames)
    indices[0, 2] = 3
    changed = mapa_model._token_layout(indices, mapa_model.n_frames)
    assert changed is not first
    assert (changed[2] == 3).any()  # token_region


@pytest.mark.parametrize("kwargs", [{}, {"region_embed": False, "deep_sup": False}])
def test_mapa_scripts_on_both_montage_paths(kwargs):
    """The scripted model reads the construction-time and a foreign montage."""
    model = MAPA(
        n_outputs=4,
        n_chans=len(MAPA_SUBJECT_A),
        n_times=2048,
        sfreq=2048,
        contact_labels=MAPA_SUBJECT_A,
        d_model=64,
        **kwargs,
    ).eval()
    scripted = torch.jit.script(model)
    xa = torch.randn(2, len(MAPA_SUBJECT_A), 2048)
    xb = torch.randn(2, len(MAPA_SUBJECT_B), 4096)
    indices_b = MAPA.sensor_indices(MAPA_SUBJECT_B, ["Left-Hippocampus"] + [None] * 7)
    with torch.no_grad():
        torch.testing.assert_close(scripted(xa), model(xa))
        torch.testing.assert_close(scripted(xb, indices_b), model(xb, indices_b))


def _mapa_reference_windows():
    """Two 1 s windows at 2048 Hz of four amplitude-modulated multi-tone channels."""
    t = torch.arange(2048, dtype=torch.float64) / 2048
    freqs = torch.tensor([3.0, 11.0, 23.0, 47.0, 95.0, 140.0], dtype=torch.float64)
    rates = 0.75 * torch.arange(1, 7, dtype=torch.float64)
    windows = []
    for sample in range(2):
        channels = []
        for channel in range(4):
            phase = 0.7 * channel + 1.3 * sample
            carrier = torch.sin(2 * torch.pi * freqs[:, None] * t + phase)
            envelope = 1 + 0.8 * torch.sin(2 * torch.pi * rates[:, None] * t + phase)
            channels.append((carrier * envelope).sum(0))
        windows.append(torch.stack(channels))
    return torch.stack(windows).float()


@pytest.mark.network
@pytest.mark.huggingface
def test_mapa_released_checkpoint_reproduces_the_reference_features():
    """The re-hosted mapa_vits384 loads and gives the authors' features.

    The expected values were computed with the authors' code (bentang18/MAPA at
    bf2b49e) on the same windows: its STFT and robust z-score fitted on each
    window (the default ``normalization="window"``; the authors fit it on the
    whole session), then ``MapaEncoder.from_checkpoint`` and the mean over every
    token of the four normed deep-supervision taps, which is what
    ``return_features`` pools. CI does not pass ``--run-network`` to the unit
    tests; run it with ``pytest -k mapa_released --run-network``.
    """
    pytest.importorskip("huggingface_hub")
    try:
        model = MAPA.from_pretrained(
            "braindecode/mapa-pretrained",
            n_chans=4,
            contact_labels=["LA1", "LA2", "LA4", "LB1"],
            regions=[
                "ctx-lh-superiortemporal",
                "ctx-lh-superiortemporal",
                "Left-Hippocampus",
                None,
            ],
            strict=True,
        ).eval()
    except (URLError, OSError) as err:
        pytest.skip(f"Could not download the MAPA checkpoint: {err}")

    with torch.no_grad():
        features = model(_mapa_reference_windows(), return_features=True)["features"]
    # The first four dimensions of each of the four taps (blocks 3, 6, 9, 12).
    expected = torch.tensor(
        [
            [-0.097404, -0.035431, -0.036317, -0.00045]
            + [0.000488, -0.010021, -0.031613, -0.012514]
            + [-0.000287, 0.000164, 0.001316, 0.00072]
            + [0.009574, -0.119245, -0.004626, 0.019742],
            [-0.108159, 0.016018, -0.037283, -0.000448]
            + [0.000275, -0.013464, -0.029668, -0.011087]
            + [-0.000288, 0.000152, 0.001267, 0.000396]
            + [-0.000122, -0.127825, -0.006181, 0.038055],
        ]
    )
    taps = features.unflatten(1, (4, -1))[..., :4].flatten(1)
    torch.testing.assert_close(taps, expected, rtol=0, atol=1e-4)
    torch.testing.assert_close(
        features.norm(dim=1), torch.tensor([3.91526, 3.92401]), rtol=1e-4, atol=0
    )


# ==============================================================================
# Tests for PopulationTransformer (PopT)
# ==============================================================================

_POPT_SMALL = dict(hidden_dim=32, ffn_dim=64, n_layers=1, n_heads=4)
# Brain Treebank-like absolute (left, inferior, posterior) integer indices.
_POPT_LIP = [[57, 52, 62], [196, 155, 191], [120, 80, 100]]


def _popt_chs_info(positions):
    info = mne.create_info([f"E{i}" for i in range(len(positions))], 2048.0, "seeg")
    for ch, xyz in zip(info["chs"], positions):
        ch["loc"][:3] = xyz
    return info["chs"]


def test_popt_defaults_are_the_released_config():
    """A default PopT has the shapes of the released ``popt_brainbert_stft``."""
    model = PopulationTransformer(n_chans=4, n_outputs=2, n_times=768)
    layer = model.transformer_encoder.layers[0]
    assert model.hidden_dim == 512
    assert len(model.transformer_encoder.layers) == 6
    assert layer.self_attn.num_heads == 8
    assert layer.linear1.out_features == 2048


@pytest.mark.parametrize(
    "coord_units, scale, shift_coords, expected",
    [
        ("m", 1e-3, False, _POPT_LIP),
        ("raw", 1.0, False, _POPT_LIP),
        ("m", 1e-3, True, [[0, 0, 0], [139, 103, 129], [63, 28, 38]]),
    ],
    ids=["metres", "raw", "opt-in-shift"],
)
def test_popt_chs_info_coords_are_absolute_by_default(
    coord_units, scale, shift_coords, expected
):
    """Upstream feeds absolute indices; the per-axis shift is opt-in."""
    chs_info = _popt_chs_info([[v * scale for v in xyz] for xyz in _POPT_LIP])
    model = PopulationTransformer(
        n_chans=3,
        n_outputs=1,
        n_times=16,
        chs_info=chs_info,
        coord_units=coord_units,
        shift_coords=shift_coords,
        **_POPT_SMALL,
    )
    assert model.electrode_coords.tolist() == expected


def test_popt_out_of_range_coords_warn_and_clamp():
    chs_info = _popt_chs_info([[-0.02, 0.01, 0.03], [0.04, -0.05, 0.06]])
    with pytest.warns(UserWarning, match="clamped"):
        model = PopulationTransformer(
            n_chans=2, n_outputs=1, n_times=16, chs_info=chs_info, **_POPT_SMALL
        )
    assert model.electrode_coords.tolist() == [[0, 10, 30], [40, 0, 60]]


def test_popt_head_is_upstream_linear_and_loads_legacy_head():
    """The head is upstream's single linear layer on the CLS token.

    The ``braindecode/popt-pretrained`` mirror stores an earlier
    LayerNorm + Linear head (``final_layer.norm``/``final_layer.fc``); it still
    loads strictly, onto the linear layer.
    """
    model = PopulationTransformer(n_chans=3, n_outputs=2, n_times=16, **_POPT_SMALL)
    model.eval()
    assert type(model.final_layer) is torch.nn.Linear
    x = torch.randn(2, 3, 16)
    cls_token = model(x, return_features=True)["cls_token"]
    torch.testing.assert_close(model(x), model.final_layer(cls_token), rtol=0, atol=0)

    legacy = {
        k: v for k, v in model.state_dict().items() if not k.startswith("final_layer")
    }
    fc_weight, fc_bias = torch.randn(2, 32), torch.randn(2)
    legacy.update(
        {
            "final_layer.norm.weight": torch.ones(32),
            "final_layer.norm.bias": torch.zeros(32),
            "final_layer.fc.weight": fc_weight,
            "final_layer.fc.bias": fc_bias,
        }
    )
    reloaded = PopulationTransformer(n_chans=3, n_outputs=2, n_times=16, **_POPT_SMALL)
    reloaded.load_state_dict(legacy, strict=True)
    torch.testing.assert_close(reloaded.final_layer.weight, fc_weight)
    torch.testing.assert_close(reloaded.final_layer.bias, fc_bias)


# ==============================================================================
# Tests for DuIN
# ==============================================================================

_DUIN_SMALL = dict(
    patch_size=20,
    n_filters=(8, 4),
    kernel_sizes=(5, 3),
    strides=(5, 1),
    n_layers=1,
    n_heads=2,
    head_dim=8,
    ffn_dim=16,
    head_hidden_dim=8,
)


def test_duin_defaults_are_the_released_config():
    """A default DuIN has the tensor shapes of the released MAE checkpoints."""
    model = DuIN(n_chans=10, n_outputs=61, n_times=3000, sfreq=1000)
    assert (model.embed_dim, model.n_patches) == (160, 30)
    assert model.spatial_projection.weight.shape == (16, 10)
    convs = [block[0].weight.shape for block in model.spatial_encoder]
    assert convs == [(128, 16, 19), (128, 128, 3), (16, 128, 3)]
    assert len(model.encoder) == 8
    layer = model.encoder[0]
    assert layer.attn.queries.weight.shape == (512, 160)
    assert layer.attn.q_norm.normalized_shape == (64,)
    assert layer.ffn[0].weight.shape == (320, 160)
    assert model.head_hidden[0].weight.shape == (128, 30 * 160)


def _duin_upstream_state(n_chans, n_neural, model):
    """Random tensors under the upstream ``duin_mae`` key names."""
    state = {
        "mask_emb": torch.randn(model.embed_dim),
        "subj_block.subj_layer.W.weight": torch.randn(n_chans * n_neural, 1),
        "subj_block.subj_layer.B.weight": torch.randn(n_neural, 1),
        "emb_time.time_encodings": torch.randn(40, model.embed_dim),
        "cls_block.cls_head.0.0.weight": torch.randn(2048, model.embed_dim),
    }
    for i, block in enumerate(model.spatial_encoder):
        for name, value in block[0].state_dict().items():
            state[f"tokenizer.conv_blocks.{i}.0.1.{name}"] = torch.randn_like(value)
        for name, value in block[1].state_dict().items():
            state[f"tokenizer.conv_blocks.{i}.1.1.{name}"] = value.clone()
    upstream = {
        "attn.queries": "mha.W_q.W",
        "attn.keys": "mha.W_k.W",
        "attn.values": "mha.W_v.W",
        "attn.q_norm": "mha.norm_q",
        "attn.k_norm": "mha.norm_k",
        "attn.projection": "mha.proj.0",
        "norm_attn": "norm_mha",
        "ffn.0": "ffn.fc1.0",
        "ffn.3": "ffn.fc2.0",
        "norm_ffn": "norm_ffn",
    }
    for i, layer in enumerate(model.encoder):
        prefix = f"encoder.1.xfmr_blocks.{i}"
        state[f"{prefix}.mha.attention.scale"] = torch.tensor(0.125)
        for ours, theirs in upstream.items():
            for name, value in layer.get_submodule(ours).state_dict().items():
                state[f"{prefix}.{theirs}.{name}"] = torch.randn_like(value)
    return state


def test_duin_loads_upstream_checkpoint_keys():
    """Upstream keys load onto the encoder; only the head stays untrained."""
    model = DuIN(n_chans=3, n_outputs=2, n_times=60, **_DUIN_SMALL).eval()
    n_neural = model.spatial_projection.out_features
    state = _duin_upstream_state(3, n_neural, model)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected
    assert all(k.startswith(("head_hidden", "final_layer")) for k in missing)
    torch.testing.assert_close(
        model.encoder[0].attn.queries.weight,
        state["encoder.1.xfmr_blocks.0.mha.W_q.W.weight"],
    )
    # The upstream subject layer computes X @ W.reshape(n_chans, n_neural) + B.
    x = torch.randn(4, 7, 3)
    w = state["subj_block.subj_layer.W.weight"].reshape(3, n_neural)
    expected = x @ w + state["subj_block.subj_layer.B.weight"][:, 0]
    torch.testing.assert_close(model.spatial_projection(x), expected)
    # A multi-subject subject layer is refused rather than cut to subject 0.
    state["subj_block.subj_layer.W.weight"] = torch.randn(3 * n_neural, 2)
    with pytest.raises(ValueError, match="single-subject"):
        model.load_state_dict(state, strict=False)


def test_duin_patch_tokens_are_time_major():
    """Patch embeddings flatten the last convolution as (frames, filters)."""
    model = DuIN(n_chans=3, n_outputs=2, n_times=60, **_DUIN_SMALL)
    conv_out = torch.randn(2 * model.n_patches, 4, 4)  # (batch*patches, filters, frames)
    expected = conv_out.transpose(1, 2).reshape(2, model.n_patches, -1)
    torch.testing.assert_close(model.to_tokens(conv_out), expected)


def test_duin_linear_head():
    model = DuIN(n_chans=3, n_outputs=2, n_times=60, **{**_DUIN_SMALL, "head_hidden_dim": 0})
    assert isinstance(model.head_hidden, nn.Identity)
    assert model.final_layer.in_features == model.n_patches * model.embed_dim


def test_duin_rejects_invalid_geometry():
    with pytest.raises(ValueError, match="divisible"):
        DuIN(
            n_chans=3,
            n_outputs=2,
            n_times=70,
            on_non_divisible="error",
            **_DUIN_SMALL,
        )
    with pytest.raises(ValueError, match="positive"):
        DuIN(n_chans=3, n_outputs=2, n_times=60, **{**_DUIN_SMALL, "patch_size": 0})
    with pytest.raises(ValueError, match="product of strides"):
        DuIN(n_chans=3, n_outputs=2, n_times=60, **{**_DUIN_SMALL, "strides": (3, 1)})
    model = DuIN(n_chans=3, n_outputs=2, n_times=60, **_DUIN_SMALL)
    with pytest.raises(ValueError, match="built for n_times=60 and got 40 samples"):
        model(torch.randn(1, 3, 40))


def test_duin_warns_off_the_pretraining_rate():
    with pytest.warns(UserWarning, match="1000 Hz"):
        DuIN(n_chans=3, n_outputs=2, n_times=60, sfreq=250, **_DUIN_SMALL)


def test_duin_from_pretrained_at_another_n_times(tmp_path):
    """Only the head is sized by n_times: the rest loads at any window."""
    pytest.importorskip("huggingface_hub")
    checkpoint = DuIN(n_chans=3, n_outputs=2, n_times=60, **_DUIN_SMALL)
    checkpoint.save_pretrained(tmp_path)
    with pytest.warns(UserWarning, match="head keeps its initialization"):
        model = DuIN.from_pretrained(tmp_path, n_times=100).eval()
    saved = checkpoint.state_dict()
    for k, v in model.state_dict().items():
        if not k.startswith(("head_hidden.", "final_layer.")):
            torch.testing.assert_close(v, saved[k], msg=k)
    with torch.no_grad():
        assert model(torch.randn(2, 3, 100)).shape == (2, 2)


_TEN_TWENTY = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "O2",
]


def _patch_models():
    return [
        (Labram, dict(n_chans=19, n_times=800, sfreq=200), 200),
        (Labram, dict(n_chans=19, n_times=800, sfreq=200, neural_tokenizer=False), 200),
        (CBraMod, dict(n_chans=19, n_times=800, sfreq=200), 200),
        (LUNA, dict(chs_info=_zuna_chs_info(), n_times=800, sfreq=200), 40),
        (ZUNA, dict(chs_info=_zuna_chs_info(), n_times=1024, **_ZUNA_SMALL), 32),
    ]


@pytest.mark.parametrize("cls,kwargs,patch_size", _patch_models())
def test_non_divisible_window_padded_by_default(cls, kwargs, patch_size):
    """A window that is not a multiple of patch_size pads (warning) and only
    raises with on_non_divisible="error"; the tokenizer adds no parameters."""
    kwargs = dict(kwargs, n_times=kwargs["n_times"] + 37, n_outputs=2)
    with pytest.warns(UserWarning, match="not divisible"):
        model = cls(**kwargs).eval()
    n_chans = kwargs.get("n_chans") or len(kwargs["chs_info"])
    x = torch.randn(1, n_chans, kwargs["n_times"])
    with torch.no_grad():
        out = model(x, ch_names=_TEN_TWENTY) if cls is Labram else model(x)
    assert torch.isfinite(out).all()
    assert not any("tokenizer" in k for k in model.state_dict())
    with pytest.raises(ValueError, match="divisible"):
        cls(**kwargs, on_non_divisible="error")


def test_cbramod_head_is_concrete_when_geometry_is_derived(tmp_path):
    """chs_info / input_window_seconds define the geometry as much as n_chans /
    n_times do: the head must be a real Linear, so the model saves and loads
    (a LazyLinear cannot be serialized before a forward pass)."""
    pytest.importorskip("huggingface_hub")
    chs = _zuna_chs_info()
    model = CBraMod(
        chs_info=chs, input_window_seconds=4.0, sfreq=200, n_outputs=2, n_layer=1
    )
    assert type(model.final_layer[1]) is nn.Linear  # LazyLinear subclasses Linear
    model.save_pretrained(tmp_path)
    loaded = CBraMod.from_pretrained(tmp_path)
    x = torch.randn(1, len(chs), 800)
    assert torch.allclose(model.eval()(x), loaded.eval()(x), atol=1e-5)
    # unknown geometry still falls back to a lazy head
    assert isinstance(CBraMod(n_outputs=2, n_layer=1).final_layer[1], nn.LazyLinear)
    # n_times alone (no channels) still reaches the tokenizer's divisibility check
    with pytest.raises(ValueError, match="divisible"):
        CBraMod(n_times=1001, n_outputs=2, n_layer=1, on_non_divisible="error")


def test_luna_attn_drop_is_used():
    model = LUNA(n_chans=4, n_outputs=2, n_times=256, attn_drop=0.3)
    assert all(block.attn.attn_drop.p == 0.3 for block in model.blocks)


def test_labram_warns_when_tokenizer_overrides_embed_dim():
    with pytest.warns(UserWarning, match="using embed_dim=104 instead"):
        model = Labram(n_chans=4, n_outputs=2, n_times=1000, patch_size=100)
    assert model.embed_dim == 104
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*instead of the given embed_dim")
        Labram(n_chans=4, n_outputs=2, n_times=1000)  # defaults agree


def test_labram_free_window_length_and_temporal_embedding_limit():
    names = list(LABRAM_CHANNEL_ORDER[:3])
    model = Labram(
        n_chans=3, n_outputs=2, n_times=600, num_layers=1, num_heads=4
    ).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 200), ch_names=names).shape == (2, 2)
        assert model(torch.randn(2, 3, 1200), ch_names=names).shape == (2, 2)
    with pytest.raises(ValueError, match="exceeding temporal_embedding capacity"):
        model(torch.randn(2, 3, 17 * 200), ch_names=names)


# Frozen pre-reuse expression from 3991b3e6. Never call candidate rotary helpers.
class _LunaRotaryBeforeReuse(_RotarySelfAttentionBlock):
    def _rotate_queries_or_keys(self, tensor: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(
            tensor.shape[-2], device=tensor.device, dtype=tensor.dtype
        )
        freqs = self.rotary_emb(positions)
        tensor.reshape(list(tensor.shape[:-1]) + [-1, 2])
        return luna_module.apply_rotary(tensor, freqs.cos(), freqs.sin()).to(
            tensor.dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv_proj(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q = self._rotate_queries_or_keys(q)
        k = self._rotate_queries_or_keys(k)
        attn = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            scale=self.scale,
        )
        return self.proj_drop(self.proj(attn.transpose(1, 2).flatten(2)))


@pytest.fixture(autouse=True)
def isolate_rotary_acceleration_state(request):
    if request.node.name.startswith("test_luna_rotary_"):
        request.getfixturevalue("acceleration_caller_state")


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_luna_rotary_frequency_gradient_parity(training, dtype):
    """Catch lost q or k frequency gradients, projection changes or detaching."""
    torch.manual_seed(913)
    old = _LunaRotaryBeforeReuse(32, num_heads=4).to(dtype).train(training)
    block = _RotarySelfAttentionBlock(32, num_heads=4).to(dtype).train(training)
    parameter = block.rotary_emb.freqs
    original_state = copy.deepcopy(old.state_dict())
    block.load_state_dict(original_state, strict=True)
    assert set(block.state_dict()) == set(original_state)
    assert block.rotary_emb.freqs is parameter
    assert not parameter.requires_grad
    old.rotary_emb.freqs.requires_grad_(True)
    parameter.requires_grad_(True)
    x = torch.randn(2, 9, 32, dtype=dtype, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    actual, expected = block(x), old(reference_x)
    cotangent = torch.randn_like(actual)
    actual.backward(cotangent)
    expected.backward(cotangent)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, reference_x.grad)
    for name, value in block.named_parameters():
        reference = dict(old.named_parameters())[name]
        assert value.grad is not None, name
        assert torch.isfinite(value.grad).all(), name
        torch.testing.assert_close(value.grad, reference.grad)
    assert parameter.grad.abs().sum() > 0
    assert block.rotary_emb.freqs is parameter
    assert set(block.state_dict()) == set(original_state)


@pytest.mark.parametrize("training", [False, True])
def test_luna_rotary_seeded_dropout_and_next_rng(training):
    """Sharing deterministic setup must not change dropout or RNG advancement."""
    old = _LunaRotaryBeforeReuse(
        32, num_heads=4, attn_drop=0.2, proj_drop=0.3
    ).train(training)
    block = _RotarySelfAttentionBlock(
        32, num_heads=4, attn_drop=0.2, proj_drop=0.3
    ).train(training)
    block.load_state_dict(old.state_dict(), strict=True)
    x = torch.randn(2, 7, 32)
    results = []
    for model in (old, block):
        model.rotary_emb.freqs.requires_grad_(True)
        xi = x.clone().requires_grad_()
        torch.manual_seed(714)
        out = model(xi)
        out.square().sum().backward()
        results.append((
            out, xi.grad, model.qkv_proj.weight.grad,
            model.proj.weight.grad, model.rotary_emb.freqs.grad, torch.rand(5),
        ))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(results[1][-1], results[0][-1], rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(1, 1, 32), (2, 7, 32), (2, 0, 32), (0, 7, 32)])
def test_luna_rotary_shape_boundaries(shape):
    """Keep empty-input reshape validation, singleton and strided behavior."""
    old = _LunaRotaryBeforeReuse(32, num_heads=4).eval()
    block = _RotarySelfAttentionBlock(32, num_heads=4).eval()
    block.load_state_dict(old.state_dict(), strict=True)
    x = torch.randn(*shape, 2)[..., 0]  # noncontiguous nonempty inputs
    if 0 in shape:
        with pytest.raises(RuntimeError, match="cannot reshape"):
            old(x)
        with pytest.raises(RuntimeError, match="cannot reshape"):
            block(x)
    else:
        torch.testing.assert_close(block(x), old(x), rtol=0, atol=0)


@pytest.mark.parametrize("dim,heads", [(30, 4), (12, 4)])
def test_luna_rotary_invalid_head_shapes(dim, heads):
    """Do not silently accept non-divisible or odd rotary head widths."""
    x = torch.randn(2, 7, dim)
    for cls in (_LunaRotaryBeforeReuse, _RotarySelfAttentionBlock):
        with pytest.raises(RuntimeError):
            cls(dim, num_heads=heads)(x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_luna_rotary_dtype(dtype):
    """Positions keep the input dtype; output equals the frozen expression."""
    old = _LunaRotaryBeforeReuse(32, num_heads=4).to(dtype).eval()
    block = _RotarySelfAttentionBlock(32, num_heads=4).to(dtype).eval()
    block.load_state_dict(old.state_dict(), strict=True)
    seen = []
    block.rotary_emb.register_forward_hook(lambda m, args, out: seen.append(args[0]))
    x = torch.randn(2, 17, 32, dtype=dtype)
    actual = block(x)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, old(x), rtol=0, atol=0)
    torch.testing.assert_close(seen[0], torch.arange(17, dtype=dtype))


def test_luna_rotary_hooks_and_fresh_tables_each_forward():
    """Module hooks remain active; changed frequencies cannot hit a stale cache."""
    old = _LunaRotaryBeforeReuse(32, num_heads=4).eval()
    block = _RotarySelfAttentionBlock(32, num_heads=4).eval()
    block.load_state_dict(old.state_dict(), strict=True)
    calls = []

    def candidate_hook(module, args, output):
        calls.append(args[0])
        return output + 0.125

    handle = block.rotary_emb.register_forward_hook(candidate_hook)
    reference_handle = old.rotary_emb.register_forward_hook(
        lambda module, args, output: output + 0.125
    )
    for length in (3, 11, 3):
        x = torch.randn(2, length, 32)
        torch.testing.assert_close(block(x), old(x), rtol=0, atol=0)
        with torch.no_grad():
            old.rotary_emb.freqs.add_(0.03)
            block.rotary_emb.freqs.add_(0.03)
    handle.remove()
    reference_handle.remove()
    assert len(calls) == 3


def test_luna_rotary_script_output():
    """Script the real block; compare to frozen eager and scripted expressions."""
    old = _LunaRotaryBeforeReuse(32, num_heads=4).eval()
    block = _RotarySelfAttentionBlock(32, num_heads=4).eval()
    block.load_state_dict(old.state_dict(), strict=True)
    scripted_old = torch.jit.script(old)
    scripted = torch.jit.script(block)
    for length in (1, 7, 13):
        x = torch.randn(2, length, 32)
        torch.testing.assert_close(scripted(x), old(x), rtol=0, atol=0)
        torch.testing.assert_close(scripted(x), scripted_old(x), rtol=0, atol=0)



@pytest.mark.parametrize("scripted", [False, True])
def test_luna_rotary_whole_model_checkpoint_and_output(scripted):
    """Load original whole-model keys strictly and exercise every encoder block."""
    kwargs = {
        "n_chans": 4, "n_times": 80, "n_outputs": 2, "patch_size": 20,
        "embed_dim": 64, "num_queries": 2, "depth": 2,
    }
    model = LUNA(**kwargs).eval()
    old = copy.deepcopy(model)
    for layer in old.blocks:
        current = layer.attn
        replacement = _LunaRotaryBeforeReuse(
            current.dim, current.num_heads, current.qkv_proj.bias is not None,
            current.scale, current.attn_drop.p, current.proj_drop.p,
        )
        replacement.load_state_dict(current.state_dict(), strict=True)
        layer.attn = replacement.eval()
    original_state = copy.deepcopy(old.state_dict())
    model.load_state_dict(original_state, strict=True)
    assert set(model.state_dict()) == set(original_state)
    x = torch.randn(2, 4, 80)
    locations = torch.randn(2, 4, 3)
    with torch.no_grad():
        expected = old(x, pos=locations)
        if scripted:
            old_script = torch.jit.script(old)
            model = torch.jit.script(model)
            torch.testing.assert_close(
                old_script(x, pos=locations), expected
            )
        actual = model(x, pos=locations)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
