"""BrainOF: the numbers of the authors' model, the tokenization, the token
budget, the argument checks and the re-hosted weights."""

import hashlib

import pytest
import torch
from torch import nn

from braindecode.models import BrainOF

# A small model: 3 channels, 20 samples in patches of 8, so 3 x 3 tokens
_SMALL = dict(
    n_chans=3,
    n_times=20,
    patch_size=8,
    embed_dim=16,
    depth=2,
    sampler_depth=2,
    n_latents=4,
    num_heads=2,
    n_experts=3,
    n_active_experts=2,
)


def _window():
    """A sine with a different offset per channel: (1, 3, 20)."""
    x = 5.0 * torch.sin(0.31 * torch.arange(60.0)).reshape(1, 3, 20)
    return x + torch.arange(3.0)[:, None]


def _formula_weights(model):
    """Every tensor of the state dict from a sine of its index, the tensors in
    the order of their names: no random draw."""
    return {
        key: (0.3 * torch.sin(0.7 * torch.arange(value.numel()) + i)).reshape(
            value.shape
        )
        for i, (key, value) in enumerate(sorted(model.state_dict().items()))
    }


# fmt: off
_REFERENCE = {
    # DintTransformer(..., norm_layer=partial(RMSNorm, eps=1e-6))
    "default": ({}, [
        0.017818, -0.002277, -0.051573, -0.07785, -0.164929, -0.047864, 0.080728,
        0.385405, 0.288795, 0.045559, -0.005578, -0.075918, -0.044165, -0.102778,
        -0.030241, 0.058356,
    ]),
    # DintTransformer(..., norm_layer=partial(RMSNorm, eps=0.1), mlp_ratio=2)
    "widths": ({"norm_eps": 0.1, "mlp_ratio": 2.0}, [
        0.029398, -0.001447, -0.055861, -0.152479, -0.122136, -0.017786, 0.051626,
        0.165696, 0.083324, 0.029638, -0.00339, -0.059633, -0.136412, -0.111929,
        -0.015155, 0.047445,
    ]),
}
# fmt: on


@pytest.mark.parametrize("case", list(_REFERENCE))
def test_brainof_matches_the_reference(case):
    """The mean latent of the authors' ``DintTransformer`` (HanningGuo/BrainOF
    at 4b6f4e1) with the same weights, on the window that their
    ``DataTransform`` prepares: the expected values come from their code."""
    kwargs, expected = _REFERENCE[case]
    model = BrainOF(**_SMALL, **kwargs).eval()
    model.load_state_dict(_formula_weights(model), strict=True)
    with torch.no_grad():
        features = model(_window(), return_features=True)["features"]
    assert features.shape == (1, 4, 16)  # latents, embed_dim
    torch.testing.assert_close(
        features.mean(dim=1)[0], torch.tensor(expected), rtol=0, atol=2e-6
    )


def test_brainof_standardizes_then_pads_both_sides():
    """Each channel is z-scored over the window, then zero-padded to whole
    patches with the odd sample on the left: 20 samples in patches of 8 take 2
    zeros on each side, and 21 samples take 2 on the left and 1 on the right."""
    model = BrainOF(**_SMALL).eval()
    seen = []
    model.patch_embed.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    for n_times, left, right in ((20, 2, 2), (21, 2, 1)):
        x = 3.0 * torch.randn(2, 3, n_times) + 7.0
        with torch.no_grad():
            model(x, return_features=True)
        # (batch, 1, channels * patches, patch) -> (batch, channels, padded time)
        padded = seen.pop().reshape(2, 3, 24)
        zscore = (x - x.mean(-1, keepdim=True)) / (
            x.std(-1, keepdim=True, correction=0) + 1e-8
        )
        assert not padded[..., :left].any() and not padded[..., 24 - right :].any()
        torch.testing.assert_close(padded[..., left : 24 - right], zscore)


@pytest.mark.parametrize("padded", [2, 1, 0], ids=["last", "middle", "first"])
def test_brainof_padded_channels_leave_a_recording_unchanged(padded):
    """With ``ch_mask``, a recording with one padded channel among 3 gives the
    latents it gives alone, wherever the padding sits and whatever it holds;
    without the mask, it does not."""
    model = BrainOF(**_SMALL).eval()
    model.load_state_dict(_formula_weights(model), strict=True)
    x = _window()
    mask = torch.ones(1, 3, dtype=torch.bool)
    mask[0, padded] = False
    with torch.no_grad():
        alone = model(x[:, mask[0]], return_features=True)["features"]
        unmasked = model(x, return_features=True)["features"]
        for padding in (0.0, float("nan"), 5.0):
            x[:, padded] = padding
            masked = model(x, return_features=True, ch_mask=mask)["features"]
            torch.testing.assert_close(masked, alone, rtol=0, atol=1e-6)
    assert (unmasked - alone).abs().max() > 0.01


def test_brainof_flat_channel_is_standardized_to_zero():
    """A channel without variance becomes zeros whatever its level, as in the
    authors' transform, also in half precision where the floor of the
    standard deviation underflows."""
    model = BrainOF(**_SMALL).eval()
    x = _window()
    x[:, 1] = 0.0
    with torch.no_grad():
        expected = model(x, return_features=True)["features"]
        for level in (2.7, 123.456):  # their float32 mean over 20 samples is inexact
            x[:, 1] = level
            assert torch.equal(model(x, return_features=True)["features"], expected)
        half = model.half()(x.half(), return_features=True)["features"]
    assert torch.isfinite(half).all()


@pytest.mark.parametrize("scripted", [False, True], ids=["eager", "scripted"])
def test_brainof_routing_scores_stay_float32_under_autocast(scripted):
    """Under bfloat16 autocast the experts are chosen from float32 scores.
    The scores 1, 1.001 and 1.002 are equal in bfloat16; in float32 the two
    best experts are the last two, and only the last one has an output."""
    model = BrainOF(**_SMALL).eval()
    moe = model.encoder[0].mlp
    if scripted:
        moe = torch.jit.script(moe)
    x = torch.zeros(1, 4, 16)
    x[..., 0] = 1.0
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.weight[:, 0] = torch.tensor([1.0, 1.001, 1.002])
        for parameter in [
            *moe.experts[:2].parameters(),
            *moe.shared_expert.parameters(),
        ]:
            parameter.zero_()
        expected = moe(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            routed = moe(x)
    scale = expected.abs().max().item()
    assert scale > 0
    torch.testing.assert_close(routed.float(), expected, rtol=0, atol=0.05 * scale)


@pytest.mark.parametrize(
    "kwargs",
    [{"standardize_eps": 10.0}, {"activation": nn.Tanh}],
    ids=["standardize_eps", "activation"],
)
def test_brainof_parameter_reaches_the_features(kwargs):
    """With the same weights, another value of the parameter gives other
    features."""
    features = []
    for extra in ({}, kwargs):
        model = BrainOF(**_SMALL, **extra).eval()
        model.load_state_dict(_formula_weights(model), strict=True)
        with torch.no_grad():
            features.append(model(_window(), return_features=True)["features"])
    assert (features[0] - features[1]).abs().max() > 0.01


def test_brainof_zero_layer_scale_gives_the_normalized_latents():
    """With a zero layer scale every block is the identity: the features do
    not depend on the window, and are the latents RMS-normalized with
    ``norm_eps``."""
    model = BrainOF(**_SMALL, layer_scale_init_value=0.0, norm_eps=0.5).eval()
    with torch.no_grad():
        features = model(_window(), return_features=True)["features"]
        other = model(_window().flip(-1), return_features=True)["features"]
        latents = model.latents
        expected = latents * torch.rsqrt(latents.pow(2).mean(-1, keepdim=True) + 0.5)
    assert torch.equal(features, other)
    torch.testing.assert_close(features[0], expected)
    scales = [v for k, v in model.state_dict().items() if "gamma_" in k]
    assert len(scales) == 8 and not any(scale.any() for scale in scales)


def test_brainof_init_stds_scale_the_initial_weights():
    """``init_std`` bounds the Linear and Conv2d weights and a zero
    ``lambda_init_std`` gives zero lambdas: a draw is within 1000 standard
    deviations."""
    state = BrainOF(**_SMALL, init_std=1e-12, lambda_init_std=0.0).state_dict()
    for key in ("patch_embed.0.weight", "encoder.0.attn.qkv.weight"):
        assert state[key].abs().max() < 1e-9
    for key in ("arness.0.attn.lambda_qk", "encoder.1.attn.lambda_qk"):
        assert not state[key].any()
    # Weights are drawn within 2 of zero; the outputs of the second encoder
    # block are divided by sqrt(2 * 2) = 2
    state = BrainOF(**_SMALL, init_std=10.0).state_dict()
    for key in ("encoder.1.attn.proj.weight", "encoder.1.mlp.experts.0.3.weight"):
        assert 0.5 < state[key].abs().max() <= 1.0


def test_brainof_sizes_follow_their_parameters():
    """The hidden width of an expert, int(2 * (4 * 16 // 2) / 3) = 21, is
    rounded up to ``ffn_multiple_of``; the patch embedding has
    ``patch_embed_depth`` convolutions of ``patch_embed_kernel_size`` samples,
    four layers apart."""
    for multiple, width in ((32, 32), (8, 24)):
        state = BrainOF(**_SMALL, ffn_multiple_of=multiple).state_dict()
        assert state["encoder.0.mlp.experts.0.3.weight"].shape == (16, width)
    state = BrainOF(
        **_SMALL, patch_embed_depth=2, patch_embed_kernel_size=5
    ).state_dict()
    convolutions = [
        key for key in state if key.startswith("patch_embed.") and state[key].ndim == 4
    ]
    assert convolutions == ["patch_embed.0.weight", "patch_embed.4.weight"]
    assert state["patch_embed.4.weight"].shape == (2, 2, 1, 5)


def test_brainof_head_init_scale_scales_the_initial_head():
    """``head_init_scale=0`` gives a zero head: the model outputs zeros."""
    model = BrainOF(**_SMALL, n_outputs=2, head_init_scale=0.0).eval()
    assert not model(torch.randn(2, 3, 20)).any()


def test_brainof_drop_path_grows_along_each_stack():
    """Drop path goes linearly from 0 in the first block of the sampler and of
    the encoder to ``drop_path_prob`` in their last block."""
    model = BrainOF(**{**_SMALL, "depth": 3}, drop_path_prob=0.2)
    for stack, expected in (
        (model.arness, [0.0, 0.2]),
        (model.encoder, [0.0, 0.1, 0.2]),
    ):
        rates = [getattr(block.drop_path, "drop_prob", 0.0) for block in stack]
        assert rates == pytest.approx(expected)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"patch_size": 0}, "patch_size must be at least 1, got 0"),
        ({"depth": 0}, "depth must be at least 1, got 0"),
        ({"sampler_depth": 0}, "sampler_depth must be at least 1, got 0"),
        ({"n_latents": 0}, "n_latents must be at least 1, got 0"),
        ({"num_heads": 0}, "num_heads must be at least 1, got 0"),
        ({"n_experts": 0}, "n_experts must be at least 1, got 0"),
        ({"ffn_multiple_of": 0}, "ffn_multiple_of must be at least 1, got 0"),
        ({"patch_embed_depth": 0}, "patch_embed_depth must be at least 1, got 0"),
        ({"embed_dim": 20}, r"embed_dim \(20\) must be a positive multiple of patch"),
        ({"embed_dim": 0}, r"embed_dim \(0\) must be a positive multiple of patch"),
        ({"num_heads": 3}, r"embed_dim \(16\) must be a multiple of 4 \* num_heads"),
        ({"n_active_experts": 1}, "n_active_experts must be between 2 and n_experts"),
        ({"n_active_experts": 4}, "n_active_experts must be between 2 and n_experts"),
        ({"patch_embed_kernel_size": 2}, "patch_embed_kernel_size must be a positive"),
        ({"patch_embed_kernel_size": 0}, "patch_embed_kernel_size must be a positive"),
        ({"mlp_ratio": 0.0}, "mlp_ratio must be positive, got 0.0"),
        (
            {"mlp_ratio": 0.2},
            r"embed_dim \(16\) must be at least 2 \* n_active_experts \(4\)",
        ),
        ({"sampler_rotary_base": 0.0}, "sampler_rotary_base must be positive, got 0.0"),
        ({"init_std": 0.0}, "init_std must be positive, got 0.0"),
        ({"encoder_rotary_base": -1.0}, "encoder_rotary_base must be positive"),
    ],
)
def test_brainof_rejects_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BrainOF(**{**_SMALL, **kwargs})


@pytest.mark.network
@pytest.mark.huggingface
def test_brainof_pretrained_matches_the_release():
    """The re-hosted encoder gives the features of ``brainof_base_50M_A22M.pth``
    (han-ning/Brain-OF-Base at 4ad20e72) in the authors' model."""
    pytest.importorskip("huggingface_hub")
    model = BrainOF.from_pretrained(
        "braindecode/brainof-base-pretrained",
        revision="REHOST_PENDING",
        n_chans=19,
        n_times=2000,
        n_outputs=2,
    ).eval()
    x = torch.arange(19 * 2000.0).reshape(1, 19, 2000).mul(0.05).sin()
    with torch.no_grad():
        features = model(x, return_features=True)["features"]
    assert features.shape == (1, 128, 256)  # latents, embed_dim
    expected = torch.tensor([0.05431, 0.014933, -0.080983, -0.009981, -0.135605])
    torch.testing.assert_close(features.mean(dim=1)[0, :5], expected, rtol=0, atol=1e-5)
    # The features do not see every tensor (an expert that no latent of this
    # window selects): the digest covers the names and bytes of the 483
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        if not key.startswith("final_layer"):
            digest.update(key.encode() + value.numpy().tobytes())
    assert digest.hexdigest() == (
        "484902b7823ed18c8b8626614a6715b365d981c2b667460fc13d4a5fe3921b07"
    )
