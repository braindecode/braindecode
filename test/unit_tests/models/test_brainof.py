"""BrainOF against the authors' model, with padded channels, in half
precision, at initialization and with the re-hosted weights. The contracts
every model shares are in the common test files."""

import hashlib

import pytest
import torch

from braindecode.models import BrainOF

# A small model: 3 channels, 21 samples in patches of 8 (padded by 2 on the
# left and 1 on the right), so 3 x 3 tokens
_SMALL = dict(
    n_chans=3,
    n_times=21,
    patch_size=8,
    embed_dim=16,
    depth=2,
    sampler_depth=2,
    n_latents=4,
    num_heads=2,
    n_experts=3,
)


def _model(**kwargs):
    """A small model whose state-dict tensors, in the order of their names,
    are sines of their index: no random draw."""
    model = BrainOF(**{**_SMALL, **kwargs}).eval()
    model.load_state_dict(
        {
            key: (0.3 * torch.sin(0.7 * torch.arange(value.numel()) + i)).reshape(
                value.shape
            )
            for i, (key, value) in enumerate(sorted(model.state_dict().items()))
        }
    )
    return model


def _window():
    """A sine with a different offset per channel: (1, 3, 21)."""
    x = 5.0 * torch.sin(0.31 * torch.arange(63.0)).reshape(1, 3, 21)
    return x + torch.arange(3.0)[:, None]


# fmt: off
@pytest.mark.parametrize("kwargs, expected", [
    # DintTransformer(..., norm_layer=partial(RMSNorm, eps=1e-6))
    ({}, [
        0.06634, -0.024587, 0.018337, -0.041599, -0.17685, -0.236156, 0.009084,
        0.028601, 0.338802, 0.105983, -0.031866, 0.019048, -0.065193, -0.137826,
        -0.214871, 0.006474,
    ]),
    # DintTransformer(..., norm_layer=partial(RMSNorm, eps=0.1), mlp_ratio=2)
    ({"norm_eps": 0.1, "mlp_ratio": 2.0}, [
        0.063671, -0.016959, 0.005516, -0.071674, -0.162009, -0.113882, -0.017159,
        0.017254, 0.130099, 0.071049, -0.018374, 0.004834, -0.076548, -0.152897,
        -0.105886, -0.018055,
    ]),
], ids=["default", "widths"])
# fmt: on
def test_brainof_matches_the_reference(kwargs, expected):
    """The mean latent of the authors' ``DintTransformer`` (HanningGuo/BrainOF
    at 4b6f4e1) with the same weights, on the window that their
    ``DataTransform`` prepares: the expected values come from their code."""
    with torch.no_grad():
        features = _model(**kwargs)(_window(), return_features=True)["features"]
    assert features.shape == (1, 4, 16)  # latents, embed_dim
    torch.testing.assert_close(
        features.mean(dim=1)[0], torch.tensor(expected), rtol=0, atol=2e-6
    )


@pytest.mark.parametrize("padded", [2, 1, 0], ids=["last", "middle", "first"])
def test_brainof_padded_channels_leave_a_recording_unchanged(padded):
    """In a batch of a full recording and one with a padded channel among 3,
    ``ch_mask`` gives each the latents it gives alone, wherever the padding
    sits and whatever it holds, also in half precision; without the mask, it
    does not."""
    model = _model()
    x = torch.cat([_window(), _window().flip(-1)])
    mask = torch.ones(2, 3, dtype=torch.bool)
    mask[1, padded] = False
    with torch.no_grad():
        alone = torch.cat(
            [
                model(x[:1], return_features=True)["features"],
                model(x[1:, mask[1]], return_features=True)["features"],
            ]
        )
        unmasked = model(x, return_features=True)["features"]
        for padding in (0.0, float("nan"), 123.456):
            x[1, padded] = padding
            masked = model(x, return_features=True, ch_mask=mask)["features"]
            torch.testing.assert_close(masked, alone, rtol=0, atol=1e-6)
        half = model.half()(x.half(), return_features=True, ch_mask=mask)["features"]
    assert (unmasked[1] - alone[1]).abs().max() > 1e-3
    assert torch.isfinite(half).all()


def test_brainof_flat_channel_is_standardized_to_zero():
    """A channel without variance becomes zeros whatever its level, as in the
    authors' transform: the float32 mean of 2.7 or 123.456 over 21 samples is
    inexact. A larger ``standardize_eps`` shrinks the other channels."""
    model, x = _model(), _window()
    x[:, 1] = 0.0
    with torch.no_grad():
        expected = model(x, return_features=True)["features"]
        shrunk = _model(standardize_eps=10.0)(x, return_features=True)["features"]
        for level in (2.7, 123.456):
            x[:, 1] = level
            assert torch.equal(model(x, return_features=True)["features"], expected)
        model.standardize_eps = 10.0
        assert torch.equal(model(x, return_features=True)["features"], shrunk)
    assert (shrunk - expected).abs().max() > 1e-3


@pytest.mark.parametrize("scripted", [False, True], ids=["eager", "scripted"])
def test_brainof_routing_scores_stay_float32_under_autocast(scripted):
    """Under bfloat16 autocast the experts are chosen from float32 scores.
    The scores 1, 1.0015 and 1.003 are equal in bfloat16, where a small bias
    would then select the first expert; in float32 the last two are selected,
    and they are zero here."""
    moe = _model().encoder[0].mlp
    x = torch.zeros(1, 4, 16)
    x[..., 0] = 1.0
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.weight[:, 0] = torch.tensor([1.0, 1.0015, 1.003])
        moe.probs_correction_bias.copy_(torch.tensor([1e-4, 0.0, 0.0]))
        for parameter in [*moe.experts[1:].parameters(), *moe.shared_expert.parameters()]:
            parameter.zero_()
        assert moe.experts[0](x).any()
        if scripted:
            moe = torch.jit.script(moe)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert not moe(x).any()


def test_brainof_initialization():
    """With a zero layer scale every block is the identity: the features are
    the latents, RMS-normalized with ``norm_eps``, whatever the window. A zero
    ``head_init_scale`` gives a zero head, and ``reset_parameters`` brings a
    loaded checkpoint back to this state, routing bias included."""
    model = _model(
        n_outputs=2, layer_scale_init_value=0.0, head_init_scale=0.0, norm_eps=0.5
    )
    model.reset_parameters()
    with torch.no_grad():
        features = model(_window(), return_features=True)["features"]
        assert torch.equal(
            model(_window().flip(-1), return_features=True)["features"], features
        )
        latents = model.latents
        expected = latents * torch.rsqrt(latents.pow(2).mean(-1, keepdim=True) + 0.5)
        torch.testing.assert_close(features[0], expected)
        assert not model(_window()).any()
    state = model.state_dict()
    zeroed = [v for k, v in state.items() if "gamma_" in k or "correction_bias" in k]
    assert len(zeroed) == 12 and not any(v.any() for v in zeroed)


@pytest.mark.parametrize(
    "depths",
    [{"sampler_depth": 2, "depth": 1}, {"sampler_depth": 1, "depth": 2}],
    ids=["sampler", "encoder"],
)
def test_brainof_drop_path_grows_along_each_stack(depths):
    """Drop path goes from 0 in the first block of a stack to
    ``drop_path_prob`` in its last one. In training mode a recording whose
    last block is dropped, attention and experts, has the latents of the model
    without that block."""
    model = _model(**depths, drop_path_prob=0.9)
    shallow = BrainOF(**{**_SMALL, "sampler_depth": 1, "depth": 1})
    shallow.load_state_dict(
        {k: v for k, v in model.state_dict().items() if k in shallow.state_dict()}
    )
    x = _window().expand(8, -1, -1)
    torch.manual_seed(0)
    with torch.no_grad():
        without = shallow.eval()(x, return_features=True)["features"]
        evaluated = model(x, return_features=True)["features"]
        trained = model.train()(x, return_features=True)["features"]
    assert (evaluated - without).abs().max() > 1e-3
    assert (trained - without).abs().amax(dim=(1, 2)).lt(1e-6).any()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"depth": 0}, "depth must be positive, got 0"),
        ({"standardize_eps": 0.0}, "standardize_eps must be positive, got 0.0"),
        ({"embed_dim": 20}, r"embed_dim \(20\) must be a multiple of patch_size \(8\)"),
        ({"num_heads": 3}, r"embed_dim \(16\) must be a multiple .* num_heads \(12\)"),
        ({"n_active_experts": 1}, "n_active_experts must be between 2 and n_experts"),
        ({"n_active_experts": 4}, "n_active_experts must be between 2 and n_experts"),
        ({"patch_embed_kernel_sizes": (3, 2)}, "must be positive odd numbers"),
        ({"drop_path_prob": 1.0}, r"drop_path_prob must be in \[0, 1\), got 1.0"),
    ],
)
def test_brainof_rejects_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BrainOF(**{**_SMALL, **kwargs})


def test_brainof_warns_above_the_token_budget(recwarn):
    """More tokens than ``latent_position_offset`` warn at construction: 3
    channels x 3 patches = 9 tokens."""
    BrainOF(**_SMALL, latent_position_offset=9)
    assert not recwarn.list
    with pytest.warns(UserWarning, match="9 tokens .* latent_position_offset"):
        BrainOF(**_SMALL, latent_position_offset=8)


@pytest.mark.network
@pytest.mark.huggingface
def test_brainof_pretrained_matches_the_release():
    """The re-hosted encoder gives the features of ``brainof_base_50M_A22M.pth``
    (han-ning/Brain-OF-Base at 4ad20e72) in the authors' model."""
    pytest.importorskip("huggingface_hub")
    model = BrainOF.from_pretrained(
        "braindecode/brainof-base-pretrained",
        revision="90fba43d229fe5ed97767a28235e7930c43f9094",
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
    # window selects): the digest covers the names and bytes of all of them
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        if not key.startswith("final_layer"):
            digest.update(key.encode() + value.numpy().tobytes())
    assert digest.hexdigest() == (
        "22a2be5f01c268799e710c3172bed87d3a1ef823595c6bd90a0743852f1f3eae"
    )
