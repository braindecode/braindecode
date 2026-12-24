# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import pytest
import torch

from braindecode.models import NDT3

_SMALL = dict(
    patch_size=4, embed_dim=16, n_layers=2, n_heads=2, max_count=6, max_n_space=3,
    max_n_outputs=4, n_space_embeddings=14,
)  # fmt: skip


def _model(n_chans=10, n_outputs=2, **kwargs):
    torch.manual_seed(0)
    kwargs = {**_SMALL, **kwargs}
    return NDT3(n_chans=n_chans, n_outputs=n_outputs, n_times=12, **kwargs).eval()


def _spikes(batch=2, n_chans=10, n_times=12):
    g = torch.Generator().manual_seed(0)
    return torch.poisson(torch.full((batch, n_chans, n_times), 0.8), generator=g)


def _changed(a, b, dim):
    return ((a - b).abs().amax(dim=dim) > 1e-6).tolist()


def test_ndt3_matches_the_reference_implementation():
    # printed by github.com/joel99/ndt3 at 877f9f5, in float64, for the same weights:
    # value i of the j-th tensor, by name, is sin(i + j); its readout is a single row
    model = _model(mlp_ratio=8.0, drop_prob=0.0).double()
    with torch.no_grad():
        for j, (name, p) in enumerate(sorted(model.named_parameters())):
            one = p[:1] if name.startswith("final_layer.") else p
            values = torch.arange(one.numel(), dtype=torch.float64) + j
            p.copy_(values.sin().view_as(one))
    x = (torch.arange(50.0).view(1, 10, 5) * 7 % 5).double()
    behavior = torch.arange(10.0, dtype=torch.float64).sin().view(1, 2, 5)
    expected = {
        "hidden": [
            [12.03328776, 12.08141642, 12.14038179, 12.12153186, 11.98730090],
            [6.54806480, 6.27487510, 6.21904096, 6.21568319, 6.23527360],
        ],
        "given": [
            [12.03328776, 12.07922302, 12.13864523, 12.12832499, 11.99149277],
            [7.58998486, 9.55385061, 9.46990071, 7.33566127, 4.93618660],
        ],
        # bin 3, patch 1, unit 2, without behavior
        "logits": [
            -6.75629003, 6.31103988, -7.58126470, 8.65852082,
            -6.26745020, 5.85220173, -4.96790058,
        ],
    }  # fmt: skip
    hidden = model(x, return_counts=True)
    actual = {
        "hidden": hidden["behavior"][0],
        "given": model(x, behavior=behavior)[0],
        "logits": hidden["count_logits"][0, 3, 1, 2],
    }
    for name, value in expected.items():
        value = torch.tensor(value, dtype=torch.float64)
        torch.testing.assert_close(actual[name], value, rtol=0, atol=1e-7, msg=name)


def test_ndt3_builds_without_outputs():
    features = _model(n_outputs=None)(_spikes(), return_features=True)["features"]
    assert features.shape == (2, 12, 1, 16)


def test_ndt3_reads_out_each_output_at_its_own_position():
    model, x = _model(n_outputs=3), _spikes()
    features = model(x, return_features=True)["features"]
    weight, bias = model.final_layer.weight, model.final_layer.bias
    assert weight.shape == (3, 16)
    expected = torch.einsum("btoe,oe->bot", features, weight) + bias[:, None]
    torch.testing.assert_close(model(x), expected)


def test_ndt3_behavior_reads_the_past_and_present_bins_only():
    model, x = _model(), _spikes()
    later = x.clone()
    later[:, 0, 7] += 1
    out = model(x)
    assert out.shape == (2, 2, 12)
    assert _changed(model(later), out, (0, 1)) == [t >= 7 for t in range(12)]


def test_ndt3_counts_are_predicted_from_the_earlier_patches():
    model, x = _model(), _spikes()
    logits = model(x, return_counts=True)["count_logits"]
    assert logits.shape == (2, 12, 3, 4, 7)
    # unit 5 is in patch 1: bin 7 patch 1 must not change, bin 7 patch 2 must
    other = x.clone()
    other[:, 5, 7] += 1
    moved = model(other, return_counts=True)["count_logits"]
    expected = [3 * t + s > 3 * 7 + 1 for t in range(12) for s in range(3)]
    assert _changed(moved.flatten(1, 2), logits.flatten(1, 2), (0, 2, 3)) == expected


def test_ndt3_given_behavior_reaches_the_later_tokens_only():
    model, x = _model(), _spikes()
    behavior = torch.randn(2, 2, 12, generator=torch.Generator().manual_seed(1))
    out = model(x, behavior=behavior)
    other = behavior.clone()
    other[:, 0, 7] += 1
    moved = model(x, behavior=other)
    assert _changed(moved[:, 0], out[:, 0], 0) == [t > 7 for t in range(12)]
    assert _changed(moved[:, 1], out[:, 1], 0) == [t >= 7 for t in range(12)]
    # hidden values are not read, and hiding all of them is decoding
    mask = torch.ones_like(behavior, dtype=torch.bool)
    mask[:, 0, 7] = False
    torch.testing.assert_close(
        model(x, behavior=other, behavior_mask=mask),
        model(x, behavior=behavior, behavior_mask=mask),
        rtol=0,
        atol=0,
    )
    hidden = model(x, behavior=behavior, behavior_mask=torch.zeros_like(mask))
    torch.testing.assert_close(hidden, model(x), rtol=0, atol=0)


def test_ndt3_last_layer_returns_its_feed_forward_output():
    model, x = _model(), _spikes()
    with torch.no_grad():
        model.layers[-1].fc2.weight.zero_()
        model.layers[-1].fc2.bias.fill_(3.0)
    features = model(x, return_features=True)["features"]
    assert features.shape == (2, 12, 2, 16)
    assert (features == 3.0).all()


def test_ndt3_places_patches_and_outputs_in_the_space_table():
    model, x = _model(n_outputs=3), _spikes()
    model(x).square().sum().backward()
    used = model.space_embedding.weight.grad.abs().sum(1) > 0
    # 0 null, 1-4 phase, 5-7 patches, 8 return, 9-12 outputs (3 of 4), 13 free
    assert used.nonzero().flatten().tolist() == [5, 6, 7, 9, 10, 11]


def test_ndt3_clips_the_embedded_counts():
    model, x = _model(), _spikes()
    x[0, 0, 5] = 5  # max_count - 1
    capped = model(x)
    x[0, 0, 5] = 60
    torch.testing.assert_close(model(x), capped, rtol=0, atol=0)
    x[0, 0, 5] = 4
    assert not torch.allclose(model(x), capped)


def test_ndt3_patchify_pads_the_last_patch_with_zeros():
    x = _spikes() + 1
    counts, missing = _model().patchify(x)
    assert counts.shape == (2, 12, 3, 4)
    assert missing is None
    assert torch.equal(counts[:, 3, 2, :2], x[:, 8:, 3].long())
    assert (counts[:, :, 2, 2:] == 0).all()


def test_ndt3_ch_mask_matches_each_recording_alone():
    # 10 units, and 3 units: the second recording has two patches without a unit
    model, x = _model(), _spikes()
    behavior = torch.randn(2, 2, 12, generator=torch.Generator().manual_seed(1))
    ch_mask = torch.arange(10)[None] < torch.tensor([10, 3])[:, None]
    noisy = x.masked_fill(~ch_mask[..., None], 3.0)
    noisy[1, 9] = float("nan")
    out = model(noisy, behavior=behavior, ch_mask=ch_mask, return_counts=True)
    for i, n in enumerate((10, 3)):
        alone = model(x[i : i + 1, :n], behavior[i : i + 1], return_counts=True)
        torch.testing.assert_close(out["behavior"][i : i + 1], alone["behavior"])
        n_space = alone["count_logits"].shape[2]
        torch.testing.assert_close(
            out["count_logits"][i : i + 1, :, :n_space], alone["count_logits"]
        )


def test_ndt3_rotary_base_and_activation_are_used():
    x = _spikes()
    for kwargs in (dict(rotary_base=100.0), dict(activation=torch.nn.GELU)):
        assert not torch.allclose(_model(**kwargs)(x), _model()(x), atol=1e-6, rtol=0)


def test_ndt3_rounds_and_drops_as_documented():
    model, x = _model(drop_prob=0.5), _spikes()
    torch.testing.assert_close(model(x + 0.4), model(x), rtol=0, atol=0)
    torch.testing.assert_close(model(x - 0.4), model(x), rtol=0, atol=0)
    # each dropout alone changes the output from draw to draw: tokens, attention
    # weights, attention output (the first feed-forward is silenced)
    model.train()
    with torch.no_grad():
        model.layers[0].fc2.weight.zero_()
        model.layers[0].fc2.bias.zero_()
    for rates in ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)):
        model.dropout.p = rates[0]
        for layer in model.layers:
            layer.drop_prob, layer.dropout.p = rates[1:]
        assert not torch.allclose(model(x), model(x)), rates


def test_ndt3_drops_the_feed_forward_output():
    model, x = _model(drop_prob=0.5).train(), _spikes()
    model.dropout.p = 0.0
    with torch.no_grad():
        for layer in model.layers:  # no attention: its dropouts change nothing
            layer.projection.weight.zero_()
            layer.projection.bias.zero_()
    assert not torch.allclose(model(x), model(x))
    model.layers[0].dropout.p = 0.0
    torch.testing.assert_close(model(x), model(x), rtol=0, atol=0)


def test_ndt3_reset_head_changes_the_number_of_behavior_tokens():
    model, x = _model(), _spikes()
    model.reset_head(4)
    assert model(x).shape == (2, 4, 12)
    assert model.get_config()["n_outputs"] == 4
    assert model.final_layer.weight.shape == (4, 16)
    with pytest.raises(ValueError, match="max_n_outputs"):
        model.reset_head(5)
    assert model.n_outputs == 4


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(patch_size=0),
        dict(embed_dim=18),  # not a multiple of patch_size
        dict(embed_dim=0),
        dict(n_heads=0),
        dict(n_heads=16),  # one feature per head: no rotary pair
        dict(n_layers=0),
        dict(mlp_ratio=0.0),
        dict(max_count=0),
        dict(max_n_space=2),  # 8 units
        dict(max_n_space=0),
        dict(max_n_outputs=1),  # below n_outputs
        dict(max_n_outputs=0),
        dict(n_space_embeddings=12),  # 3 + 2 * 4 + 2 = 13
        dict(rotary_base=0.0),
    ],
)
def test_ndt3_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        _model(**kwargs)


def test_ndt3_rejects_invalid_inputs():
    model, x = _model(), _spikes()
    with pytest.raises(ValueError, match="at most 12 channels"):
        model(_spikes(n_chans=13))
    with pytest.raises(ValueError, match="behavior must have shape"):
        model(x, behavior=torch.zeros(2, 12, 2))
    with pytest.raises(ValueError, match="needs behavior"):
        model(x, behavior_mask=torch.ones(2, 2, 12, dtype=torch.bool))
