# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import pytest
import torch

from braindecode.models import NEDS

_SMALL = dict(embed_dim=16, n_layers=2, n_heads=2, n_times=12)


def _model(n_chans=6, n_outputs=2, **kwargs):
    torch.manual_seed(0)
    kwargs = {**_SMALL, **kwargs}
    return NEDS(n_chans=n_chans, n_outputs=n_outputs, **kwargs).eval()


def _inputs(batch=3, n_chans=6, n_times=12):
    g = torch.Generator().manual_seed(0)
    x = torch.poisson(torch.full((batch, n_chans, n_times), 0.8), generator=g)
    behavior = torch.rand(batch, 2, n_times, generator=g)
    labels = torch.stack(
        [torch.randint(n, (batch,), generator=g) for n in (2, 3)], dim=1
    )
    return x, behavior, labels


def _tensors(out):
    return [out[k] for k in ("log_rates", "behavior") if k in out] + list(
        out.get("label_logits", [])
    )


@pytest.mark.parametrize(
    "task, expected",
    [
        ("multimodal", {
            "log_rates": [[0.11464101, 0.12281544, 0.10983042], [-1.18357745, -1.18076841, -1.19333921]],
            "behavior": [[0.08979407, 0.11027027, 0.0829395], [-1.49092451, -1.4834417, -1.43124475]],
            "choice": [-0.39385027, -0.3554228], "block": [-0.18056092, -0.47234485, -0.41234308]}),
        ("decoding", {
            "behavior": [[0.54187504, 0.54143877, 0.54089988], [-1.79743677, -1.79958589, -1.79363731]]}),
    ],
)  # fmt: skip
def test_neds_matches_the_reference_implementation(task, expected):
    # printed by github.com/yzhang511/NEDS at 61d2ef6, in float64, for the same weights:
    # value i of the j-th tensor, by name, is sin(i + j) / 2
    model = _model(n_sessions=2, task=task, n_times=100).double()
    with torch.no_grad():
        for j, (_, p) in enumerate(sorted(model.named_parameters())):
            values = torch.arange(p.numel(), dtype=torch.float64) + j
            p.copy_((values.sin() / 2).view_as(p))
    # two trials of the second session, which has 4 of the 6 units
    x = (torch.arange(800) * 7 % 5).view(2, 4, 100).double()
    t = torch.arange(100, dtype=torch.float64)
    first = torch.stack([(t / 9).sin(), (t / 7).cos()]) / 2 + 0.5
    behavior, labels = (
        torch.stack([first, first.flip(0)]),
        torch.tensor([[1, 2], [0, 1]]),
    )
    hidden = torch.arange(1000).view(2, 5, 100) * 3 % 7 < 3
    hidden[:, 1:3] = torch.tensor([[True, False], [False, True]])[..., None]
    out = model.reconstruct(x, behavior, labels, hidden, torch.tensor([1, 1]))
    bins = [0, 60, 99]
    actual = {"behavior": out["behavior"][1][:, bins]}
    if task == "multimodal":
        actual["log_rates"] = out["log_rates"][1, [0, 3]][:, bins]
        actual["choice"], actual["block"] = (y[1] for y in out["label_logits"])
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        value = torch.tensor(value, dtype=torch.float64)
        torch.testing.assert_close(actual[key], value, rtol=0, atol=1e-7)


def test_neds_forward_decodes_from_the_spikes_only():
    model, (x, behavior, labels) = _model(), _inputs()
    hidden = torch.ones(3, 5, 12, dtype=torch.bool)
    hidden[:, 0] = False
    given = model.reconstruct(x, behavior, labels, hidden)["behavior"]
    torch.testing.assert_close(model(x), given)
    torch.testing.assert_close(model(x), model.reconstruct(x)["behavior"])
    features = model(x, return_features=True)["features"]
    assert features.shape == (3, 5, 12, 16)
    # behavior i is output i at its own tokens
    y = model.final_layer(features[:, 3:])
    torch.testing.assert_close(torch.stack([y[:, 0, :, 0], y[:, 1, :, 1]], 1), given)


def test_neds_hides_the_behavior_that_is_not_given():
    model, (x, behavior, labels) = _model(), _inputs()
    hidden = torch.zeros(3, 5, 12, dtype=torch.bool)
    assert not torch.allclose(
        model.reconstruct(x, behavior, labels)["behavior"], model(x)
    )
    for rows, kwargs in (
        ((1, 2), {"behavior": behavior}),
        ((3, 4), {"labels": labels}),
    ):
        mask = hidden.clone()
        mask[:, rows] = True
        out = _tensors(model.reconstruct(x, **kwargs))
        for a, b in zip(out, _tensors(model.reconstruct(x, behavior, labels, mask))):
            torch.testing.assert_close(a, b)


def test_neds_reads_the_visible_tokens_only():
    model, (x, behavior, labels) = _model(), _inputs()
    with torch.no_grad():
        model.mask_token.normal_()
    hidden = torch.zeros(3, 5, 12, dtype=torch.bool)
    hidden[:, 0, 4] = hidden[:, 1] = hidden[:, 4, 7] = True
    base = _tensors(model.reconstruct(x, behavior, labels, hidden))
    # (modality, bin, is it read?)
    for modality, t, read in (
        (0, 4, 0),
        (0, 5, 1),
        (1, 0, 0),
        (2, 0, 1),
        (4, 7, 0),
        (4, 6, 1),
        (3, 7, 1),
    ):
        inputs = [x.clone(), behavior.clone(), labels.clone()]
        if modality == 0:
            inputs[0][:, 2, t] += 1
        elif modality < 3:
            inputs[2][:, modality - 1] += 1
        else:
            inputs[1][:, modality - 3, t] += 1
        out = _tensors(model.reconstruct(*inputs, hidden))
        same = all(torch.allclose(a, b, atol=1e-7) for a, b in zip(out, base))
        assert same is not bool(read), (modality, t)


@pytest.mark.parametrize("task", ["multimodal", "decoding"])
def test_neds_ch_mask_matches_each_recording_alone(task):
    model, (x, behavior, labels) = _model(task=task), _inputs()
    ch_mask = torch.arange(6)[None] < torch.tensor([6, 4, 4])[:, None]
    noisy = x.masked_fill(~ch_mask[..., None], float("nan"))
    out = model.reconstruct(noisy, behavior, labels, ch_mask=ch_mask)
    alone = model.reconstruct(x[1:, :4], behavior[1:], labels[1:])
    torch.testing.assert_close(out["behavior"][1:], alone["behavior"])
    if task == "multimodal":
        torch.testing.assert_close(out["log_rates"][1:, :4], alone["log_rates"])
    torch.testing.assert_close(model(noisy, ch_mask=ch_mask)[1:], model(x[1:, :4]))
    # missing is not silent
    silent = x[1:].masked_fill(~ch_mask[1:, :, None], 0.0)
    assert not torch.allclose(model(silent), model(x[1:, :4]))


@pytest.mark.parametrize("task", ["multimodal", "decoding"])
def test_neds_sessions_have_their_own_parameters(task):
    model, (x, behavior, labels) = _model(n_sessions=4, task=task), _inputs()
    ids = torch.tensor([3, 0, 3])
    out = _tensors(model.reconstruct(x, behavior, labels, session_ids=ids))
    for i in range(3):
        rows = slice(i, i + 1)
        one = model.reconstruct(
            x[rows], behavior[rows], labels[rows], session_ids=ids[rows]
        )
        for a, b in zip(out, _tensors(one)):
            torch.testing.assert_close(a[rows], b)
    sum(y.square().sum() for y in out).backward()
    layers = [m.layers for m in model.modules() if type(m).__name__ == "SessionLayers"]
    assert len(layers) == {"multimodal": 5 + 4, "decoding": 1 + 3}[task]
    for sessions in layers:
        for i, layer in enumerate(sessions):
            assert all((p.grad is None) == (i in (1, 2)) for p in layer.parameters())
    used = model.session_embedding.weight.grad.abs().amax(1) > 0
    assert used.view(-1, 4).tolist() == [[True, False, False, True]] * model.n_tokenized
    with pytest.raises(ValueError, match="session_ids is required"):
        model.reconstruct(x, behavior, labels)


def test_neds_mask():
    model = _model(n_times=2000)
    torch.manual_seed(0)
    drawn = {
        s: model.mask(4, 0.2, schemes=(s,))
        for s in ("encode", "decode", "spikes", "behavior", "both")
    }
    for mask in drawn.values():
        assert mask.shape == (4, 5, 2000)
        assert torch.equal(mask, mask[:1].expand_as(mask))  # shared by the trials
    shares = {s: m[0].float().mean(1) for s, m in drawn.items()}
    ones = torch.ones(5)
    spikes = torch.tensor([1.0, 0, 0, 0, 0])
    expected = {
        "encode": spikes,
        "decode": 1 - spikes,
        "spikes": 0.2 * spikes,
        "behavior": 0.2 * (1 - spikes),
        "both": 0.2 * ones,
    }
    for scheme, share in expected.items():
        torch.testing.assert_close(shares[scheme], share, rtol=0, atol=0.04)
    both, behavior = drawn["both"][0], drawn["behavior"][0]
    assert torch.equal(both, both[:1].expand_as(both))
    assert not torch.equal(behavior[1], behavior[2])
    # one scheme per trial, each as likely
    kinds = model.mask(500)[..., :].float().mean(-1)
    n_encode = (kinds[:, 0] == 1).sum()
    assert 70 < n_encode < 130


@pytest.mark.parametrize("task", ["multimodal", "decoding"])
def test_neds_reset_head_keeps_the_other_modalities(task):
    model, (x, _, _) = _model(task=task, n_sessions=2), _inputs()
    ids = torch.tensor([1, 0, 1])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.reset_head(3)
    assert model(x, ids).shape == (3, 3, 12)
    assert not any(m.training for m in model.modules())
    fresh = _model(n_outputs=3, task=task, n_sessions=2).state_dict()
    after = model.state_dict()
    assert {k: v.shape for k, v in after.items()} == {
        k: v.shape for k, v in fresh.items()
    }
    rows = {
        "modality_embedding.weight": 3,
        "time_embedding.weight": 36,
        "session_embedding.weight": 6,
    }
    for name, old in before.items():
        if name.startswith(("final_layer", "embedders.3", "embedders.4")):
            continue
        n = rows[name] if name in rows and task == "multimodal" else len(old)
        torch.testing.assert_close(after[name][:n], old[:n], rtol=0, atol=0)


def test_neds_without_labels():
    model, (x, behavior, labels) = _model(n_classes=()), _inputs()
    out = model.reconstruct(x, behavior)
    assert out["label_logits"] == [] and out["behavior"].shape == (3, 2, 12)
    given = model.reconstruct(x, behavior, labels[:, :0])
    torch.testing.assert_close(out["behavior"], given["behavior"])


def test_neds_scales_the_initial_weights():
    model = _model(n_layers=3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model._init_parameters()
    gain = 0.67 * 3 ** (-1 / 4)
    for name, value in model.state_dict().items():
        scale = torch.ones(len(value))
        if name.endswith("attn.qkv.weight"):
            scale[32:] = gain * 2**0.5  # the values, after the queries and keys
        elif (
            name.startswith("layers") and name.endswith("weight") and "norm" not in name
        ):
            scale *= gain
        scale = scale.view(-1, *[1] * (value.ndim - 1))
        torch.testing.assert_close(value, before[name] * scale)
    assert not model.mask_token.any()
    weights = model.label_layers[0].layers[0].bin_weights  # uniform in [0, 1]
    assert 0 <= weights.min() < 0.3 and 0.7 < weights.max() <= 1


def test_neds_dropouts():
    model = _model(n_layers=1, drop_prob=0.3, drop_prob_embedding=0.1)
    probs = {
        name: m.p
        for name, m in model.named_modules()
        if isinstance(m, torch.nn.Dropout) and m.p > 0
    }
    assert probs == {
        "dropout": 0.1,
        "layers.0.attn.attn_drop": 0.3,
        "layers.0.attn.proj.0": 0.3,
        "layers.0.mlp.4": 0.3,
    }


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(embed_dim=18), "embed_dim"),  # an odd head width
        (dict(mlp_ratio=0.01), "mlp_ratio"),
    ],
)
def test_neds_rejects_invalid_sizes(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _model(**kwargs)
