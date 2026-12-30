# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import pytest
import torch

from braindecode.models import MtM

_SMALL = dict(embed_dim=16, n_layers=2, n_heads=2, n_times=12)
_NETS = [dict(read_in_dim=5), dict(patch_size=4)]


def _model(n_chans=10, **kwargs):
    torch.manual_seed(0)
    kwargs = {**_SMALL, **kwargs}
    return MtM(n_chans=n_chans, n_outputs=3, **kwargs).eval()


def _spikes(batch=2, n_chans=10, n_times=12):
    g = torch.Generator().manual_seed(0)
    return torch.poisson(torch.full((batch, n_chans, n_times), 0.8), generator=g)


@pytest.mark.parametrize(
    "kwargs, n_units, session, scheme, first_unit, last_unit",
    [
        (dict(n_chans=6, read_in_dim=5), 6, 0, "causal",
         [-1.19025192, -1.18434255, -1.23008606], [-1.07357218, -1.0641517, -0.97105289]),
        (dict(n_chans=6, read_in_dim=5), 4, 1, "inter-region",
         [1.49028719, 1.47640046, 1.5305167], [-1.02766287, -1.01826769, -1.04315362]),
        # the third patch reads units 172 to 255 again, after units 256 to 299
        (dict(n_chans=300, patch_size=128), 300, 1, "causal",
         [-1.3777412, -1.31488133, -1.39182473], [1.68427704, 1.60634572, 1.70144014]),
        # two patches per bin, in a network built for three
        (dict(n_chans=300, patch_size=128), 200, 1, "causal",
         [-1.37775402, -1.31491757, -1.39186559], [-2.33682161, -2.32976575, -2.30387693]),
        # units 100 to 127 are missing, and there is no patch before
        (dict(n_chans=300, patch_size=128), 100, 1, "causal",
         [-1.38127801, -1.3305469, -1.39263547], [0.40005487, 0.44754379, 0.37413593]),
    ],
)  # fmt: skip
def test_mtm_matches_the_reference_implementation(
    kwargs, n_units, session, scheme, first_unit, last_unit
):
    # printed by github.com/colehurwitz/IBL_MtM_model at e0c39bd, in float64, for the
    # same weights: value i of the j-th tensor, by name, is sin(i + j) / 2
    model = _model(n_sessions=2, **{**kwargs, "n_times": 100}).double()
    # the reference has no linear decoder: n_outputs does not change the other names
    with torch.no_grad():
        for j, (_, p) in enumerate(sorted(model.named_parameters())):
            values = torch.arange(p.numel(), dtype=torch.float64) + j
            p.copy_((values.sin() / 2).view_as(p))
    # unit i at bin t: (7 (n_units t + i)) mod 5
    x = (torch.arange(100.0 * n_units) * 7 % 5).view(1, 100, n_units).mT.double()
    log_rates = model.reconstruct(x, scheme, torch.tensor([session]))
    actual = log_rates[0, [0, -1]][:, [0, 60, 99]]
    expected = torch.tensor([first_unit, last_unit], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize("kwargs", _NETS)
def test_mtm_forward_decodes_the_log_rates(kwargs):
    model, x = _model(**kwargs), _spikes()
    log_rates = model.reconstruct(x, "causal")
    assert log_rates.shape == (2, 10, 12)
    out = model(x, "causal")
    torch.testing.assert_close(out, model.final_layer(log_rates.flatten(1)))
    assert not torch.allclose(model(x), out)  # another prompt
    features = model(x, "causal", return_features=True)["features"]
    n_space = 3 if "patch_size" in kwargs else 1
    assert features.shape == (2, 12 * n_space, 16)
    rates = model.rate_layer(features).reshape(2, 12, -1)[..., :10].mT
    torch.testing.assert_close(rates, log_rates)


@pytest.mark.parametrize("scheme", ["neuron", "causal"])
@pytest.mark.parametrize("n_real", [3, 6, 8])
@pytest.mark.parametrize("kwargs", _NETS)
def test_mtm_ch_mask_matches_each_recording_alone(kwargs, n_real, scheme):
    model, x = _model(**kwargs), _spikes()
    ch_mask = torch.arange(10)[None] < torch.tensor([10, n_real])[:, None]
    noisy = x.masked_fill(~ch_mask[..., None], float("nan"))
    out = model.reconstruct(noisy, scheme, ch_mask=ch_mask)
    torch.testing.assert_close(out[:1], model.reconstruct(x[:1], scheme))
    alone = model.reconstruct(x[1:, :n_real], scheme)
    torch.testing.assert_close(out[1:, :n_real], alone)
    assert (out[1, n_real:] == 0).all()
    decoded = model(noisy, scheme, ch_mask=ch_mask)
    torch.testing.assert_close(decoded[1:], model(x[1:, :n_real], scheme))


def test_mtm_causal_scheme_hides_the_future():
    # without context tokens, which read all bins
    model, x = _model(n_sessions=0, prompt=False), _spikes()
    later = x.clone()
    later[:, 0, 7] += 2
    for scheme, first in (("causal", 7), ("temporal", 0)):
        change = model.reconstruct(later, scheme) - model.reconstruct(x, scheme)
        changed = change.abs().amax(dim=(0, 1)) > 1e-6
        assert changed.tolist() == [t >= first for t in range(12)]


@pytest.mark.parametrize("kwargs", _NETS)
def test_mtm_sessions_have_their_own_parameters(kwargs):
    model, x = _model(n_sessions=3, **kwargs), _spikes(batch=4)
    ids = torch.tensor([2, 0, 2, 0])
    out = model.reconstruct(x, session_ids=ids)
    for i in range(4):
        one = model.reconstruct(x[i : i + 1], session_ids=ids[i : i + 1])
        torch.testing.assert_close(out[i : i + 1], one)
    assert not torch.allclose(out, model.reconstruct(x, session_ids=ids.flip(0)))
    out.sum().backward()
    if "patch_size" not in kwargs:
        # no gradient, rather than zeros: weight decay leaves absent sessions alone
        for layers in (model.read_in.layers, model.rate_layer.layers):
            assert [m.weight.grad is None for m in layers] == [False, True, False]
        for wrong in (-1, 3):
            with pytest.raises(ValueError, match=r"\[0, 3\)"):
                model(x, session_ids=torch.tensor([0, wrong, 1, 2]))
    with pytest.raises(ValueError, match="session_ids is required"):
        model(x)


def test_mtm_prompts():
    model, x = _model(), _spikes()
    # neither masks the attention: only the prompt differs
    assert not torch.allclose(model(x, "neuron"), model(x, "intra-region"))
    for scheme in ("temporal", "unknown"):
        with pytest.raises(ValueError, match="no prompt for scheme"):
            model(x, scheme)
    unprompted = _model(prompt=False)
    torch.testing.assert_close(unprompted(x, "neuron"), unprompted(x, "temporal"))


def test_mtm_mask():
    torch.manual_seed(0)
    x = torch.ones(400, 10, 12)
    region = torch.arange(10) < 4
    for scheme in ("causal", "temporal", "neuron"):
        hidden, target = MtM.mask(x, scheme, mask_ratio=0.6)
        assert torch.equal(hidden, (~target).float())
        # whole bins, or whole units
        axis = 2 if scheme == "neuron" else 1
        assert torch.equal(target.all(axis), target.any(axis))
        assert abs(target.float().mean() - 0.6) < 0.03
        assert not torch.equal(target[0], target[1])
    hidden, target = MtM.mask(x, "inter-region", region)
    assert torch.equal(target, region[None, :, None].expand_as(x))
    assert torch.equal(hidden, (~target).float())
    # another region for each trial
    per_trial = torch.stack([region, ~region]).repeat(200, 1)
    hidden, target = MtM.mask(x, "intra-region", per_trial)
    assert torch.equal(target.all(2), target.any(2))
    assert not target[~per_trial].any()
    assert (hidden[~per_trial] == 0).all()  # hidden, but not a target
    assert torch.equal(hidden[per_trial], (~target[per_trial]).float())
    assert abs(target[per_trial].float().mean() - 0.3) < 0.03
    with pytest.raises(ValueError, match="needs region"):
        MtM.mask(x, "intra-region")
    with pytest.raises(ValueError, match="unknown masking scheme"):
        MtM.mask(x, "random")


def test_mtm_scales_the_initial_weights():
    model = _model(n_layers=3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model._init_parameters()
    gain = 0.67 * 3 ** (-1 / 4)
    for name, value in model.state_dict().items():
        scale = 1.0
        if name.startswith("layers") and name.endswith("weight"):
            if ".values." in name:
                scale = gain * 2**0.5
            elif ".projection." in name or ".1.fn.1." in name:
                scale = gain
        torch.testing.assert_close(value, before[name] * scale)


def test_mtm_dropouts():
    model = _model(n_layers=1, drop_prob=0.3, drop_prob_embedding=0.1)
    probs = {
        name: m.p
        for name, m in model.named_modules()
        if isinstance(m, torch.nn.Dropout) and m.p > 0
    }
    assert probs == {
        "dropout": 0.1,
        "layers.0.0.fn.1.att_drop": 0.3,
        "layers.0.0.fn.1.projection.0": 0.3,
        "layers.0.1.fn.1.4": 0.3,
    }


@pytest.mark.parametrize(
    "kwargs, match",
    [(dict(embed_dim=15), "embed_dim"), (dict(mlp_ratio=0.01), "mlp_ratio")],
)
def test_mtm_rejects_invalid_sizes(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _model(**kwargs)
