# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import math

import pytest
import torch
from torch.distributions import Normal

from braindecode.models import LFADS

_SMALL = dict(
    ic_enc_dim=8, ci_enc_dim=6, con_dim=6, co_dim=2, ic_dim=4, gen_dim=10, fac_dim=3
)


def _spikes(batch=3, n_chans=5, n_times=9):
    g = torch.Generator().manual_seed(0)
    return torch.poisson(torch.full((batch, n_chans, n_times), 0.7), generator=g)


def test_lfads_generates_forward_bins_and_posteriors():
    model = LFADS(n_chans=5, n_outputs=7, n_times=9, n_forward_times=4, **_SMALL).eval()
    log_rates, ic_mean, ic_std, co_mean, co_std = model(
        _spikes(), return_posteriors=True
    )
    assert log_rates.shape == (3, 7, 13)
    assert ic_mean.shape == ic_std.shape == (3, 4)
    assert co_mean.shape == co_std.shape == (3, 13, 2)


def test_lfads_without_controller_has_empty_inputs():
    small = dict(_SMALL, ci_enc_dim=0, con_dim=0, co_dim=0)
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, **small).eval()
    assert not hasattr(model, "con_cell")
    _, _, _, co_mean, _ = model(_spikes(), return_posteriors=True)
    assert co_mean.shape == (3, 9, 0)
    assert model(_spikes(), return_inputs=True)[5].shape == (3, 9, 0)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("sample_posteriors", [None, False, True])
def test_lfads_samples_posteriors_in_training_or_when_asked(
    training, sample_posteriors
):
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, drop_prob=0.0, **_SMALL)
    model.train(training)
    x = _spikes()
    first, second = (model(x, sample_posteriors=sample_posteriors) for _ in range(2))
    sampled = training if sample_posteriors is None else sample_posteriors
    assert torch.equal(first, second) is not sampled


def test_lfads_floors_the_ic_posterior_variance():
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, ic_post_var_min=0.04, **_SMALL)
    with torch.no_grad():
        model.ic_linear.weight.zero_()
        model.ic_linear.bias.fill_(-100.0)  # log variance
    ic_std = model(_spikes(), return_posteriors=True)[2]
    torch.testing.assert_close(ic_std, torch.full((3, 4), 0.2))


def _first_changed_step(model, x, t):
    other = x.clone()
    other[:, 0, t] += 3
    return int((model(other) != model(x)).any(dim=(0, 1)).nonzero()[0])


def test_lfads_controller_reads_earlier_and_later_bins_not_its_own():
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, ci_lag=1, **_SMALL).eval()
    with torch.no_grad():
        model.ic_linear.weight.zero_()  # the input reaches the generator by the controller only
    x = _spikes()
    assert _first_changed_step(model, x, 0) == 1  # forward encoding, one bin late
    assert _first_changed_step(model, x, 1) == 0  # backward encoding, one bin ahead


def test_lfads_factors_ignore_the_scale_of_their_weights():
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, **_SMALL).eval()
    x = _spikes()
    out = model(x)
    with torch.no_grad():
        model.fac_linear.weight.mul_(3.0)
    torch.testing.assert_close(model(x), out)


def test_lfads_kl_co_matches_the_ar1_prior():
    tau, noise, mean, std = 2.0, 0.3, 1.5, 0.2
    model = LFADS(
        n_chans=5,
        n_outputs=5,
        n_times=3,
        co_prior_tau=tau,
        co_prior_var=noise,
        **_SMALL,
    )
    # E[log q - log p] of independent N(mean, std^2) inputs, 3 steps and 2 dims,
    # under x_0 ~ N(0, noise / (1 - a^2)) and x_t ~ N(a x_{t-1}, noise)
    a = math.exp(-1 / tau)
    first = noise / (1 - a**2)
    expected = 2 * (
        -1.5 * math.log(std**2) - 1.5
        + 0.5 * math.log(first) + (mean**2 + std**2) / (2 * first)
        + math.log(noise)
        + (((1 - a) * mean) ** 2 + (1 + a**2) * std**2) / noise
    )  # fmt: skip
    torch.manual_seed(0)
    shape = (50_000, 3, 2)
    kl = model.kl_co(torch.full(shape, mean), torch.full(shape, std))
    assert kl.item() == pytest.approx(expected, rel=0.01)


def test_lfads_kl_co_on_the_inputs_of_the_generator():
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, **_SMALL)
    received = []
    model.gen_cell.register_forward_pre_hook(lambda _, args: received.append(args[0]))
    out = model(_spikes(), sample_posteriors=True, return_inputs=True)
    mean, std, u = out[3:]
    assert torch.equal(u, torch.stack(received, 1))
    assert not torch.equal(u, mean)
    # log q - log p of these inputs, bin after bin
    a, noise = torch.exp(-1 / model.co_prior_logtau.exp()), model.co_prior_lognvar.exp()
    expected = torch.zeros(len(u))
    for t in range(u.shape[1]):
        prior = (
            Normal(a * u[:, t - 1], noise.sqrt())
            if t
            else Normal(0.0, (noise / (1 - a**2)).sqrt())
        )
        log_q = Normal(mean[:, t], std[:, t]).log_prob(u[:, t])
        expected = expected + (log_q - prior.log_prob(u[:, t])).sum(1)
    torch.testing.assert_close(model.kl_co(mean, std, u), expected.mean())


def test_lfads_returns_the_posterior_means_as_inputs_when_not_sampling():
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, **_SMALL).eval()
    x = _spikes()
    out = model(x, return_inputs=True)
    torch.testing.assert_close(out[:5], model(x, return_posteriors=True))
    assert torch.equal(out[5], out[3])


def test_lfads_kl_ic_is_zero_at_the_prior():
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, ic_prior_var=0.1, **_SMALL)
    mean = torch.zeros(3, 4)
    std = torch.full((3, 4), math.sqrt(0.1))
    assert model.kl_ic(mean, std).abs().item() < 1e-6
    assert model.kl_ic(mean + 1.0, std).item() > 0


def test_lfads_l2_penalty_normalizes_by_kernel_size():
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, **_SMALL)
    gen, con = model.gen_cell.weight_hh, model.con_cell.weight_hh
    expected = (2.0 * 0.5 * gen.pow(2).sum() + 3.0 * 0.5 * con.pow(2).sum()) / (
        gen.numel() + con.numel()
    )
    torch.testing.assert_close(model.l2_penalty(2.0, 3.0), expected)
    gen_only = 0.5 * gen.pow(2).sum() / gen.numel()
    torch.testing.assert_close(model.l2_penalty(1.0, 0.0), gen_only, rtol=1e-6, atol=0)


def test_lfads_clips_the_generator_state():
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, cell_clip=0.5, **_SMALL)
    h = model.gen_cell(torch.randn(3, 2) * 100, torch.full((3, 10), 0.5))
    assert h.abs().max() <= 0.5


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(co_dim=0),  # controller half on
        dict(ic_dim=0),
        dict(n_forward_times=-1),
        dict(ci_lag=-1),
        dict(cell_clip=0.0),
        dict(co_prior_tau=0.0),
        dict(n_sessions=-1),
    ],
)
def test_lfads_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        LFADS(n_chans=5, n_outputs=5, n_times=9, **{**_SMALL, **kwargs})


def _stitched(**kwargs):
    return LFADS(n_chans=5, n_outputs=5, n_times=9, n_sessions=3, **_SMALL, **kwargs)


def test_lfads_stitching_is_one_shared_network_with_a_linear_map_per_session():
    # reference: each session alone, its maps folded into an unstitched model whose
    # encoders read the 3 input factors
    model = _stitched().eval()
    for layer in (model.read_in, model.final_layer):
        torch.nn.init.normal_(layer.bias)  # starts at zero
    x, sessions = _spikes(), torch.tensor([2, 0, 2])
    out = model(x, session_ids=sessions)
    shared = LFADS(n_chans=3, n_outputs=5, n_times=9, **_SMALL).eval()
    state = {k: v for k, v in model.state_dict().items() if "read_in" not in k}
    for i, s in enumerate(sessions.tolist()):
        state["final_layer.weight"] = model.final_layer.weights[s].T
        state["final_layer.bias"] = model.final_layer.bias[s]
        shared.load_state_dict(
            {k: v for k, v in state.items() if k != "final_layer.weights"}
        )
        factors = model.read_in.weights[s].T @ x[i] + model.read_in.bias[s][:, None]
        torch.testing.assert_close(out[i : i + 1], shared(factors[None]))


def test_lfads_stitching_trains_only_the_maps_of_the_sessions_in_the_batch():
    model = _stitched().eval()  # no dropout: every channel of the batch counts
    x = _spikes() + 1
    x[:, 4] = 0  # padded channel
    model(x, session_ids=torch.tensor([1, 1, 2]))[:, :4].sum().backward()
    for name in ("read_in", "final_layer"):
        weights = getattr(model, name).weights
        # (session, channel): any gradient over the factors
        trained = weights.grad.abs().sum(2 if name == "read_in" else 1) > 0
        assert trained.tolist() == [[False] * 5, *[[True] * 4 + [False]] * 2], name
    assert model.ic_encoder.fwd.weight_ih.grad.abs().sum() > 0


@pytest.mark.parametrize("n_sessions, given", [(0, True), (3, False)])
def test_lfads_session_ids_go_with_n_sessions(n_sessions, given):
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, n_sessions=n_sessions, **_SMALL)
    with pytest.raises(ValueError, match="session_ids"):
        model(
            _spikes(), session_ids=torch.zeros(3, dtype=torch.long) if given else None
        )


def test_lfads_stitching_scripts():
    model = _stitched().eval()
    x, sessions = _spikes(), torch.tensor([2, 0, 1])
    scripted = torch.jit.script(model)
    assert torch.equal(
        scripted(x, session_ids=sessions), model(x, session_ids=sessions)
    )
    kwargs = dict(session_ids=sessions, return_inputs=True)
    torch.testing.assert_close(scripted(x, **kwargs), model(x, **kwargs))
