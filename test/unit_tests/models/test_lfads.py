# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import math

import pytest
import torch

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
    # the controller input is zero after the input window, and the IC variance floored
    assert (ic_std**2 >= model.ic_post_var_min).all()


def test_lfads_without_controller_has_empty_inputs():
    small = dict(_SMALL, ci_enc_dim=0, con_dim=0, co_dim=0)
    model = LFADS(n_chans=5, n_outputs=5, n_times=9, **small).eval()
    assert not hasattr(model, "con_cell")
    _, _, _, co_mean, _ = model(_spikes(), return_posteriors=True)
    assert co_mean.shape == (3, 9, 0)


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
    ],
)
def test_lfads_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        LFADS(n_chans=5, n_outputs=5, n_times=9, **{**_SMALL, **kwargs})
