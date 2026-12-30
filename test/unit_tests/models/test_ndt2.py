# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import hashlib

import pytest
import torch

from braindecode.models import NDT2

_SMALL = dict(
    patch_size=4, embed_dim=16, n_layers=2, n_decoder_layers=1, n_heads=2,
    max_n_times=20, max_n_space=3, n_lag_bins=2,
)  # fmt: skip


def _model(n_chans=10, **kwargs):
    torch.manual_seed(0)
    kwargs = {**_SMALL, **kwargs}
    return NDT2(n_chans=n_chans, n_outputs=2, n_times=12, **kwargs).eval()


def _spikes(batch=2, n_chans=10, n_times=12):
    g = torch.Generator().manual_seed(0)
    return torch.poisson(torch.full((batch, n_chans, n_times), 0.8), generator=g)


def test_ndt2_leaves_the_lagged_bins_at_zero():
    out = _model()(_spikes())
    assert out.shape == (2, 2, 12)
    assert (out[..., :2] == 0).all()
    assert (out[..., 2:] != 0).all()


def test_ndt2_output_depends_on_past_and_present_bins_only():
    model, x = _model(), _spikes()
    later = x.clone()
    later[:, 0, 7] += 2
    changed = (model(later) - model(x)).abs().amax(dim=(0, 1)) > 1e-6
    assert changed.tolist() == [t >= 7 for t in range(12)]


def test_ndt2_patchify_pads_the_last_patch_with_zeros():
    x = _spikes()
    counts, hidden = _model().patchify(x)
    # bin 3, units 8 and 9 of 10: patch 3 * n_space + 2, n_space = 3
    assert counts.shape == (2, 36, 4)
    assert torch.equal(
        counts[:, 11],
        torch.stack([x[:, 8, 3], x[:, 9, 3], x[:, 0, 0] * 0, x[:, 0, 0] * 0], 1).long(),
    )
    assert hidden is None


def test_ndt2_clips_large_counts():
    model, x = _model(max_count=6), _spikes()
    x[0, 0, 5] = 6
    capped = model(x)
    x[0, 0, 5] = 60
    torch.testing.assert_close(model(x), capped, rtol=0, atol=0)


def test_ndt2_reconstruct_reads_only_visible_patches():
    model, x = _model(), _spikes()
    order = torch.randperm(36, generator=torch.Generator().manual_seed(1))
    visible, masked = order[:18], order[18:]
    rates = model.reconstruct(x, visible, masked)
    assert rates.shape == (2, 18, 4)
    t, s = divmod(int(masked[0]), 3)
    hidden = x.clone()
    hidden[:, 4 * s, t] += 3
    torch.testing.assert_close(
        model.reconstruct(hidden, visible, masked), rates, rtol=0, atol=0
    )
    # the last bin's visible patch reaches the masked patches of that bin only
    last = int(visible.max())
    seen = x.clone()
    seen[:, 4 * (last % 3), last // 3] += 3
    changed = (model.reconstruct(seen, visible, masked) - rates).abs().amax(
        dim=(0, 2)
    ) > 1e-6
    assert changed.any()
    assert changed.tolist() == [int(m) // 3 >= last // 3 for m in masked]


def test_ndt2_context_ids_select_embeddings():
    model, x = _model(n_sessions=3, n_subjects=2, n_tasks=2), _spikes()
    one = torch.ones(2, dtype=torch.long)
    default = model(x)
    torch.testing.assert_close(model(x, session_ids=0 * one), default, rtol=0, atol=0)
    for name in ("session_ids", "subject_ids", "task_ids"):
        assert not torch.allclose(model(x, **{name: one}), default)
    with pytest.raises(ValueError, match="n_tasks > 0"):
        _model()(x, task_ids=one)


def test_ndt2_decoder_gives_the_context_embeddings_no_gradient():
    model, x = _model(), _spikes()
    features = model(x, return_features=True)["features"].detach()
    with torch.no_grad():
        model.encoder.layers.layers[-1].norm2.weight.zero_()
        model.encoder.layers.layers[-1].norm2.bias.copy_(features[0, 0])
    # the encoder output is now constant: only the decoder could send a gradient
    model(x).square().sum().backward()
    assert model.session_embedding.weight.grad.abs().max() == 0


def test_ndt2_ch_mask_matches_each_recording_alone():
    # 10 units, and 3 units: the second recording has two patches without a unit
    model, x = _model(), _spikes()
    ch_mask = torch.arange(10)[None] < torch.tensor([10, 3])[:, None]
    noisy = x.masked_fill(~ch_mask[..., None], float("nan"))
    out = model(noisy, ch_mask=ch_mask)
    torch.testing.assert_close(out[:1], model(x[:1]))
    torch.testing.assert_close(out[1:], model(x[1:, :3]))
    # patches 3t and 3t + 1 of the padded batch: bin t, units 0-3 and 4-7
    visible, masked = torch.arange(0, 18), torch.arange(18, 36)
    alone = model.reconstruct(x[1:, :3], torch.arange(0, 6), torch.arange(6, 12))
    padded = model.reconstruct(noisy, visible, masked, ch_mask=ch_mask)[1:, ::3]
    torch.testing.assert_close(padded, alone)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(patch_size=0),
        dict(embed_dim=18),  # not a multiple of patch_size
        dict(embed_dim=0),
        dict(n_heads=0),
        dict(n_heads=3),
        dict(n_layers=0),
        dict(n_decoder_layers=0),
        dict(mlp_ratio=0.0),
        dict(n_sessions=0),
        dict(n_subjects=0),
        dict(n_tasks=-1),
        dict(zero_count=21),
        dict(max_count=-1),
        dict(max_n_times=11),  # below n_times
        dict(max_n_space=2),  # 8 units
        dict(n_lag_bins=12),
        dict(n_lag_bins=-1),
    ],
)
def test_ndt2_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        _model(**kwargs)


def test_ndt2_rejects_inputs_longer_than_its_embeddings():
    with pytest.raises(ValueError, match="at most 12 channels and 20 time"):
        _model()(_spikes(n_times=21))


@pytest.mark.network
@pytest.mark.huggingface
def test_ndt2_pretrained_matches_the_release():
    """The re-hosted weights give the log rates of the authors' ``BrainBertInterface``
    (context_general_bci at 0b3acbc) with their Indy checkpoint (W&B run uych1wae)."""
    pytest.importorskip("huggingface_hub")
    model = NDT2.from_pretrained(
        "braindecode/ndt2-indy-pretrained",
        revision="fad7ba594e8df0a09f811bd7e2359c01b816fbab",
        n_outputs=2,
    ).eval()
    # 3 windows of 96 electrodes and 50 bins, counts 0 to 6; every other patch hidden
    x = (torch.arange(3 * 96 * 50) * 7919 % 101 % 7).reshape(3, 96, 50).float()
    x[0, 0, 0] = 25
    patches = torch.arange(150)
    with torch.no_grad():
        log_rates = model.reconstruct(
            x, patches[::2], patches[1::2], session_ids=torch.tensor([0, 7, 31])
        )
    expected = torch.tensor([0.53401, 0.852928, 0.61776, 0.351725, 0.026391])
    torch.testing.assert_close(log_rates[1, 40, :5], expected, rtol=0, atol=1e-4)
    # one window does not read every embedding: the digest covers all released tensors
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        if not key.startswith(("query_token", "behavior_decoder.", "final_layer.")):
            digest.update(key.encode() + value.numpy().tobytes())
    assert digest.hexdigest() == (
        "edb252cfcbc2e6531109994fa661bf7603ef30bf8923158c98dc1401c3910b26"
    )
