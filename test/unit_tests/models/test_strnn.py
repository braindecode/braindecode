"""The four SEED scans and chronological packing of STRNN."""

import pytest
import torch

from braindecode import models


def _channels():
    return [{"ch_name": name} for name in models.STRNN.channel_names]


def test_strnn_electrode_order():
    chs = _channels()

    def build(info):
        torch.manual_seed(20)
        return models.STRNN(chs_info=info, n_outputs=3, n_times=15, n_windows=3).eval()

    model = build(chs)
    other = build(chs[::-1])
    x = torch.randn(2, 62, 15)
    expected = model(x)
    torch.testing.assert_close(expected, other(x.flip(1)))
    # A checkpoint must restore the scans but preserve the receiving montage.
    with torch.device("meta"):
        other = build(chs[::-1])
    other.to_empty(device="cpu")
    other.scan_order.zero_()
    other.predecessors.zero_()
    other.load_state_dict(model.state_dict())
    torch.testing.assert_close(other.scan_order, model.scan_order)
    torch.testing.assert_close(other.predecessors, model.predecessors)
    torch.testing.assert_close(expected, other(x.flip(1)))
    assert not torch.allclose(expected, other(x))
    assert not torch.allclose(expected, model(x.view(2, 62, 3, 5).flip(2).flatten(2)))


def test_strnn_default_dtype():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = models.STRNN(chs_info=_channels(), n_times=9, n_outputs=2)
        assert model(torch.randn(1, 62, 9)).dtype == torch.float64
    finally:
        torch.set_default_dtype(previous)


def test_strnn_spatial_recurrence():
    m = models.STRNN(chs_info=_channels(), n_times=45, n_outputs=3)
    assert m.predecessors.sum((-2, -1)).tolist() == [146, 84, 99, 146]
    x = torch.randn(2, 62, 45, requires_grad=True)
    m(x).sum().backward()
    assert (m.spatial_recurrent.grad.abs().sum((-2, -1)) > 0).all()


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_windows", 0),
        ("n_times", 0),
        ("n_times", 44),
        ("n_outputs", 0),
        ("n_hidden", 0),
        ("spatial_projection", 0),
        ("temporal_projection", 0),
        ("drop_prob", -0.1),
        ("activation", torch.nn.ReLU()),
    ],
)
def test_strnn_invalid(key, value):
    kw = dict(chs_info=_channels(), n_times=45, n_outputs=2)
    kw[key] = value
    with pytest.raises(ValueError, match=key):
        models.STRNN(**kw)


@pytest.mark.parametrize("change", ["duplicate", "missing", "unknown"])
def test_strnn_montage(change):
    chs = _channels()
    if change == "duplicate":
        chs[0] = chs[1]
    elif change == "missing":
        chs.pop()
    else:
        chs[0] = {"ch_name": "EOG"}
    with pytest.raises(ValueError, match="SEED"):
        models.STRNN(chs_info=chs, n_times=45, n_outputs=2)


def test_strnn_missing_band():
    m = models.STRNN(chs_info=_channels(), n_times=45, n_outputs=2)
    with pytest.raises(ValueError, match="n_times=45"):
        m(torch.ones(2, 62, 44))


def test_strnn_scan_directions():
    m = models.STRNN(
        chs_info=_channels(),
        n_times=2,
        n_windows=2,
        n_outputs=1,
        n_hidden=1,
        spatial_projection=1,
        temporal_projection=1,
    ).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        # The first scan links FP1 to FPZ to FP2. Read only FP2.
        m.spatial_input[0].fill_(1)
        m.spatial_recurrent[0].fill_(1)
        m.spatial_read[0, 2].fill_(1)
        m.fusion.weight[0, 0] = 1
        for branch in (m.forward_scan, m.backward_scan):
            branch.input_map.weight.fill_(1)
            branch.projection.weight[0, 0] = 1
            branch.reduce.weight.fill_(1)
        m.final_layer.weight[0] = torch.tensor([10.0, 1.0])
    x = torch.zeros(1, 62, 2)
    x[0, :3] = torch.tensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
    # First chronological window sums to 6, first reversed window to 15.
    torch.testing.assert_close(m(x), torch.tensor([[75.0]]))


def test_strnn_first_update():
    """Summing up to three predecessor states must not destabilize the first step."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = models.STRNN(chs_info=_channels(), n_times=45, n_outputs=2)
        x = torch.randn(2, 62, 45)
        model(x).square().mean().backward()
        torch.optim.SGD(model.parameters(), lr=1e-3).step()
        assert torch.isfinite(model.eval()(x)).all()
