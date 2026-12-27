"""Numerical and electrode layout checks for TorchEEG grid classifiers."""

import pytest
import torch
from torch import nn

from braindecode.models import CCNN, FBCCNN, STNet


@pytest.mark.parametrize(
    "cls,logits,gradient",
    [
        (
            CCNN,
            [33.87064176345, 42.70609249692],
            [
                1.21351326154,
                0.46941511997,
                1.38167818112,
                0.81424879909,
                0.03617960785,
                -0.04985224875,
            ],
        ),
        (
            FBCCNN,
            [5.84489241870, 5.00122027207],
            [
                0.00325781689,
                0.00339122131,
                0.00143067788,
                0.00724849540,
                -0.00229714635,
                -0.00040049650,
            ],
        ),
        (
            STNet,
            [10.91606329955, 20.79756189949],
            [
                0.26212565290,
                0.19387160811,
                0.50567235837,
                0.45880315293,
                0.03395237728,
                -0.12082008663,
            ],
        ),
    ],
)
def test_gridcnn_reference(cls, logits, gradient):
    """TorchEEG 4fbe88bd, sites (0,2), (1,1), (0,0) and three blank sites."""
    model = (
        cls(n_chans=3, n_times=2, n_outputs=2, grid_size=(2, 3), grid_indices=(2, 4, 0))
        .double()
        .eval()
    )
    # The same signed pattern was assigned to each reference parameter.
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            values = torch.arange(p.numel(), dtype=p.dtype).reshape(p.shape)
            scale = 1 if p.ndim == 1 else p[0].numel() ** -0.5
            p.copy_(((values * 13 + i * 7) % 37 - 16) * scale / 17)
    x = torch.tensor(
        [[[1.0, -2.0], [4.0, 3.0], [-1.0, -5.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    out = model(x)
    torch.testing.assert_close(out, x.new_tensor([logits]), atol=1e-9, rtol=0)
    out[0, 0].backward()
    torch.testing.assert_close(
        x.grad, x.new_tensor(gradient).view_as(x), atol=1e-9, rtol=0
    )


def test_gridcnn_deap():
    """DEAP names select sites independent of order, including the occipital row."""
    kw = dict(
        n_times=2, n_outputs=2, n_filters=(1, 1, 1, 1), n_hidden=2, grid_indices="deap"
    )
    model = CCNN(chs_info=[{"ch_name": "Oz"}, {"ch_name": "fp1"}], **kw)
    seen = []
    model.encoder.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    x = torch.arange(1.0, 5.0).view(1, 2, 2)
    model(x)
    expected = torch.zeros(1, 2, 9, 9)
    expected[:, :, 8, 4] = x[:, 0]
    expected[:, :, 0, 3] = x[:, 1]
    torch.testing.assert_close(seen[0], expected)


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_chans", 0),
        ("n_times", 0),
        ("grid_size", (1,)),
        ("grid_size", (0, 2)),
        ("grid_size", (1, 2)),
        ("grid_indices", (0, 1)),
        ("grid_indices", (0, 1, 1)),
        ("grid_indices", (0, 1, -1)),
        ("grid_indices", (0, 1, 81)),
        ("grid_indices", "unknown"),
        ("grid_indices", "deap"),
        ("n_filters", (1, 2)),
        ("n_filters", (1, 2, 3, 0)),
        ("kernel_size", 0),
        ("activation", nn.ReLU()),
        ("drop_prob", 1.1),
        ("n_hidden", 0),
    ],
)
def test_gridcnn_invalid(key, value):
    kw = dict(n_chans=3, n_times=2, n_outputs=2)
    kw[key] = value
    match = "grid_size needs 2" if key == "grid_size" and value != (1, 2) else key
    if key == "grid_indices" and isinstance(value, str):
        match = (
            "grid_indices='deap' needs"
            if value == "deap"
            else "grid_indices='unknown' requires"
        )
    with pytest.raises(ValueError, match=match):
        CCNN(**kw)


@pytest.mark.parametrize(
    "cls,key,value",
    [
        (STNet, "kernel_sizes", (3, 3)),
        (STNet, "kernel_sizes", (3, 2, 5, 5)),
        (STNet, "branch_kernel_sizes", (1, 3, 0)),
        (STNet, "branch_kernel_sizes", (1,)),
        (FBCCNN, "hidden_sizes", (0, 2)),
        (FBCCNN, "hidden_sizes", (2,)),
        (FBCCNN, "kernel_size", 2),
        (FBCCNN, "norm_eps", 0.0),
    ],
)
def test_gridcnn_invalid_stage(cls, key, value):
    with pytest.raises(ValueError, match=key):
        cls(n_chans=3, n_times=2, n_outputs=2, **{key: value})


@pytest.mark.parametrize("name", ["C1", None, 3])
def test_gridcnn_unknown_deap_channel(name):
    with pytest.raises(ValueError, match=str(name)):
        CCNN(chs_info=[{"ch_name": name}], grid_indices="deap", n_times=4, n_outputs=2)


def test_gridcnn_batch_norm_sites():
    """FBCCNN must train even when the last batch contains a single window."""
    with pytest.raises(ValueError, match="grid_size"):
        FBCCNN(n_chans=1, n_times=4, n_outputs=2, grid_size=(1, 1))


def test_gridcnn_deap_order():
    """A ramp labels each cell by its one-based channel in DEAPDataset.channels."""
    model = CCNN(
        n_chans=32,
        n_times=1,
        n_outputs=2,
        n_filters=(1, 1, 1, 1),
        n_hidden=2,
        grid_indices="deap",
    )
    seen = []
    model.encoder.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    model(torch.arange(1.0, 33.0).view(1, 32, 1))
    expected = torch.tensor(
        [
            [0, 0, 0, 1, 0, 17, 0, 0, 0],
            [0, 0, 0, 2, 0, 18, 0, 0, 0],
            [4, 0, 3, 0, 19, 0, 20, 0, 21],
            [0, 5, 0, 6, 0, 23, 0, 22, 0],
            [8, 0, 7, 0, 24, 0, 25, 0, 26],
            [0, 9, 0, 10, 0, 28, 0, 27, 0],
            [12, 0, 11, 0, 16, 0, 29, 0, 30],
            [0, 0, 0, 13, 0, 31, 0, 0, 0],
            [0, 0, 0, 14, 15, 32, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(seen[0][0, 0], expected)


@pytest.mark.parametrize("cls,filters", [(CCNN, 4), (STNet, 5), (FBCCNN, 7)])
def test_gridcnn_transfer_preserves_montage(cls, filters):
    """Weights trained with a different channel order must leave target sites intact."""
    names = [{"ch_name": "C3"}, {"ch_name": "F4"}]
    kw = dict(n_times=1, n_outputs=2, n_filters=(1,) * filters, grid_indices="deap")
    source = cls(chs_info=names, **kw)
    target = cls(chs_info=names[::-1], **kw)
    target.load_state_dict(source.state_dict(), strict=True)
    x = torch.tensor([[[1.0], [2.0]]])
    seen = []
    for model, signals in [(source, x), (target, x.flip(1))]:
        model.encoder.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        model.eval()(signals)
    torch.testing.assert_close(seen[0], seen[1])


@pytest.mark.parametrize("cls", [STNet, CCNN, FBCCNN])
def test_gridcnn_empty_head(cls):
    with pytest.raises(ValueError, match="n_outputs"):
        cls(n_chans=2, n_times=4, n_outputs=0, grid_size=(1, 2))


@pytest.mark.parametrize("cls", [CCNN, FBCCNN])
@pytest.mark.parametrize("n_bands", [3, 5])
def test_gridcnn_exact_feature_count(cls, n_bands):
    """A missing or extra frequency band changes the meaning of the input."""
    model = cls(n_chans=2, n_times=4, n_outputs=2, grid_size=(1, 2))
    with pytest.raises(ValueError, match=f"n_times=4 and got {n_bands}"):
        model(torch.randn(1, 2, n_bands))
