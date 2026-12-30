"""Behavioral tests for NSP."""

import pytest
import torch

from braindecode.models import NSP


def _small_nsp(**kwargs):
    params = dict(
        n_chans=19,
        n_outputs=3,
        n_times=12,
        patch_size=4,
        embed_dim=8,
        n_layers=2,
        num_heads=2,
        dim_feedforward=12,
        position_dim=6,
    )
    return NSP(**(params | kwargs)).eval()


def _chs(names):
    return [{"ch_name": name, "kind": "eeg"} for name in names]


def test_nsp_matches_the_reference():
    """Outputs of the authors' ``NSPModel.encode`` and ``ClassificationHead``
    (see the class docstring), run unmodified on CPU with PyTorch 2.16 in
    float32 and eval mode, with the parameters and input below."""
    model = _small_nsp()
    with torch.no_grad():
        for i, param in enumerate(model.parameters()):
            values = 0.5 * torch.sin(0.7 * torch.arange(param.numel()) + i)
            param.copy_(values.reshape(param.shape))
        x = torch.cos(0.3 * torch.arange(2 * 19 * 12)).reshape(2, 19, 12)
        tokens = model(x, return_features=True)["features"]
        logits = model(x)
    assert tokens.shape == (2, 3, 19, 8)
    expected_token = torch.tensor(
        [
            -0.127533,
            0.130705,
            0.618863,
            0.392876,
            0.593081,
            0.714667,
            0.393079,
            -0.189608,
        ]
    )
    expected_logits = torch.tensor(
        [[0.876968, 1.339139, 1.189603], [0.876634, 1.338758, 1.189346]]
    )
    torch.testing.assert_close(tokens[1, 2, 4], expected_token, rtol=0, atol=5e-6)
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=5e-6)


def test_nsp_reads_electrodes_by_name():
    model = _small_nsp()
    x = torch.randn(2, 19, 12)
    # Any order, and the former names of T7, T8, P7 and P8
    order = torch.randperm(19, generator=torch.Generator().manual_seed(0)).tolist()
    former = {"T7": "T3", "T8": "t4", "P7": "T5", "P8": "T6"}
    names = [NSP._channel_target[i] for i in order]
    shuffled = _small_nsp(chs_info=_chs(former.get(n, n) for n in names))
    shuffled.load_state_dict(model.state_dict())
    torch.testing.assert_close(shuffled(x[:, order]), model(x))
    # A subset by name is the same as those electrodes given in table order
    first = _small_nsp(n_chans=3)
    first.load_state_dict(model.state_dict())
    subset = _small_nsp(n_chans=None, chs_info=_chs(["F7", "Fp1", "Fp2"]))
    subset.load_state_dict(model.state_dict())
    torch.testing.assert_close(subset(x[:, [2, 0, 1]]), first(x[:, :3]))


def test_nsp_zero_strategy_fills_missing_electrodes():
    model = _small_nsp()
    mapped = _small_nsp(
        n_chans=None, chs_info=_chs(["C4", "FC5", "C3"]), channel_strategy="zero"
    )
    mapped.load_state_dict(model.state_dict())
    x = torch.randn(2, 3, 12)
    filled = torch.zeros(2, 19, 12)
    filled[:, NSP._channel_target.index("C4")] = x[:, 0]
    filled[:, NSP._channel_target.index("C3")] = x[:, 2]
    torch.testing.assert_close(mapped(x), model(filled))


def test_nsp_dropouts():
    x = torch.randn(2, 19, 12)
    # The head dropout acts on the pooled features: only the bias is left
    model = _small_nsp(drop_prob=0.0, head_drop_prob=1.0)
    evaluated = model(x, return_features=True)["features"]
    model.train()
    torch.testing.assert_close(model(x), model.final_layer[1].bias.expand(2, 3))
    torch.testing.assert_close(model(x, return_features=True)["features"], evaluated)
    # The encoder dropout leaves only the two-layer projection of the positions
    model = _small_nsp(drop_prob=1.0, head_drop_prob=0.0).train()
    embedding = model.electrode_embedding
    left = model.encoder_norm(embedding.position_mlp(embedding.positions))
    dropped = model(x, return_features=True)["features"]
    torch.testing.assert_close(dropped, left.expand(2, 3, 19, 8))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"patch_size": 0}, "patch_size"),
        ({"embed_dim": 0}, "embed_dim"),
        ({"embed_dim": 6}, "2 \\* num_heads"),
        ({"n_layers": 0}, "n_layers"),
        ({"num_heads": 0}, "num_heads"),
        ({"dim_feedforward": 0}, "dim_feedforward"),
        ({"position_dim": 0}, "position_dim"),
        ({"drop_prob": 1.5}, "drop_prob"),
        ({"head_drop_prob": -0.1}, "head_drop_prob"),
        ({"embedding_init_std": -1.0}, "embedding_init_std"),
        ({"n_times": 13, "on_non_divisible": "error"}, "divisible"),
        ({"n_times": 3, "on_non_divisible": "crop"}, "at least one full patch"),
        ({"on_non_divisible": "wrap"}, "on_non_divisible"),
        ({"n_chans": 20}, "channel_strategy"),
        ({"n_chans": None, "chs_info": _chs(["C3", "FC5"])}, "channel_strategy"),
        ({"n_chans": None, "chs_info": _chs(["T7", "T3"])}, "distinct"),
    ],
)
def test_nsp_rejects_invalid_configuration(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _small_nsp(**kwargs)
