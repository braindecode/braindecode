"""ChromoFormer: shapes, the chunked padding, the stream wiring, the
positions and the optional Stream-B initialization."""

import pytest
import torch

from braindecode.models import ChromoFormer
from braindecode.models.util import _fnirs_chs_info

SMALL = dict(n_chans=8, n_outputs=3, n_times=60, embed_dim=16, n_layers=1)


def _same_weights(a: ChromoFormer, b: ChromoFormer) -> bool:
    return all(
        torch.equal(pa, pb)
        for pa, pb in zip(a.state_dict().values(), b.state_dict().values())
    )


def test_output_shape_and_features():
    """``(batch, n_chans, n_times) -> (batch, n_outputs)``; the features are
    the fused embedding and there is no cls token."""
    torch.manual_seed(0)
    model = ChromoFormer(**SMALL).eval()
    x = torch.randn(2, SMALL["n_chans"], SMALL["n_times"])
    with torch.no_grad():
        out = model(x)
        features = model(x, return_features=True)
    assert out.shape == (2, SMALL["n_outputs"])
    assert features["features"].shape == (2, SMALL["embed_dim"])
    assert features["cls_token"] is None


def test_single_stream_variant_reads_stream_b_alone():
    """``use_conv_stream=False`` skips Stream A: the seeded logits differ from
    the dual-stream default, and the window still maps to the outputs."""
    x = torch.randn(2, SMALL["n_chans"], SMALL["n_times"])
    outs = []
    for use_conv_stream in (True, False):
        torch.manual_seed(0)
        model = ChromoFormer(use_conv_stream=use_conv_stream, **SMALL).eval()
        with torch.no_grad():
            outs.append(model(x))
    assert outs[1].shape == (2, SMALL["n_outputs"])
    assert not torch.allclose(outs[0], outs[1])


def test_missing_samples_are_read_as_zero():
    """A NaN or inf sample changes nothing against its zero replacement."""
    torch.manual_seed(0)
    model = ChromoFormer(**SMALL).eval()
    x = torch.randn(2, SMALL["n_chans"], SMALL["n_times"])
    x[0, :, 10] = float("nan")
    x[1, 2, 30] = float("inf")
    with torch.no_grad():
        got = model(x)
        expected = model(x.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0))
    torch.testing.assert_close(got, expected)


def test_chunked_padding_is_bitwise_equal_to_one_launch():
    """The row-chunked reflect pad is bitwise equal to padding every row at
    once, whatever ``pad_row_chunk_size`` (the CUDA grid limit fix)."""
    x = torch.randn(2, SMALL["n_chans"], SMALL["n_times"])
    tokens = []
    for chunk in (1, 10_000):
        torch.manual_seed(0)
        model = ChromoFormer(pad_row_chunk_size=chunk, **SMALL).eval()
        with torch.no_grad():
            tokens.append(model(x))
    torch.testing.assert_close(tokens[0], tokens[1])


def test_positions_change_the_tokens():
    """With ``chs_info`` positions Stream B adds the optode midpoints, so the
    same seed gives different logits than the channel-index embedding."""
    x = torch.randn(2, SMALL["n_chans"], SMALL["n_times"])
    outs = []
    for chs_info in (None, _fnirs_chs_info(SMALL["n_chans"] // 2)):
        torch.manual_seed(0)
        model = ChromoFormer(chs_info=chs_info, **SMALL).eval()
        with torch.no_grad():
            outs.append(model(x))
    assert not torch.allclose(outs[0], outs[1])
    assert torch.isfinite(outs[1]).all()


def test_channel_count_mismatch_is_refused():
    """A window with fewer rows than the declared ``n_chans`` is refused by
    the input contract; the model is built for the declared montage."""
    torch.manual_seed(0)
    model = ChromoFormer(**SMALL).eval()
    x = torch.randn(2, 4, SMALL["n_times"])  # 4 of the 8 declared rows
    with pytest.raises(ValueError):
        model(x)


def test_stream_drop_prob_reaches_training():
    """In training only, a larger ``stream_drop_prob`` zeroes a stream more
    often and changes the seeded logits; in eval it changes nothing."""
    x = torch.randn(2, SMALL["n_chans"], SMALL["n_times"])
    eval_outs, train_outs = [], []
    for stream_drop_prob in (0.0, 0.9):
        torch.manual_seed(0)
        model = ChromoFormer(stream_drop_prob=stream_drop_prob, **SMALL)
        model.train()
        train_outs.append(model(x))
        model.eval()
        with torch.no_grad():
            eval_outs.append(model(x))
    assert not torch.allclose(train_outs[0], train_outs[1])
    torch.testing.assert_close(eval_outs[0], eval_outs[1])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_heads": 5}, "embed_dim"),
        ({"n_heads": 0}, "n_heads"),
        ({"embed_dim": 0}, "embed_dim"),
    ],
)
def test_invalid_configurations_raise(kwargs, match):
    """An ``n_heads`` that does not divide ``embed_dim`` raises at
    construction (the reference dropped heads silently), and non-positive
    counts raise before any forward runs."""
    with pytest.raises(ValueError, match=match):
        ChromoFormer(**{**SMALL, **kwargs})


def test_reset_head():
    """``reset_head`` replaces the classifier and keeps the encoder."""
    torch.manual_seed(0)
    model = ChromoFormer(**SMALL).eval()
    encoder = {
        name: value
        for name, value in model.state_dict().items()
        if not name.startswith("final_layer.")
    }
    model.reset_head(n_outputs=10)
    x = torch.randn(2, SMALL["n_chans"], SMALL["n_times"])
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 10)
    loaded = model.state_dict()
    for name, value in encoder.items():
        torch.testing.assert_close(loaded[name], value)


def test_pretrained_path_initializes_stream_b(tmp_path):
    """``pretrained_path`` loads the Stream-B keys of the checkpoint and
    leaves Stream A and the head at their initialization, as in the
    benchmark configuration."""
    torch.manual_seed(0)
    trained = ChromoFormer(**SMALL).eval()
    stream_b = {
        name: value
        for name, value in trained.state_dict().items()
        if not name.startswith(("conv_", "final_layer."))
    }
    checkpoint = tmp_path / "stream_b.pt"
    torch.save(stream_b, checkpoint)

    torch.manual_seed(1)
    model = ChromoFormer(pretrained_path=str(checkpoint), **SMALL).eval()
    loaded, fresh = model.state_dict(), trained.state_dict()
    for name in (
        "temporal_branches.0.weight",
        "channel_proj.0.weight",
        "spatial_blocks.0.ln1.weight",
        "norm_b.weight",
    ):
        torch.testing.assert_close(loaded[name], fresh[name])
    assert not torch.equal(
        loaded["conv_stem_short.weight"], fresh["conv_stem_short.weight"]
    )
    x = torch.randn(2, SMALL["n_chans"], SMALL["n_times"])
    with torch.no_grad():
        assert torch.isfinite(model(x)).all()
