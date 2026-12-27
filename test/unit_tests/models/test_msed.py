"""Behavior of the split-stream sleep event detector."""

import math

import numpy as np
import pytest
import torch

from braindecode.models import MSED


def _detector(**kwargs):
    params = dict(
        n_outputs=4,
        n_chans=10,
        n_times=120,
        sfreq=1,
        encoder_widths=(4,),
        recurrent_n_hidden=3,
        attention_n_hidden=2,
    )
    return MSED(**(params | kwargs))


def test_msed_multiscale_predictions():
    """120 seconds gives 80 short, 16 middle and 8 long anchors."""
    model = _detector().eval()
    logits, offsets = model(torch.ones(1, 10, 120))
    assert logits.shape == (1, 104, 4)
    assert offsets.shape == (1, 104, 2)
    torch.testing.assert_close(
        model.anchors[[0, 79, 80, 96, 103]] * 120,
        torch.tensor([[0.75, 3], [119.25, 3], [3.75, 15], [7.5, 30], [112.5, 30]]),
    )


def test_msed_numpy_widths():
    """The GRU accepts native integer sizes even for NumPy-derived widths."""
    model = _detector(encoder_widths=(np.int64(4),), recurrent_n_hidden=np.int64(3))
    logits, _ = model(torch.zeros(1, 10, 120))
    assert logits.shape == (1, 104, 4)


def test_msed_decode():
    """Keep the stronger duplicate and a different class at the same time."""
    model = _detector(n_times=8, default_event_sizes=(2,), factor_overlap=1)
    logits = torch.zeros(2, 4, 4)
    logits[0, :, 1] = torch.tensor([3, 4, 0, 1])
    logits[0, 2, 2] = 5
    logits[1, :, 0] = 6  # background only
    offsets = torch.zeros(2, 4, 2)
    # Move three anchors to starts 0.25, 0.5, 0.5 s, each 4 s long.
    offsets[0, :3, 0] = torch.tensor([0.625, -0.25, -1.25])
    offsets[0, :3, 1] = math.log(2)
    assert model.decode(logits, offsets) == [
        [(0.0625, 0.5625, 0), (0.0625, 0.5625, 1)],
        [],
    ]


def test_msed_half_precision_decode():
    """An exponent of 12 overflows float16 before multiplying by the anchor width."""
    model = _detector(n_times=4, n_outputs=2, default_event_sizes=(2,))
    logits = torch.tensor([[[0, 3], [3, 0], [3, 0], [3, 0]]], dtype=torch.float16)
    offsets = torch.zeros(1, 4, 2, dtype=torch.float16)
    offsets[0, 0, 1] = 12
    (events,) = model.decode(logits, offsets)
    start, end, _ = events[0]
    assert end - start == pytest.approx(0.5 * math.exp(12))


@pytest.mark.parametrize("log_width", [float("nan"), 100.0, -100.0])
def test_msed_invalid_event_width(log_width):
    """Reject nonfinite or collapsed foreground intervals before suppression."""
    model = _detector(n_times=4, n_outputs=2, default_event_sizes=(2,))
    logits = torch.tensor([[[0.0, 3.0], [3.0, 0.0], [3.0, 0.0], [3.0, 0.0]]])
    offsets = torch.zeros(1, 4, 2)
    offsets[0, 0, 1] = log_width
    with pytest.raises(ValueError, match="offsets"):
        model.decode(logits, offsets)


def test_msed_class_thresholds():
    """The released settings apply separate thresholds to each event class."""
    model = _detector(n_times=3, default_event_sizes=(2,))
    logits = torch.eye(4)[1:].unsqueeze(0) * 2
    offsets = torch.zeros(1, 3, 2)
    events = model.decode(logits, offsets, threshold=(0.64, 0.66, 0.9))
    assert [label for _, _, label in events[0]] == [0, 1]


def test_msed_invalid_reset():
    with pytest.raises(ValueError, match="n_outputs"):
        _detector().reset_head(1)


def test_msed_threshold_boundaries():
    """A score equal to threshold fails, IoU equal to threshold survives."""
    model = _detector(n_times=4, n_outputs=2, default_event_sizes=(2,))
    logits = torch.tensor([[[0.0, 3.0], [0.0, 2.0], [0.0, 0.0], [3.0, 0.0]]])
    offsets = torch.zeros(1, 4, 2)
    offsets[0, 1, 0] = -0.5
    offsets[0, 1, 1] = math.log(0.5)
    assert model.decode(logits, offsets, threshold=0.5) == [
        [(-0.125, 0.375, 0), (0.0, 0.25, 0)]
    ]


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_chans", 9),
        ("n_chans", 10.0),
        ("n_times", 120.4),
        ("n_outputs", 2.5),
        ("stride", True),
        ("encoder_widths", (True,)),
        ("n_outputs", 1),
        ("sfreq", 0),
        ("n_times", 14),
        ("encoder_widths", ()),
        ("encoder_widths", (0,)),
        ("kernel_size", 0),
        ("kernel_size", 2),
        ("stride", 0),
        ("recurrent_n_hidden", 0),
        ("attention_n_hidden", 0),
        ("default_event_sizes", ()),
        ("default_event_sizes", (0,)),
        ("factor_overlap", 0),
        ("norm_eps", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1.1),
        ("activation", None),
    ],
)
def test_msed_invalid_configuration(name, value):
    with pytest.raises(ValueError, match=name):
        _detector(**{name: value})


@pytest.mark.parametrize(
    "name,value",
    [
        ("threshold", 2),
        ("max_iou", 2),
        ("threshold", (0.2, 0.3)),
        ("threshold", (0.0, 0.0, -1.0)),
    ],
)
def test_msed_invalid_threshold(name, value):
    model = _detector()
    with pytest.raises(ValueError, match=name):
        model.decode(torch.zeros(1, 104, 4), torch.zeros(1, 104, 2), **{name: value})


def test_msed_incompatible_predictions():
    model = _detector()
    with pytest.raises(ValueError, match="logits"):
        model.decode(torch.zeros(1, 104, 2), torch.zeros(1, 104, 4))
    with pytest.raises(ValueError, match="offsets"):
        model.decode(torch.zeros(1, 104, 4), torch.zeros(1, 1, 2))
