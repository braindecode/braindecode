"""Behavioral checks for hierarchical sleep staging."""

import numpy as np
import pytest
import torch
from scipy.signal import spectrogram
from torch import nn

from braindecode.models import SleepTransformer


def test_sleeptransformer_rejects_scalar_tokens():
    """Layer normalization of one scalar would erase the input."""
    with pytest.raises(ValueError, match="n_freq_bins"):
        make_model(n_chans=1, n_heads=1, n_freq_bins=1)


def make_model(**kwargs):
    params = dict(
        n_chans=2,
        n_outputs=5,
        n_times=6000,
        n_freq_bins=8,
        n_heads=2,
        n_epoch_layers=1,
        n_seq_layers=2,
        d_ff=13,
        d_clf=11,
        attention_size=7,
        drop_prob=0.2,
        activation=nn.GELU,
        norm_eps=1e-4,
    )
    return SleepTransformer(**{**params, **kwargs})


@pytest.mark.parametrize(
    "param,value",
    [
        ("n_chans", 0),
        ("n_outputs", 0),
        ("activation", "ReLU"),
        ("n_times", 0),
        ("n_times", 3001),
        ("sfreq", 128),
        ("n_fft", 199),
        ("n_fft", 255),
        ("n_freq_bins", 0),
        ("n_freq_bins", 129),
        ("n_heads", 0),
        ("n_heads", 3),
        ("n_epoch_layers", 0),
        ("n_seq_layers", 0),
        ("attention_size", 0),
        ("d_ff", 0),
        ("d_clf", 0),
        ("norm_eps", 0),
        ("drop_prob", -0.1),
        ("drop_prob", 1.1),
        ("drop_dc", 1),
    ],
)
def test_invalid_configuration(param, value):
    with pytest.raises(ValueError, match=param):
        make_model(**{param: value})


@pytest.mark.parametrize(
    "shape, reason",
    [
        ((2, 1, 6000), "n_chans"),
        ((2, 2, 3000), "n_times"),
        ((2, 2, 6000, 1), "n_times"),
        ((2, 2, 1, 6000), "Expected"),
    ],
)
def test_input_geometry(shape, reason):
    with pytest.raises(ValueError, match=reason):
        make_model()(torch.zeros(shape))


@pytest.mark.parametrize("options,first", [({}, 1), ({"drop_dc": False}, 0)])
def test_band_selection_and_channel_order(options, first):
    """Inspect the frame tokens against independent SciPy spectra."""
    x = torch.randn(2, 2, 6000, dtype=torch.float64)
    model = make_model(n_fft=240, **options).double().eval()
    tokens = []
    model.epoch_encoder.register_forward_pre_hook(
        lambda m, args: tokens.append(args[0])
    )
    model(x)
    _, _, power = spectrogram(
        x.numpy().reshape(2, 2, 2, 3000),
        fs=100,
        nfft=240,
        window="hamming",
        nperseg=200,
        noverlap=100,
    )
    db = 10 * np.log10(power + np.finfo(np.float32).eps)
    expected = db[..., first : first + 8, :].transpose(0, 2, 4, 1, 3).reshape(4, 29, 16)
    torch.testing.assert_close(
        tokens[0], torch.from_numpy(expected), atol=1e-5, rtol=1e-6
    )


def test_attention_context_and_batch_independence():
    torch.manual_seed(70)
    model = make_model().eval()
    x = torch.randn(2, 2, 6000, requires_grad=True)
    frames, pooled = [], []
    model.epoch_encoder.register_forward_hook(lambda m, args, y: frames.append(y))
    model.sequence_encoder.register_forward_pre_hook(
        lambda m, args: pooled.append(args[0])
    )
    logits = model(x)
    assert logits.shape == (2, 5, 2)
    scores = model.attention(frames[0]).squeeze(-1)
    expected = torch.einsum("bt,btd->bd", scores.softmax(-1), frames[0]).reshape(
        2, 2, 16
    )
    torch.testing.assert_close(pooled[0], expected)
    logits[0, 0, 0].backward()
    assert x.grad[0, :, 3000:].abs().max() > 0
    assert torch.count_nonzero(x.grad[1]) == 0
    torch.testing.assert_close(model(x[:1]), logits[:1])


def test_configured_encoders_and_classifier():
    model = make_model()
    assert model.attention[0].out_features == 7
    assert model.final_layer.in_features == 11
    for encoder, depth in [(model.epoch_encoder, 1), (model.sequence_encoder, 2)]:
        layers = [
            layer
            for layer in encoder.modules()
            if isinstance(layer, nn.TransformerEncoderLayer)
        ]
        assert len(layers) == depth
        assert layers[0].self_attn.num_heads == 2
        assert layers[0].linear1.out_features == 13
        assert layers[0].norm1.eps == 1e-4
        assert isinstance(layers[0].activation, nn.GELU)
        assert layers[0].dropout.p == 0.2
    assert isinstance(model.classifier[1], nn.GELU)
    assert model.classifier[2].p == 0.2


def test_sequence_roundtrip():
    """Rebuild the sequence head and keep the alternative input convention."""
    model = make_model(drop_dc=False).eval()
    data = torch.randn(2, 2, 6000)
    restored = SleepTransformer.from_config(model.get_config()).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(data), model(data))
    restored.reset_head(3)
    logits = restored(data)
    assert logits.shape == (2, 3, 2)
    loss = nn.functional.cross_entropy(logits, torch.tensor([[0, 1], [2, 0]]))
    loss.backward()
    assert torch.isfinite(restored.final_layer.weight.grad).all()


def test_frame_and_epoch_positions():
    torch.manual_seed(5)
    model = make_model().eval().double()
    frames = torch.randn(2, 29, 16, dtype=torch.float64)
    assert not torch.allclose(
        model.epoch_encoder(frames), model.epoch_encoder(frames.flip(1)).flip(1)
    )
    x = torch.randn(1, 2, 6000, dtype=torch.float64)
    assert not torch.allclose(model(x), model(x.roll(3000, -1)).flip(-1))


@pytest.mark.parametrize("length", [5999, 6001])
def test_incomplete_epoch(length):
    """The model must not crop or pad a partial epoch before spectral estimation."""
    with pytest.raises(ValueError, match="n_times"):
        make_model()(torch.zeros(1, 2, length))


def test_sleeptransformer_meta_reload():
    """Both position tables must survive materialization from the meta device."""
    model = make_model().eval()
    with torch.device("meta"):
        restored = make_model()
    restored.to_empty(device="cpu")
    restored.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(1, 2, 6000)
    torch.testing.assert_close(restored.eval()(x), model(x), atol=0, rtol=0)


def test_sleeptransformer_microvolt_input():
    """A 10 microvolt peak sinusoid has predictable Hamming-window peak density."""
    model = make_model(n_fft=200, n_chans=1, n_times=3000).double().eval()
    spectra = []
    model.spectrum.register_forward_hook(lambda _, args, result: spectra.append(result))
    time = torch.arange(3000, dtype=torch.float64) / 100
    volts = 1e-5 * torch.sin(2 * torch.pi * 10 * time)
    # Convert MNE volts to microvolts before estimating power.
    model((volts * 1e6).view(1, 1, -1))
    db = spectra[0]
    # The coherent gain is 0.54 and the mean-square taper is 0.54² + 0.46² / 2.
    peak = 100 * 0.54**2 / (0.54**2 + 0.46**2 / 2)
    expected = 10 * np.log10(peak + np.finfo(np.float32).eps)
    torch.testing.assert_close(db[..., 20], torch.full_like(db[..., 20], expected))
