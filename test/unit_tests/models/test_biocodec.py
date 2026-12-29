# Authors: Kleanthis Avramidis <avramidi@usc.edu>
#
# License: BSD (3-clause)
"""BioCodec behaviour the shared model suites do not cover."""

import pytest
import torch

from braindecode.models import BioCodec


def _biocodec(**kwargs):
    """A small BioCodec whose codebooks hold values, as a checkpoint's do."""
    torch.manual_seed(0)
    small = dict(latent_dim=16, n_filters=4, n_q=2, codebook_size=8, codebook_dim=4)
    model = BioCodec(sfreq=250.0, **{**small, **kwargs}).eval()
    for level in model.quantizer.layers:
        level.codebook.normal_()
    return model


@pytest.mark.parametrize("n_times, n_tokens", [(1, 1), (12, 1), (100, 9), (240, 20)])
def test_shapes_follow_the_window(n_times, n_tokens):
    """One token per started 12 samples; the reconstruction keeps ``n_times``."""
    model, x = _biocodec(), torch.randn(2, 3, n_times)
    codes = model.tokenize(x)
    assert codes.shape == (2, 3, n_tokens, 2)
    assert model.decode(codes).shape == (2, 3, 12 * n_tokens)
    assert model(x).shape == x.shape


def test_channels_are_independent():
    # loud enough for the codes of an untrained encoder to vary
    model, x = _biocodec(), 20.0 * torch.randn(2, 3, 240)
    codes = model.tokenize(x)
    assert codes.unique().numel() > 1
    alone = torch.cat([model.tokenize(x[:, i : i + 1]) for i in range(3)], dim=1)
    assert torch.equal(codes, alone)


def test_quantizer_decode_sums_the_projected_entries():
    """``decode`` is what the residual stages took off the embedding."""
    quantizer = _biocodec().quantizer
    z = torch.randn(3, 5, 16)
    residual = z
    for level in quantizer.layers:
        unit = torch.nn.functional.normalize(level.project_in(residual), dim=-1)
        entries = torch.nn.functional.normalize(level.codebook, dim=-1)
        nearest = torch.cdist(unit, entries).argmin(dim=-1)
        residual = residual - level.project_out(level.codebook[nearest])
    torch.testing.assert_close(quantizer.decode(quantizer(z)), z - residual)


def test_input_is_not_normalized():
    model, x = _biocodec(), torch.randn(1, 2, 240)
    assert not torch.equal(model.tokenize(x), model.tokenize(10.0 * x))


def test_only_the_decoder_trains():
    model = _biocodec().train()
    codebooks = [level.codebook.clone() for level in model.quantizer.layers]
    model(torch.randn(2, 3, 100)).square().sum().backward()
    for name, parameter in model.named_parameters():
        decoder = name.startswith("final_layer.")
        assert parameter.requires_grad == decoder, name
        assert (parameter.grad is not None) == decoder, name
    for level, before in zip(model.quantizer.layers, codebooks, strict=True):
        assert torch.equal(level.codebook, before)
