"""Check LUNA ONNX predictions on inputs with nearly empty frequency bins."""

import pytest
import torch

from braindecode.models import LUNA
from test.unit_tests.models._onnx import check_onnx, requires_onnx_export


@requires_onnx_export
@pytest.mark.parametrize("batch_size", [1, 2])
def test_luna_onnx_spectral_phase(batch_size, tmp_path):
    patch_size = 40
    n_times = 4 * patch_size
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = LUNA(
            n_chans=3,
            n_outputs=2,
            n_times=n_times,
            patch_size=patch_size,
            embed_dim=32,
            depth=1,
            num_heads=4,
        ).eval()
        x = torch.randn(batch_size, 3, n_times)
        patches = torch.randn_like(x).unflatten(-1, (-1, patch_size))
        centered = (patches - patches.mean(dim=-1, keepdim=True)).flatten(-2)
        angles = 2 * torch.pi * torch.arange(n_times) / patch_size
        harmonics = (3 * angles + 0.1).sin() - (6 * angles).cos()
        periodic = harmonics[:patch_size].repeat(n_times // patch_size)
        period_four = torch.tensor([0.0, 1.0, 0.0, -1.0]).repeat(n_times // 4)
        amplitudes = torch.arange(1, batch_size * 3 + 1).reshape(batch_size, 3, 1) / 4
        check_onnx(
            model,
            x,
            tmp_path,
            probes=[
                torch.randn_like(x),
                centered,
                amplitudes * period_four,
                amplitudes * periodic,
                amplitudes * harmonics,
            ],
        )
