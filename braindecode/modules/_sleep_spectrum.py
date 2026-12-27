# Authors: Braindecode contributors
# License: BSD-3-Clause
"""One-sided spectral densities for 30-second sleep-staging epochs."""

from numbers import Integral

import torch
from torch import nn

from braindecode.functional import spectral_input


class _SleepSpectrum(nn.Module):
    """Transform (batch, channels, samples) into (batch, epochs, channels, 29, bins).

    At 100 Hz the reference protocol uses two-second Hamming windows stepped
    by one second within each epoch. Detrend each frame before windowing.
    The PSD uses SciPy's density normalization and a float32 noise floor.
    """

    def __init__(self, *, n_fft: int) -> None:
        super().__init__()
        if not isinstance(n_fft, Integral) or n_fft < 200 or n_fft % 2:
            raise ValueError(f"n_fft={n_fft} must be an even integer of at least 200.")
        self.n_fft = int(n_fft)
        # One-sided power doubles paired frequencies, excluding DC and Nyquist.
        scale = torch.full((self.n_fft // 2 + 1,), 2.0)
        scale[0] = scale[-1] = 1.0
        self.register_buffer("scale", scale)
        self.eps = torch.finfo(torch.float32).eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-1) == 0 or x.size(-1) % 3000 != 0:
            raise ValueError("Expected complete sleep epochs of 3000 samples.")
        # Separate epochs before framing to avoid crossing boundaries (B,E,C,3000).
        epochs = spectral_input(x).unflatten(-1, (-1, 3000)).transpose(1, 2)
        # Use 50 percent overlap (B,E,C,29,200).
        frames = epochs.unfold(-1, 200, 100)
        # Remove the local DC offset (B,E,C,29,200).
        centered = frames - frames.mean(dim=-1, keepdim=True)
        # ONNX HammingWindow uses different coefficients. Keep SciPy's
        # periodic 0.54 / 0.46 taper on both execution paths (200,).
        phase = torch.arange(200, dtype=frames.dtype, device=frames.device)
        window = 0.54 - 0.46 * torch.cos(phase * (2 * torch.pi / 200))
        # Zero-pad the tapered frames and square magnitudes (B,E,C,29,F).
        power = torch.fft.rfft(centered * window, n=self.n_fft).abs().square()
        # Divide by sampling rate times taper energy (B,E,C,29,F).
        density = power * self.scale.to(power) / (100 * window.square().sum())
        # Return decibels on the input device and dtype (B,E,C,29,F).
        return (10 * torch.log10(density + self.eps)).to(x)
