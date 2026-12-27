# Authors: Braindecode developers
# License: BSD-3-Clause

from __future__ import annotations

from numbers import Integral, Real

from torch import Tensor, nn

from braindecode.functional import init_weights_
from braindecode.models.base import EEGModuleMixin


class SepConv1D(EEGModuleMixin, nn.Module):
    r"""SepConv1D from Alvarado-González et al. (2021) [sepconv1d]_.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    Single-trial P300 detector implemented from Section 3.2 and Table 1.
    Supply stimulus-aligned EEG epochs with a consistent electrode order.
    The study filtered and standardized each channel before classification.
    The model leaves preprocessing and the choice of signal units to the caller.

    .. rubric:: Architecture Overview

    For a batch of size B, C channels, T samples, F filters and L output
    time steps, the steps are

    1. Filter each electrode independently, ``(B, C, T) -> (B, C, L)``.
    2. Mix electrodes at each step and apply tanh, ``(B, C, L) -> (B, F, L)``.
    3. Flatten in time-major order and classify,
       ``(B, L, F) -> (B, L * F) -> (B, n_outputs)``.

    .. rubric:: Macro Components

    - ``SepConv1D.depthwise`` and ``SepConv1D.pointwise``.
      **Operations** — A strided depthwise convolution followed by a pointwise
      convolution with bias. **Role** — Separate temporal filtering from spatial
      mixing so each electrode needs only one temporal kernel.
    - ``SepConv1D.final_layer``. **Operations** — A linear projection of all
      activated features. **Role** — Weight responses by latency and filter.
      Table 1 gives 25 steps and four filters, hence 100 inputs to the single
      output neuron (101 parameters with bias).

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time** — At 256 Hz the default kernel spans 62.5 ms with a 31.25 ms step.
    - **Space** — Each pointwise filter combines all electrodes.
    - **Frequency** — Temporal kernels learn their frequency responses directly.

    .. rubric:: Additional Mechanisms

    Use ``n_outputs=1`` and apply sigmoid to the logit to obtain the paper's
    binary probability. The default disables dropout as in the study. The
    convolution and readout weights use Glorot uniform initialization.

    Parameters
    ----------
    n_filters : int, default=4
        Number of pointwise output filters.
    kernel_size : int, default=16
        Temporal kernel length in samples.
    stride : int, default=8
        Step between consecutive temporal windows in samples. At least
        one window must intersect the input epoch.
    padding : int, default=4
        Zero samples added to each end of the epoch.
    activation : type[nn.Module], default=nn.Tanh
        Activation after mixing the electrodes.
    drop_prob : float, default=0.0
        Dropout probability before the linear readout.

    References
    ----------
    .. [sepconv1d] Alvarado-González, M., Fuentes-Pineda, G., & Cervantes-Ojeda, J.
       (2021). A few filters are enough: Convolutional neural network for P300
       detection. Neurocomputing, 425, 37–52.
       https://doi.org/10.1016/j.neucom.2020.10.104
    """

    _time_axis = "fixed"  # fixed: final_layer.weight
    _channel_axis = "fixed"  # fixed: depthwise.weight

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        n_filters: int = 4,
        kernel_size: int = 16,
        stride: int = 8,
        padding: int = 4,
        activation: type[nn.Module] = nn.Tanh,
        drop_prob: float = 0.0,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        for name, size in (
            ("n_chans", self.n_chans),
            ("n_times", self.n_times),
            ("n_outputs", self.n_outputs),
            ("n_filters", n_filters),
            ("kernel_size", kernel_size),
            ("stride", stride),
        ):
            if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
                raise ValueError(f"{name} must be a positive integer, got {size}.")
        if (
            isinstance(padding, bool)
            or not isinstance(padding, Integral)
            or padding < 0
        ):
            raise ValueError(f"padding must be a nonnegative integer, got {padding}.")
        if not isinstance(drop_prob, Real) or not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        # Require one complete kernel after padding both ends.
        self._min_n_times = max(1, kernel_size - 2 * padding)
        self._check_declared_n_times()
        n_steps = (self.n_times + 2 * padding - kernel_size) // stride + 1
        # First step whose end extends beyond the left padding.
        first = max(0, (padding - kernel_size) // stride + 1)
        if first * stride >= padding + self.n_times:
            raise ValueError(
                f"stride={stride} skips the entire signal with padding={padding}, "
                f"kernel_size={kernel_size} and n_times={self.n_times}."
            )

        self.depthwise = nn.Conv1d(
            self.n_chans,
            self.n_chans,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=self.n_chans,
            bias=False,
        )
        self.pointwise = nn.Conv1d(self.n_chans, n_filters, kernel_size=1)
        self.activation = activation()
        self.dropout = nn.Dropout(drop_prob)
        self.final_layer = nn.Linear(n_steps * n_filters, self.n_outputs)

        self._init_parameters()

    def _init_parameters(self) -> None:
        for layer in (self.depthwise, self.pointwise, self.final_layer):
            init_weights_(
                layer, weights={(nn.Conv1d, nn.Linear): nn.init.xavier_uniform_}
            )

    def forward(self, x: Tensor) -> Tensor:
        # Filter and subsample each channel: (batch, channels, steps).
        x = self.depthwise(x)
        # Mix channels at each latency: (batch, filters, steps).
        x = self.pointwise(x)
        # Activate the mixed responses: (batch, filters, steps).
        x = self.activation(x)
        # Keep filters from the same time step together: (batch, steps * filters).
        x = x.transpose(1, 2).flatten(1)
        # Regularize readout inputs when requested: (batch, steps * filters).
        x = self.dropout(x)
        # Project to logits: (batch, outputs).
        return self.final_layer(x)
