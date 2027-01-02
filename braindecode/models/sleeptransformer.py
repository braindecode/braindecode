# Authors: Braindecode contributors
# License: BSD-3-Clause
# Independent implementation of Phan et al. (2022).
# Numerical comparison with Guido Gagliardi's PhysioEx (MIT).

from __future__ import annotations

from typing import Annotated

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode._validation import Probability, check_bounds, check_divisible
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import SinusoidalPositionalEncoding
from braindecode.modules._sleep_spectrum import _SleepSpectrum


class SleepTransformer(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""SleepTransformer from Phan et al. (2022) [phan2022sleeptransformer]_.

    :bdg-info:`Attention/Transformer`

    :Application: Sleep Staging
    :Modality: EEG
    :Task: Prediction
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``SleepTransformer(n_chans=1, n_outputs=5, n_times=63000, sfreq=100)``

    .. versionadded:: 2.2

    Predict one sleep stage per 30-second EEG epoch using context from
    both earlier and later epochs. Supply consecutive epochs from one
    recording per batch item, sampled at 100 Hz with a consistent
    electrode order. Apply any bandpass filtering before calling the model.

    Supply signals in microvolts. Multiply MNE data in volts by ``1e6``
    before calling the model. In volts, typical EEG power densities fall
    below the fixed noise floor used before conversion to decibels.

    .. figure:: ../_static/model/sleeptransformer_arch.png
        :align: center
        :alt: SleepTransformer Architecture
        :width: 100%

    .. rubric:: Architecture Overview

    For E epochs, C channels and D = C × n_freq_bins, the steps are::

        EEG                     (batch, C, 3000 * E)
        Power density           (batch, E, C, 29, n_fft // 2 + 1)
        Frame transformer       (batch * E, 29, D)
        Attention pooling       (batch, E, D)
        Sequence transformer    (batch, E, D)
        Stage logits            (batch, n_outputs, E)

    .. rubric:: Macro Components

    - **SleepTransformer.spectrum**. **Operations**. Center each two-second
      frame, apply a periodic Hamming window and compute one-sided power
      spectral density in decibels. **Role**. Represent local oscillations.
    - **SleepTransformer.epoch_encoder** and **SleepTransformer.attention**.
      **Operations**. Add sinusoidal positions, apply transformer layers and
      pool frame vectors with softmax weights from a tanh network.
      **Role**. Summarize each epoch independently.
    - **SleepTransformer.sequence_encoder**. **Operations**. Add epoch
      positions and apply a second transformer stack. **Role**. Condition
      each prediction on the entire sequence.
    - **SleepTransformer.classifier** and **SleepTransformer.final_layer**.
      **Operations**. Two dense layers with activation and dropout, then a
      linear projection. **Role**. Map each epoch to stage logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Time**. Frames advance by one second within each epoch.
      The paper used 21 epochs per sequence (``n_times=63000``).
    - **Channels**. Concatenate frequency bins in channel order per frame.
    - **Frequency**. Bin k corresponds to k × 100 / n_fft Hz.

    .. rubric:: Additional Mechanisms

    Section VI-A of the paper excludes DC. To compare with
    `PhysioEx <https://github.com/guidogagl/physioex/blob/3ae757acc558b7f7d9aaabd1f3cf699283db0553/physioex/models/sleeptransformer.py>`_
    set ``drop_dc=False``. This model uses decibel power densities as in
    that implementation's input pipeline. It omits the paper's training-set
    normalization of log amplitudes and confidence postprocessing.

    Parameters
    ----------
    n_fft : int, default=256
        Even transform length of at least 200 samples.
    n_freq_bins : int, default=128
        Number of consecutive bins retained per channel (PhysioEx d_model).
        The concatenated width must be at least two for layer normalization.
    drop_dc : bool, default=True
        Start at bin one if true, otherwise start at bin zero. With the
        default widths these choices exclude DC or Nyquist respectively.
    n_heads : int, default=8
        Attention heads in both encoders. Must divide the concatenated width.
    n_epoch_layers : int, default=4
        Number of frame transformer layers.
    n_seq_layers : int, default=4
        Number of sequence transformer layers.
    d_ff : int, default=1024
        Hidden width of each transformer's feed-forward network.
    d_clf : int, default=1024
        Width of the two classifier hidden layers.
    attention_size : int, default=128
        Hidden width of the frame scoring network.
    drop_prob : float, default=0.1
        Dropout probability in the transformer and classifier layers.
    activation : type of nn.Module, default=nn.ReLU
        Activation in feed-forward and classifier hidden layers.
    norm_eps : float, default=1e-5
        Stabilizer in transformer layer normalization.

    References
    ----------
    .. [phan2022sleeptransformer] Phan, H., Mikkelsen, K., Chén, O. Y.,
       Koch, P., Mertins, A., & De Vos, M. (2022). SleepTransformer:
       Automatic Sleep Staging With Interpretability and Uncertainty
       Quantification. IEEE Transactions on Biomedical Engineering.
       https://doi.org/10.1109/TBME.2022.3147187
    """

    _time_axis = "fixed"  # The epoch position table covers the configured sequence.
    _channel_axis = "fixed"  # Each transformer sees a fixed number of channel spectra.

    def __init__(
        self,
        # Braindecode parameters
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # Model-specific parameters
        n_fft: Annotated[int, Field(ge=200, multiple_of=2)] = 256,
        n_freq_bins: PositiveInt = 128,
        drop_dc: Annotated[bool, Field(strict=True)] = True,
        n_heads: PositiveInt = 8,
        n_epoch_layers: PositiveInt = 4,
        n_seq_layers: PositiveInt = 4,
        d_ff: PositiveInt = 1024,
        d_clf: PositiveInt = 1024,
        attention_size: PositiveInt = 128,
        drop_prob: Probability = 0.1,
        activation: type[nn.Module] = nn.ReLU,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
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
        # Spectral windows require complete epochs without padding or cropping.
        self.on_non_divisible = "error"

        rate = self._signal_param("sfreq")
        if rate is not None and rate != 100:
            raise ValueError(f"sfreq={rate} must be 100 Hz.")
        # Each 30-second epoch contains 3000 samples at 100 Hz.
        check_divisible(n_times=self.n_times, epoch_samples=3000)
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"activation={activation!r} must be an nn.Module class.")

        self.spectrum = _SleepSpectrum(n_fft=n_fft)
        self.first_bin = int(drop_dc)
        self.stop_bin = self.first_bin + n_freq_bins
        check_bounds(
            n_freq_bins=n_freq_bins,
            available_bins=n_fft // 2 + 1 - self.first_bin,
        )
        dim = self.n_chans * n_freq_bins
        if dim < 2:
            raise ValueError(f"n_chans * n_freq_bins must be at least 2, got {dim}.")
        check_divisible(token_dim=dim, n_heads=n_heads)

        # 30 seconds framed in 2-second windows at one-second steps.
        self.epoch_encoder = _build_encoder(
            29, n_epoch_layers, dim, n_heads, d_ff, drop_prob, activation, norm_eps
        )
        self.attention = nn.Sequential(
            nn.Linear(dim, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, 1, bias=False),
        )
        self.sequence_encoder = _build_encoder(
            self.n_times // 3000,
            n_seq_layers,
            dim,
            n_heads,
            d_ff,
            drop_prob,
            activation,
            norm_eps,
        )
        self.classifier = nn.Sequential(
            nn.Linear(dim, d_clf),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(d_clf, d_clf),
            activation(),
            nn.Dropout(drop_prob),
        )
        self.final_layer = nn.Linear(d_clf, self.n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, channels, samples) to (batch, outputs, epochs)."""
        if x.ndim != 3:
            raise ValueError("Expected (batch, channels, samples).")
        # Compute power separately within each epoch (B, E, C, 29, F).
        power = self.spectrum(x)
        # Group the chosen bins by electrode per frame (B, E, 29, C, bins).
        bands = power[..., self.first_bin : self.stop_bin].transpose(2, 3)
        # Process epochs independently and concatenate channels (B*E, 29, D).
        frames = self.epoch_encoder(bands.flatten(0, 1).flatten(2))
        # Normalize the learned scores across frames (B*E, 29, 1).
        weights = self.attention(frames).softmax(dim=1)
        # Restore the sequence of weighted epoch vectors (B, E, D).
        epochs = (frames * weights).sum(dim=1).unflatten(0, (x.size(0), -1))
        # Mix information across epochs (B, E, D).
        context = self.sequence_encoder(epochs)
        # Apply the same classifier to each epoch (B, E, d_clf).
        features = self.classifier(context)
        # Put the class axis before the epoch axis (B, outputs, E).
        return self.final_layer(features).transpose(1, 2)


def _build_encoder(
    length: int,
    depth: int,
    dim: int,
    n_heads: int,
    d_ff: int,
    drop_prob: float,
    activation: type[nn.Module],
    norm_eps: float,
) -> nn.Sequential:
    """Positional encoding followed by a stack of post-norm transformer layers."""
    layer = nn.TransformerEncoderLayer(
        dim,
        n_heads,
        d_ff,
        drop_prob,
        activation=activation(),
        layer_norm_eps=norm_eps,
        batch_first=True,
    )
    return nn.Sequential(
        SinusoidalPositionalEncoding(length, dim, persistent=True),
        nn.TransformerEncoder(layer, depth, enable_nested_tensor=False),
    )
