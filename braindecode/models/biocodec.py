# Authors: Kleanthis Avramidis <avramidi@usc.edu>
#
# License: MIT
# Reference implementation and weights: https://github.com/klean2050/BioCodec-release (MIT);
# its SEANet autoencoder derives from Meta's EnCodec (MIT).
"""BioCodec: a neural codec that tokenizes single-channel biosignals."""

from __future__ import annotations

import torch
from pydantic import NonNegativeInt, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import Sizes, warn_if_sfreq_differs
from braindecode.modules import SEANetDecoder, SEANetEncoder
from braindecode.modules.quantization import _BioCodecQuantizer


class BioCodec(EEGModuleMixin, nn.Module, license="mit"):
    r"""BioCodec from Avramidis et al. (2025) [biocodec]_.

    :bdg-danger:`Foundation Model` :bdg-success:`Convolution` :bdg-secondary:`Recurrent`

    :Application: General
    :Modality: EEG
    :Task: Pretraining, Tokenization
    :Inputs: n_chans, n_times
    :Example: ``BioCodec(n_chans=22, n_times=1000, sfreq=250)``

    .. figure:: ../_static/model/biocodec_arch.png
       :align: center
       :alt: BioCodec framework
       :width: 100%

       The BioCodec framework is pre-trained on single-channel biosignals via a
       neural codec which comprises a SEANet autoencoder and residual vector
       quantization (RVQ). Quantized embeddings (with quantization error
       :math:`L_w`) are pre-trained for signal reconstruction on time (:math:`L_t`)
       and frequency (multiscale :math:`L_f`) domain. For downstream inference,
       they are fed into two single-layer transformers across time (T) and channels
       (M) with an MLP head. From [biocodec]_ (CC BY 4.0).

    .. versionadded:: 2.2

    BioCodec is a representation learning framework inspired by neural codecs to
    capture low-level signal characteristics in the form of discrete tokens. It
    treats multi-channel inputs as collections of independent 1D sequences.
    Reference implementation: `klean2050/BioCodec-release
    <https://github.com/klean2050/BioCodec-release>`_.

    .. rubric:: Architecture Overview

    ::

        (batch, n_chans, n_times)
          -> SEANet encoder        (batch * n_chans, n_tokens, latent_dim)
          -> residual quantizer    (batch, n_chans, n_tokens, n_q) codes
          -> quantized embedding   (batch * n_chans, n_tokens, latent_dim)
          -> SEANet decoder        (batch, n_chans, n_times)

    with ``n_tokens = ceil(n_times / prod(ratios))``.

    :meth:`tokenize` returns the codes, :meth:`decode` the signal of given codes.
    The encoder and the quantizer are frozen.

    .. rubric:: Macro Components

    ``BioCodec.encoder`` (:class:`~braindecode.modules.SEANetEncoder`)
        **Operations.** Causal 1D convolutional stem, strided downsampling blocks
        with ELU residual units (ratios applied in reverse order), a two-layer
        LSTM, and an output projection to ``latent_dim``. **Role.** Maps each
        independent channel waveform to one latent vector every ``prod(ratios)``
        samples.

    ``BioCodec.quantizer``
        **Operations.** ``n_q`` frozen residual vector quantization stages that
        L2-normalize projected residuals and codebook entries in at least
        ``float32`` and select nearest entries by cosine similarity. **Role.**
        Discretizes each latent step into ``n_q`` integer code indices and
        reconstructs quantized embeddings by summing projected codebook entries.

    ``BioCodec.final_layer`` (:class:`~braindecode.modules.SEANetDecoder`)
        **Operations.** Causal 1D projection, a two-layer LSTM, transposed
        convolutional upsampling blocks mirroring ``ratios``, and a final 1D
        convolution cropped to ``n_times``. **Role.** Reconstructs each channel
        waveform from the quantized embeddings.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** causal strided convolutions and a two-layer LSTM downsample
      and upsample each channel at ``prod(ratios)`` samples per token (12 samples,
      or 48 ms at 250 Hz, by default).
    - **Spatial:** none inside the codec; channels are folded into the batch axis
      and tokenized independently, so any channel count is accepted natively.
    - **Spectral:** no explicit spectral branch at inference (multiscale spectral
      loss :math:`L_f` is used only during pretraining).

    .. rubric:: Additional Mechanisms

    - ``encoder`` and ``quantizer`` have ``requires_grad=False`` because
      ``argmax`` passes no gradient and the frozen cosine-similarity codebooks carry
      no EMA training buffers; only ``final_layer`` remains trainable.
    - Windows whose ``n_times`` is not a multiple of ``prod(ratios)`` yield
      ``ceil(n_times / prod(ratios))`` tokens in :meth:`tokenize`, and
      :meth:`forward` crops the decoded waveform back to ``n_times``.

    .. rubric:: Pretrained Weights

    The input is expected at 250 Hz, bandpass-filtered at 0.5-100 Hz and z-scored
    along the time dimension at session level.

    The converted weights are on the Hugging Face Hub, at
    ``braindecode/biocodec-pretrained``. They are loaded with::

        from braindecode.models import BioCodec
        model = BioCodec.from_pretrained("braindecode/biocodec-pretrained")

    Parameters
    ----------
    latent_dim : int, default=128
        Width of the encoder output and of the quantized embedding.
    n_filters : int, default=32
        Filters of the first encoder convolution; each downsampling doubles them.
    ratios : sequence of int, default=(3, 2, 2)
        Downsampling ratios, applied in reverse order by the encoder.
    kernel_size : int, default=3
        Kernel size of the first convolution of the encoder and of the decoder.
    last_kernel_size : int, default=3
        Kernel size of the last convolution of the encoder and of the decoder.
    n_residual_layers : int, default=2
        Residual blocks per downsampling or upsampling stage.
    n_q : int, default=6
        Number of residual quantization stages.
    codebook_size : int, default=256
        Entries per codebook.
    codebook_dim : int, default=16
        Dimensions of a codebook entry.
    channel_strategy : str, default="native"
        How another montage reaches the tokenizer; see
        :class:`~braindecode.models.base.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None, default=None
        Options of ``channel_strategy``.

    References
    ----------
    .. [biocodec] Avramidis, K., Feng, T., Jeong, W., Lee, J., Cui, W., Leahy,
       R. M., & Narayanan, S. (2025). Neural Codecs as Biosignal Tokenizers.
       arXiv:2510.09095. https://arxiv.org/abs/2510.09095
    """

    _time_axis = "free"
    _channel_axis = "free"

    def __init__(
        self,
        # signal parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # model parameters
        latent_dim: PositiveInt = 128,
        n_filters: PositiveInt = 32,
        ratios: Sizes = (3, 2, 2),
        kernel_size: PositiveInt = 3,
        last_kernel_size: PositiveInt = 3,
        n_residual_layers: NonNegativeInt = 2,
        n_q: PositiveInt = 6,
        codebook_size: PositiveInt = 256,
        codebook_dim: PositiveInt = 16,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
            channel_strategy=channel_strategy,
            channel_strategy_kwargs=channel_strategy_kwargs,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq
        # The released checkpoint runs at 250 Hz.
        warn_if_sfreq_differs("BioCodec", self._sfreq, 250.0)

        self.encoder = SEANetEncoder(
            latent_dim,
            n_filters,
            ratios,
            kernel_size=kernel_size,
            last_kernel_size=last_kernel_size,
            n_residual_layers=n_residual_layers,
            compress=1,
            true_skip=True,
            causal=True,
        )
        self.quantizer = _BioCodecQuantizer(
            latent_dim, codebook_dim, codebook_size, n_q
        )
        # argmax passes no gradient back, and nothing updates the codebooks
        self.encoder.requires_grad_(False)
        self.quantizer.requires_grad_(False)
        self.final_layer = SEANetDecoder(
            latent_dim,
            n_filters,
            ratios,
            kernel_size=kernel_size,
            last_kernel_size=last_kernel_size,
            n_residual_layers=n_residual_layers,
            compress=1,
            true_skip=True,
            causal=True,
        )
        self._min_n_times = 1

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """Codes ``(batch, n_chans, n_tokens, n_q)`` of ``x``.

        ``x`` is ``(batch, n_chans, n_times)``, with any number of channels.
        """
        batch, chans, _ = x.shape
        # one channel per row: (batch * n_chans, 1, n_times)
        x = x.reshape(batch * chans, 1, -1)
        # embeddings: (batch * n_chans, n_tokens, latent_dim)
        z = self.encoder(x).transpose(1, 2)
        # code indices: (batch * n_chans, n_tokens, n_q)
        codes = self.quantizer(z)
        # split the channels: (batch, n_chans, n_tokens, n_q)
        return codes.reshape(batch, chans, -1, codes.shape[-1])

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Signal ``(batch, n_chans, n_tokens * prod(ratios))`` of ``codes``.

        ``codes`` is ``(batch, n_chans, n_tokens, n_q)``, from :meth:`tokenize`.
        """
        batch, chans, tokens, stages = codes.shape
        # one channel per row: (batch * n_chans, n_tokens, n_q)
        codes = codes.reshape(batch * chans, tokens, stages)
        # quantized embeddings: (batch * n_chans, n_tokens, latent_dim)
        z = self.quantizer.decode(codes)
        # signal: (batch * n_chans, 1, n_tokens * prod(ratios))
        x = self.final_layer(z.transpose(1, 2))
        # split the channels: (batch, n_chans, n_tokens * prod(ratios))
        return x.reshape(batch, chans, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct ``x``, of shape ``(batch, n_chans, n_times)``."""
        # code indices: (batch, n_chans, n_tokens, n_q)
        codes = self.tokenize(x)
        # drop the samples that complete the last token: (batch, n_chans, n_times)
        return self.decode(codes)[..., : x.shape[-1]]
