from typing import Dict, Optional, Union
from warnings import warn

import torch
import torch.nn as nn
from pydantic import NonNegativeInt, PositiveInt

from braindecode.functional import check_ch_mask, masked_mean, spectral_input
from braindecode.models.base import (
    EEGModuleMixin,
    deprecated_init_flags,
    deprecated_init_kwargs,
)
from braindecode.models.util import Probability, warn_if_sfreq_differs
from braindecode.modules import SinusoidalPositionalEncoding
from braindecode.modules.linear_attention import LinearAttentionTransformer

# -----------------------------------------------------------------------------
# Canonical BIOT channel order: the 18-channel TCP bipolar montage used by
# BIOT's shhs-prest and six-datasets pretrained checkpoints.
# Source: https://github.com/ycq091044/BIOT (README + datasets/TUAB/process.py
# + datasets/SHHS/process.py). Indices 0-15 are the TCP 16-channel bipolar
# derivations; indices 16-17 are SHHS differential channels. Under a
# ``channel_strategy`` the channel layer forms each one as V(A) - V(B).
# -----------------------------------------------------------------------------
BIOT_CHANNEL_ORDER = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "C3-A2",
    "C4-A1",
]


@deprecated_init_kwargs(removed_in="3.0", num_layers="n_layers")
@deprecated_init_flags(
    return_feature=("logits", "features"),
)
class BIOT(EEGModuleMixin, nn.Module):
    r"""BIOT from Yang et al (2023) [Yang2023]_

    :bdg-danger:`Foundation Model`

    .. figure:: ../_static/model/biot.jpg
       :align: center
       :alt: BioT

    BIOT: Cross-data Biosignal Learning in the Wild.

    BIOT is a foundation model for biosignal classification. It is
    a wrapper around the `BIOTEncoder` and `ClassificationHead` modules.

    It is designed for N-dimensional biosignal data such as EEG, ECG, etc.
    The method was proposed by Yang et al. [Yang2023]_ and the code is
    available at [Code2023]_

    The model is trained with a contrastive loss on large EEG datasets
    TUH Abnormal EEG Corpus with 400K samples and Sleep Heart Health Study
    5M. Here, we only provide the model architecture, not the pre-trained
    weights or contrastive loss training.

    The architecture is based on the `LinearAttentionTransformer` and
    `PatchFrequencyEmbedding` modules.
    The `BIOTEncoder` is a transformer that takes the input data and outputs
    a fixed-size representation of the input data. More details are
    present in the `BIOTEncoder` class.

    The `ClassificationHead` is an ELU activation layer, followed by a simple
    linear layer that takes the output of the `BIOTEncoder` and outputs
    the classification probabilities.

    .. important::
       **Pre-trained Weights Available**

       This model has pre-trained weights available on the Hugging Face Hub.
       You can load them using:

       .. code-block:: python

           from braindecode.models import BIOT

           # Load the original pre-trained model from Hugging Face Hub
           # For 16-channel models:
           model = BIOT.from_pretrained("braindecode/biot-pretrained-prest-16chs")

           # For 18-channel models:
           model = BIOT.from_pretrained("braindecode/biot-pretrained-shhs-prest-18chs")
           model = BIOT.from_pretrained("braindecode/biot-pretrained-six-datasets-18chs")

       To push your own trained model to the Hub:

       .. code-block:: python

           # After training your model
           model.push_to_hub(
               repo_id="username/my-biot-model", commit_message="Upload trained BIOT model"
           )

       Requires installing ``braindecode[hub]`` for Hub integration.

    .. versionadded:: 0.9

    Parameters
    ----------
    embed_dim : int, optional
        The size of the embedding layer, by default 256
    num_heads : int, optional
        The number of attention heads, by default 8
    n_layers : int, optional
        The number of transformer layers, by default 4
    activation : nn.Module, default=nn.ELU
        Activation function class to apply. Should be a PyTorch activation
        module class like ``nn.ReLU`` or ``nn.ELU``. Default is ``nn.ELU``.
    drop_prob : float, default=0.5
        Dropout probability of the positional encoding in the encoder.
    max_seq_len : int, default=1024
        Accepted, but the encoder does not use it.
    att_drop_prob : float, default=0.2
        Accepted, but the encoder does not use it.
    att_layer_drop_prob : float, default=0.2
        Dropout probability applied right after the self-attention layer of
        the encoder.
    hop_length : int, optional
        The hop length for the torch.stft transformation in the
        encoder. The default is 100.
    return_feature : bool, optional
        Deprecated, removed in 2.3: call ``model(x, return_features=True)`` instead.
        Changing the output for the neural network. Default is single tensor
        when return_feature is True, return embedding space too.
        Default is False.
    sfreq : int, optional
        The sfreq parameter for the encoder. The default is 200, unless
        ``n_times`` and ``input_window_seconds`` are both given, in which
        case it is inferred from them.
    num_layers : int, optional
        Deprecated, removed in 3.0: pass ``n_layers`` instead.

    References
    ----------
    .. [Yang2023] Yang, C., Westover, M.B. and Sun, J., 2023, November. BIOT:
       Biosignal Transformer for Cross-data Learning in the Wild. In Thirty-seventh
       Conference on Neural Information Processing Systems, NeurIPS.
    .. [Code2023] Yang, C., Westover, M.B. and Sun, J., 2023. BIOT
       Biosignal Transformer for Cross-data Learning in the Wild.
       GitHub https://github.com/ycq091044/BIOT (accessed 2024-02-13)
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: encoder.channel_tokens.weight is sized by n_chans

    _channel_target = BIOT_CHANNEL_ORDER

    def __init__(
        self,
        embed_dim: PositiveInt = 256,
        num_heads: PositiveInt = 8,
        n_layers: NonNegativeInt = 4,
        sfreq: float | None = None,
        hop_length: PositiveInt = 100,
        return_feature: bool = False,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        activation: type[nn.Module] = nn.ELU,
        drop_prob: Probability = 0.5,
        # Parameters for the encoder
        max_seq_len: PositiveInt | None = 1024,
        att_drop_prob: Probability | None = 0.2,
        att_layer_drop_prob: Probability = 0.2,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
        *,
        num_layers: NonNegativeInt | None = None,
    ) -> None:
        if sfreq is None and (n_times is None or input_window_seconds is None):
            sfreq = 200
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
        self.embed_dim = embed_dim
        self.hop_length = hop_length
        self.num_heads = num_heads
        self.n_layers = n_layers
        self.num_layers = n_layers
        warn_if_sfreq_differs("BIOT", self.sfreq, 200)
        if self.n_chans > embed_dim:
            warn(
                "The number of channels is larger than the embedding size. "
                + "This may cause overfitting. Consider using a larger "
                + "embedding size or a smaller number of channels.",
                UserWarning,
            )
        if self.hop_length > self.sfreq:
            warn(
                "The hop length is larger than the sampling frequency. "
                + "This may cause aliasing. Consider using a smaller "
                "hop length. Using sfreq // 2 instead.",
                UserWarning,
            )
            # torch.stft needs an int, and sfreq is usually a float
            hop_length = int(self.sfreq // 2)
            self.hop_length = hop_length

        if self.input_window_seconds < 1.0:
            warning_msg = (
                "The input window is less than 1 second, which may not be "
                "sufficient for the model to learn meaningful representations."
                "Changing the `n_fft` to `n_times`."
            )
            warn(warning_msg, UserWarning)
            self.n_fft = self.n_times
        else:
            self.n_fft = int(self.sfreq)

        self.encoder = _BIOTEncoder(
            emb_size=self.embed_dim,
            num_heads=self.num_heads,
            n_layers=self.n_layers,
            n_chans=self.n_chans,
            n_fft=self.n_fft,
            hop_length=hop_length,
            drop_prob=drop_prob,
            max_seq_len=max_seq_len,
            attn_dropout=att_drop_prob,
            attn_layer_dropout=att_layer_drop_prob,
        )

        self._head_activation = activation
        self.final_layer = _ClassificationHead(
            emb_size=self.embed_dim,
            n_outputs=self.n_outputs,
            activation=activation,
        )
        self._min_n_times = max(1, self.n_fft)

    def _accepts_any_n_chans(self, args: tuple, kwargs: dict) -> bool:
        if super()._accepts_any_n_chans(args, kwargs):
            return True
        x = self._first_input(args, kwargs)
        return x is not None and x.ndim >= 2 and 1 <= x.shape[1] <= self.n_chans

    def reset_head(self, n_outputs: int) -> None:
        self._n_outputs = n_outputs
        self._update_init_kwargs(n_outputs=n_outputs)
        self.final_layer = _ClassificationHead(
            emb_size=self.embed_dim,
            n_outputs=n_outputs,
            activation=self._head_activation,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        ch_mask: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """
        Pass the input through the BIOT encoder, and then through the
        classification head.

        Parameters
        ----------
        x: Tensor
            (batch_size, n_channels, n_times)
        return_features : bool
            If True, return a dict with ``"features"``, ``"cls_token"`` and
            ``"tokens"`` instead of the classification output.
        ch_mask : torch.Tensor, optional
            ``(batch, n_chans)`` mask of real channels, see
            :func:`~braindecode.functional.check_ch_mask`. Padded channels are
            never attended to nor pooled; channel tokens follow the position.

        Returns
        -------
        torch.Tensor or dict
            Default: ``torch.Tensor`` of shape ``(batch_size, n_outputs)``.
            If ``return_features=True``: ``dict`` with ``"features"``
            ``(batch_size, emb_size)``, the mean of the tokens, ``"cls_token"``
            (``None``) and ``"tokens"`` ``(batch_size, n_channels, n_patches,
            emb_size)``, the transformer output, zero for padded channels.
        """
        ch_mask = check_ch_mask(ch_mask, x)
        tokens, token_mask = self.encoder(x, ch_mask=ch_mask)
        emb = masked_mean(tokens, token_mask, [1])

        if return_features:
            tokens = tokens.unflatten(1, (x.shape[1], -1))
            if ch_mask is not None:
                tokens = tokens.masked_fill(~ch_mask[:, :, None, None], 0.0)
            out: Dict[str, Optional[torch.Tensor]] = {
                "features": emb,
                "cls_token": None,
                "tokens": tokens,
                "logits": self.final_layer(emb),
            }
            return out

        return self.final_layer(emb)


class _PatchFrequencyEmbedding(nn.Module):
    r"""
    Patch Frequency Embedding.

    A simple linear layer is used to learn some representation over the
    frequency domain with permutation in the frequency axis.

    Parameters
    ----------
    emb_size: int
        The size of the embedding layer
    n_freq: int
        The number of frequency points after the Fourier transform

    Returns
    -------
    out: Tensor
        (batch, time, emb_size)
    """

    def __init__(self, emb_size: int = 256, n_freq: int = 101):
        super().__init__()
        self.projection = nn.Linear(n_freq, emb_size)

    def forward(self, x):
        """
        Parameters
        ----------
        x: Tensor
            (batch, time, n_freq)

        Returns
        -------
        out: Tensor
            (batch, time, emb_size)

        """
        x = x.permute(0, 2, 1)
        x = self.projection(x)
        return x


class _ClassificationHead(nn.Sequential):
    r"""
    Classification head for the BIOT model.

    Simple linear layer with ELU activation function.

    Parameters
    ----------
    emb_size: int
        The size of the embedding layer
    n_outputs: int
        The number of classes
    activation: nn.Module, default=nn.ELU
        Activation function class to apply. Should be a PyTorch activation
        module class like ``nn.ReLU`` or ``nn.ELU``. Default is ``nn.ELU``.

    Returns
    -------
    out: Tensor
        (batch, n_outputs)
    """

    def __init__(
        self, emb_size: int, n_outputs: int, activation: type[nn.Module] = nn.ELU
    ):
        super().__init__()
        self.activation_layer = activation()
        self.classification_head = nn.Linear(emb_size, n_outputs)

    def forward(self, x):
        x = self.activation_layer(x)
        out = self.classification_head(x)
        return out


class _BIOTEncoder(nn.Module):
    r"""
    BIOT Encoder.

    The BIOT encoder is a transformer that takes the time series input data and
    return a fixed-size embedding representation of the input data.
    The architecture is based on the `LinearAttentionTransformer` and
    `PatchFrequencyEmbedding` modules.

    The input data is transformed into a spectrogram and then embedded using a
    "patch" embedding.
    The channel token is added to the patch embedding, and then
    positional encoding is applied (simple index positional).
    The resulting embeddings are concatenated
    and passed through a transformer layer. The mean across different channels
    embeddings is returned.

    Parameters
    ----------
    n_chans: int
        The number of channels
    emb_size: int
        The size of the embedding layer
    num_heads: int
        The number of attention heads
    n_layers: int
        The number of transformer layers
    n_fft: int
        The number of Fourier transform points
    hop_length: int (default 100)
        The distance between neighboring sliding window frames
    """

    def __init__(
        self,
        emb_size=256,  # The size of the embedding layer
        num_heads=8,  # The number of attention heads
        n_chans=16,  # The number of channels
        n_layers=4,  # The number of transformer layers
        n_fft=200,  # Related with the frequency resolution
        hop_length=100,
        drop_prob: float = 0.1,
        max_seq_len: int = 1024,  # The maximum sequence length
        attn_dropout=0.2,  # dropout post-attention
        attn_layer_dropout=0.2,  # dropout right after self-attention layer
    ):
        super().__init__()

        self.n_fft = int(n_fft)
        self.hop_length = hop_length

        self.patch_embedding = _PatchFrequencyEmbedding(
            emb_size=emb_size, n_freq=int(self.n_fft // 2 + 1)
        )
        self.transformer = LinearAttentionTransformer(
            dim=emb_size,
            heads=num_heads,
            depth=n_layers,
            attn_layer_dropout=attn_layer_dropout,
        )
        # persistent: released checkpoints carry the table
        self.positional_encoding = SinusoidalPositionalEncoding(
            1000, emb_size, drop_prob, persistent=True
        )

        # channel token, N_channels >= your actual channels
        self.channel_tokens = nn.Embedding(
            num_embeddings=n_chans, embedding_dim=emb_size
        )
        self.register_buffer(
            "index", torch.arange(n_chans, dtype=torch.long), persistent=False
        )

    def stft(self, sample):
        """
        Short-time Fourier transform.
        For more details, see `torch.stft`.

        The size of the Fourier transform is obtained by `n_fft`, and the distance
        between neighboring sliding window frames `hop_length` defined in
        the __init__ functions.

        Parameters
        ----------
        sample: Tensor
            channel representation with size (batch_size, n_times)
        Returns
        -------
        spectral: Tensor
            Absolute value of the Fourier transform with size
            (batch_size, n_fft // 2 + 1, n_times // hop_length + 1)
        """
        spectral = torch.stft(
            input=spectral_input(sample.squeeze(1)),
            n_fft=int(self.n_fft),
            hop_length=self.hop_length,
            center=False,
            onesided=True,
            return_complex=True,
        )
        return torch.abs(spectral).to(sample)

    def forward(
        self,
        x,
        n_channel_offset: int = 0,
        perturb: bool = False,
        ch_mask: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass of the BIOT encoder.

        For each channel, the input is transformed into a spectrogram
        and then embedded using a patch embedding. The channel token
        is added to the patch embedding, and then positional encoding
        is applied. The resulting embeddings are concatenated and
        passed through a transformer layer, whose tokens are returned.

        For each channel in channels, the channels are transformed into a
        spectrogram with STFT; The spectrogram representation is permuted
        and passed through a linear layer to learn some representation over
        the frequency domain.

        For each embedding in the sequence, the channel token is added to
        the patch embedding, and then positional encoding is applied.

        The resulting embeddings are concatenated and passed through a
        transformer layer.

        Parameters
        ----------
        x: Tensor
            (batch_size, n_channels, n_times)
        n_channel_offset: int (default 0)
            The offset term to be added to the channel tokens
        perturb: bool (default False)
            Randomly select a number of time steps and reduce the
            channel embedding to those time steps.
        ch_mask: Tensor, optional
            (batch_size, n_channels) boolean mask of real channels, already
            checked.

        Returns
        -------
        tokens: Tensor
            (batch_size, n_channels * n_patches, emb_size), channel-major
            (with ``perturb``, channels keep different numbers of patches).
        token_mask: Tensor or None
            (batch_size, n_channels * n_patches) mask of the tokens of real
            channels; None without ``ch_mask``.
        """
        batch_size, n_chans, n_times = x.shape
        if ch_mask is not None:
            # Padding may hold NaN, which the STFT would spread.
            x = x.masked_fill(~ch_mask[:, :, None], 0.0)
        # One spectrogram for all channels, channel-major so that each
        # channel's (batch, freq, ts) block is contiguous
        spec = self.stft(x.transpose(0, 1).reshape(n_chans * batch_size, 1, n_times))
        spec = spec.unflatten(0, [n_chans, batch_size])
        # One lookup for the tokens of all channels, not one call per channel:
        # (n_chans, emb_size)
        channel_tokens = self.channel_tokens(
            self.index[n_channel_offset : n_channel_offset + n_chans]
        )
        emb_seq = []
        token_masks = []
        for i in range(n_chans):
            # Getting the spectrogram
            channel_spec_emb = spec[i]
            # Linear layer to learn some representation over the frequency domain
            # with permutation
            channel_spec_emb = self.patch_embedding(channel_spec_emb)
            batch_size, ts, _ = channel_spec_emb.shape
            # (batch_size, ts, emb)
            # The token of channel i + n_channel_offset, repeated over the
            # batch and the time steps.
            channel_token_emb = (
                channel_tokens[i].unsqueeze(0).unsqueeze(0).repeat(batch_size, ts, 1)
            )
            # (batch_size, ts, emb)
            # The positional embedding is explaining with more
            # detail in the _PositionalEncoding class.
            channel_emb = self.positional_encoding(channel_spec_emb + channel_token_emb)
            # In case of perturb, the time steps are randomly selected
            # and the channel embedding is reduced to a random number
            # of time steps.
            if perturb:
                ts = channel_emb.shape[1]
                ts_new = int(torch.randint(low=ts // 2, high=ts, size=(1,)).item())
                selected_ts = torch.randperm(ts)[:ts_new]
                channel_emb = channel_emb[:, selected_ts]
            emb_seq.append(channel_emb)
            if ch_mask is not None:
                token_masks.append(ch_mask[:, i, None].expand(-1, channel_emb.shape[1]))

        # Concat and transformer
        # (batch_size, 16 * ts, emb)
        emb = torch.cat(emb_seq, dim=1)
        token_mask: Optional[torch.Tensor] = None
        if ch_mask is not None:
            token_mask = torch.cat(token_masks, dim=1)
        return self.transformer(emb, token_mask), token_mask
