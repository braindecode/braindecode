# Authors: Braindecode contributors
# Adapted from https://github.com/ttlabtuat/SingLEM (6db5b5af).
# Copyright (c) 2025 TTLAB at TUAT
# License: MIT (see NOTICE.txt)

from __future__ import annotations

from functools import partial
from typing import Annotated

import torch
from einops.layers.torch import Rearrange
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn
from torch.nn import functional as F

from braindecode._validation import Fraction, OddInt, check_bounds, check_divisible
from braindecode.functional import init_weights_
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import warn_if_sfreq_differs
from braindecode.modules import PreNormTransformerBlock, TimmAttention


class SingLEM(EEGModuleMixin, nn.Module, license="mit"):
    r"""SingLEM, a single-channel EEG model from Sukhbaatar et al. (2026) [singlem]_.

    :bdg-danger:`Foundation Model` :bdg-info:`Attention/Transformer` :bdg-success:`Convolution`

    .. versionadded:: 2.2

    This implementation follows the authors' downstream EEGEncoder with
    masking disabled. The pretraining decoder is omitted.

    .. figure:: ../_static/model/singlem_arch.png
        :align: center
        :alt: SingLEM Architecture
        :width: 100%

    .. rubric:: Architecture Overview

    SingLEM encodes each lead independently. Feed EEG in microvolts, sampled
    at 128 Hz by default. A four-second window gives five overlapping tokens
    per channel. The classifier uses all channels in the supplied order.

    For batch size B, channel count C, sample count T and token count
    N = 1 + floor((T - token_size) / stride), the default steps are::

        EEG                    (B, C, T)
        Overlapping tokens     (B, C, N, 128)
        Local neighborhoods    (B*C*N, 5, 128)
        Local summaries        (B*C*N, 128)
        Contextual sequence    (B*C, N, 128)
        Token features         (B, C, N, 16)
        Logits                 (B, n_outputs)

    .. rubric:: Macro Components

    - ``SingLEM.cnn`` applies temporal convolutions and channel-wise layer
      normalization to filter each token.
    - ``SingLEM.local_encoder`` attends to neighboring tokens to produce
      one local summary. ``SingLEM.project`` passes it through a bottleneck.
    - ``SingLEM.encoder`` relates these summaries across the whole sequence.
      ``SingLEM.readout`` reduces each token to its final representation.
    - ``SingLEM.final_layer`` is the linear classifier added by Braindecode.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    Learned positions encode time within each neighborhood and across tokens.
    The convolutions learn frequency-selective filters in the time domain.
    Only the classifier mixes information across channels.

    .. rubric:: Additional Mechanisms

    Both edges repeat the nearest token to complete local neighborhoods.
    Incomplete trailing tokens are dropped. With ``return_features=True``,
    ``features`` has shape ``(batch, channels, tokens, rep_dim)`` and
    ``embedding`` averages channels and tokens. This path accepts different
    channel counts and window lengths within the position table.

    .. rubric:: Pretrained Weights

    The model starts with random weights. The authors release the encoder
    separately in their `SingLEM repository <https://github.com/ttlabtuat/SingLEM>`_.

    Parameters
    ----------
    token_size : int, default=128
        Samples per token.
    stride : int, default=96
        Distance in samples between successive token starts.
    max_tokens : int, default=16
        Number of learned sequence positions.
    input_scale : float, default=0.01
        Scale applied to microvolts before tokenization.
    n_filters : int, default=32
        Number of hidden temporal filters, at least 2.
    kernel_sizes : tuple of int, default=(3, 61)
        Two odd kernel lengths in samples.
    activation : type of nn.Module, default=nn.ELU
        Activation class for the temporal convolutions.
    drop_prob : float, default=0.3
        Dropout probability in the CNN.
    context_size : int, default=5
        Odd number of tokens in a centered neighborhood.
    d_model : int, default=128
        Shared transformer width, at least 2.
    local_depth : int, default=4
        Number of local attention blocks.
    local_heads : int, default=4
        Attention heads per local block.
    projection_dims : tuple of int, default=(64, 32)
        Two hidden widths of the projection between transformers.
    depth : int, default=12
        Number of sequence attention blocks.
    num_heads : int, default=8
        Attention heads per sequence block.
    expansion : int, default=4
        Multiplier for transformer feedforward widths.
    rep_dim : int, default=16
        Output features per token.
    norm_eps : float, default=1e-5
        Layer normalization epsilon.

    References
    ----------
    .. [singlem] Sukhbaatar et al. (2026). SingLEM.
       IEEE Journal of Biomedical and Health Informatics.
       https://doi.org/10.1109/JBHI.2026.3732223
    """

    _time_axis = "fixed"
    _channel_axis = "fixed"

    def __init__(
        self,
        n_outputs: PositiveInt | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        token_size: PositiveInt = 128,
        stride: PositiveInt = 96,
        max_tokens: PositiveInt = 16,
        input_scale: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 0.01,
        n_filters: Annotated[int, Field(ge=2)] = 32,
        kernel_sizes: tuple[OddInt, OddInt] = (3, 61),
        activation: type[nn.Module] = nn.ELU,
        drop_prob: Fraction = 0.3,
        context_size: OddInt = 5,
        d_model: Annotated[int, Field(ge=2)] = 128,
        local_depth: PositiveInt = 4,
        local_heads: PositiveInt = 4,
        projection_dims: tuple[PositiveInt, PositiveInt] = (64, 32),
        depth: PositiveInt = 12,
        num_heads: PositiveInt = 8,
        expansion: PositiveInt = 4,
        rep_dim: PositiveInt = 16,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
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
        check_divisible(d_model=d_model, local_heads=local_heads)
        check_divisible(d_model=d_model, num_heads=num_heads)
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(f"{activation=} must be an nn.Module class")
        check_bounds(stride=stride, token_size=token_size)
        n_tokens = 1 + (self.n_times - token_size) // stride
        if not 1 <= n_tokens <= max_tokens:
            raise ValueError(
                f"n_times={self.n_times} gives {n_tokens} tokens, expected 1 to {max_tokens=}"
            )
        warn_if_sfreq_differs(type(self).__name__, self._signal_param("sfreq"), 128)
        self._min_n_times = self.token_size = token_size
        self.stride = stride
        self.input_scale = input_scale
        self.context_size = context_size
        self.max_tokens = max_tokens

        layers = []
        for i, k in enumerate(kernel_sizes):
            layers.extend(
                [
                    nn.Conv1d(1 if i == 0 else n_filters, n_filters, k, padding=k // 2),
                    Rearrange("b c t -> b t c"),
                    nn.LayerNorm(n_filters, eps=norm_eps),
                    Rearrange("b t c -> b c t"),
                    nn.Dropout(drop_prob),
                    activation(),
                ]
            )
        self.cnn = nn.Sequential(*layers, nn.Conv1d(n_filters, 1, 1), activation())
        self.local_input = nn.Linear(token_size, d_model)
        self.summary_token = nn.Parameter(torch.empty(1, 1, d_model))
        self.local_pos = nn.Embedding(context_size + 1, d_model)
        self.local_encoder = _stack(
            local_depth, d_model, local_heads, expansion, norm_eps
        )
        a, b = projection_dims
        self.project = nn.Sequential(
            nn.LayerNorm(d_model, eps=norm_eps),
            nn.Linear(d_model, a),
            nn.GELU(),
            nn.Linear(a, b),
            nn.GELU(),
            nn.Linear(b, d_model),
        )
        self.position = nn.Embedding(max_tokens, d_model)
        self.encoder = _stack(depth, d_model, num_heads, expansion, norm_eps)
        self.norm = nn.LayerNorm(d_model, eps=norm_eps)
        self.readout = nn.Linear(d_model, rep_dim)
        self.final_layer = nn.Linear(self.n_chans * n_tokens * rep_dim, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.summary_token)
        self.apply(
            partial(
                init_weights_, weights={(nn.Linear, nn.Conv1d): nn.init.xavier_uniform_}
            )
        )

    def _accepts_any_n_chans(self, args: tuple, kwargs: dict) -> bool:
        return super()._accepts_any_n_chans(args, kwargs) or self._accepts_any_n_times(
            args, kwargs
        )

    def _accepts_any_n_times(self, args: tuple, kwargs: dict) -> bool:
        return bool(self._call_arg(args, kwargs, "return_features", False))

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode independent EEG channels or return classification logits."""
        # Scale and segment into (batch, channels, tokens, samples).
        windows = (x * self.input_scale).unfold(-1, self.token_size, self.stride)
        batch, channels, count, width = windows.shape
        if count > self.max_tokens:
            raise ValueError("Signal exceeds max_tokens")
        # Filter each token separately (batch * channels * tokens, 1, samples).
        encoded = self.cnn(windows.reshape(-1, 1, width))
        # Restore each lead’s sequence (batch * channels, tokens, samples).
        sequence = encoded.reshape(batch * channels, count, width)
        pad = self.context_size // 2
        # Repeat edges (batch * channels, tokens + 2 * pad, samples).
        padded = F.pad(sequence, (0, 0, pad, pad), mode="replicate")
        # Gather neighborhoods (batch * channels * tokens, context, samples).
        context = (
            padded.unfold(1, self.context_size, 1)
            .transpose(-2, -1)
            .reshape(-1, self.context_size, width)
        )
        # Prepend one summary vector (batch * channels * tokens, context + 1, d_model).
        local = torch.cat(
            (
                self.summary_token.expand(context.size(0), -1, -1),
                self.local_input(context),
            ),
            dim=1,
        )
        # Keep the first output (batch * channels * tokens, d_model).
        summary = self.local_encoder(local + self.local_pos.weight)[:, 0]
        # Project back to sequences (batch * channels, tokens, d_model).
        tokens = self.project(summary).reshape(batch * channels, count, -1)
        # Attend across time (batch * channels, tokens, d_model).
        hidden = self.encoder(tokens + self.position.weight[:count])
        # Read out each lead (batch, channels, tokens, rep_dim).
        features = self.readout(self.norm(hidden)).reshape(batch, channels, count, -1)
        if not torch.jit.is_scripting() and return_features:
            return {
                "features": features,
                "embedding": features.mean((1, 2)),
                "cls_token": None,
            }
        # Classify all token vectors jointly (batch, n_outputs).
        return self.final_layer(features.flatten(1))


def _stack(depth, width, heads, expansion, eps):
    """Build pre-norm attention and MLP blocks preserving (batch, tokens, width)."""
    return nn.Sequential(
        *(
            PreNormTransformerBlock(
                width,
                TimmAttention(width, heads, qkv_bias=True),
                nn.Sequential(
                    nn.Linear(width, expansion * width),
                    nn.GELU(approximate="tanh"),
                    nn.Linear(expansion * width, width),
                ),
                drop_prob=0.0,
                eps=eps,
            )
            for _ in range(depth)
        )
    )
