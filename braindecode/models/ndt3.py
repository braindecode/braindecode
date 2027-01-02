# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#          Joel Ye (original Neural Data Transformer 3)
#
# License: MIT
# Adapted from https://github.com/joel99/ndt3 at 877f9f5 (MIT).
# Copyright (c) 2024 Joel Ye
"""Neural Data Transformer 3 (NDT3), an autoregressive model of spikes and behavior."""

from __future__ import annotations

import math
from typing import Dict, Optional, Union

import torch
import torch.nn.functional as F
from pydantic import PositiveFloat, PositiveInt
from torch import nn

from braindecode._validation import Probability, check_divisible
from braindecode.functional import (
    apply_rotary,
    check_ch_mask,
    rotary_angles,
    rotary_frequencies,
)
from braindecode.models.base import EEGModuleMixin


class NDT3(EEGModuleMixin, nn.Module, license="mit"):
    r"""Neural Data Transformer 3 from Ye et al. (2025) [ye2025]_.

    :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model`

    :Application: Motor decoding (spikes)
    :Modality: iEEG
    :Task: Prediction, Embedding
    :Sampling rate: 50 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``NDT3(n_chans=96, n_outputs=2, n_times=50, sfreq=50)``

    .. figure:: ../_static/model/ndt3_arch.png
       :align: center
       :alt: NDT3 architecture
       :width: 100%

       NDT3 data and autoregressive design: (A-B) 2000 hours of monkey and
       human motor-cortex spiking activity paired with kinematic, EMG and force
       covariates; (C) 20 ms binned spike patches and behavior dimensions are
       tokenized alongside BCI phase and reward tokens; (D) a flat causal
       Transformer predicts each next neural or behavior token across
       timesteps. Reproduced from Fig. 2 of [ye2025]_ (NeurIPS 2025).

    .. versionadded:: 2.2

    NDT3 is a causal transformer that reads the spike counts and the behavior of
    a recording as one sequence of tokens and predicts each token from the ones
    before it. It is pretrained on up to 2000 hours of motor cortex recordings of
    monkeys and humans, then tuned to decode the behavior of new sessions. The
    implementation follows the authors' code (github.com/joel99/ndt3, MIT).

    .. rubric:: Architecture Overview

    .. code-block:: text

        spike counts (batch, n_chans, n_times), one sample per 20 ms bin
          -> patches of patch_size units per bin     (batch, n_times, n_space, patch_size)
          -> count embeddings, concatenated          (batch, n_times, n_space, embed_dim)
        behavior (batch, n_outputs, n_times), zero tokens where it is not given
          -> one token per dimension and bin         (batch, n_times, n_outputs, embed_dim)
        sequence, bin by bin: spike patches, then behavior dimensions
          -> shifted by one: a position reads the token before the one it predicts
          -> + space embedding of the predicted token
          -> n_layers causal transformer layers, rotary embedding of the bin
        behavior positions -> linear readout         (batch, n_outputs, n_times)
        spike positions    -> linear count logits    (batch, n_times, n_space, patch_size, max_count + 1)

    with ``n_space = ceil(n_chans / patch_size)``.

    .. rubric:: Macro Components

    ``NDT3.count_embedding``
        **Operations.** A learned ``embed_dim / patch_size``-vector per spike
        count, concatenated over the units of a patch.
        **Role.** Turns a patch of counts into one token.
    ``NDT3.layers``
        **Operations.** Pre-norm layers: attention with layer-normalized queries
        and keys, then a SwiGLU feed-forward. The block norms have no weights.
        **Role.** Predicts each token from the earlier ones.
    ``NDT3.final_layer``
        **Operations.** A linear map with one row per output, which reads that
        output's own behavior position. The reference shares a single row between
        the outputs: repeat it to load the reference's weights.
        **Role.** Decodes the behavior.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** rotary position embedding of the bin index, shared by the
      tokens of a bin; causal attention, so an output bin never sees later bins.
    - **Spatial:** learned embeddings of the spike patches and of the behavior
      dimensions. Units are patched in their input order: the order must stay the
      same within a session.
    - **Spectral:** none.

    .. rubric:: Additional Mechanisms

    - Input requirements: integer spike counts in 20 ms bins (values are rounded).
      Recordings may have different numbers of units: pad them and pass
      ``ch_mask``.
    - Decoding gives no behavior to the model. Tuning minimizes the sum of the
      mean squared error of the behavior and of the cross-entropy of the counts,
      both from one pass with ``return_counts=True``; the reference's count target
      is a Poisson distribution around the observed count.
    - ``behavior`` and ``behavior_mask`` give part of the true behavior as input,
      as the paper describes for pretraining. The authors' released models never
      read any: their ``behavior_embedding`` is still a random draw.
    - The last layer returns the output of its feed-forward block, without the
      residual sum or a final norm, as the reference.
    - The phase and return tokens of pretraining, which the reference drops when
      it tunes and decodes, are not implemented. Their places in the space
      embedding are kept.

    Parameters
    ----------
    patch_size : int
        Units per token (``neurons_per_token``).
    embed_dim : int
        Token width (``hidden_size``), a multiple of ``patch_size`` and of
        ``2 * n_heads``. 1024 for the 45M model, 2048 for the 350M model and 512
        for the models trained from scratch.
    n_layers : int
        Transformer layers: 6, or 12 for the 350M model.
    n_heads : int
        Attention heads: 8, or 16 for the 350M model.
    mlp_ratio : float
        Feed-forward width over ``embed_dim`` (``feedforward_factor``).
    max_count : int
        Largest predicted spike count (``max_neuron_count``). Inputs are embedded
        as at most ``max_count - 1``.
    max_n_space : int
        Number of spike patch embeddings (``max_channels / neurons_per_token``).
    max_n_outputs : int
        Number of behavior dimension embeddings (``behavior_dim``). It sets where
        the patch and behavior embeddings start in the table: 17 in pretraining,
        and the reference tunes each dataset with its own value.
    n_space_embeddings : int
        Size of the space embedding table (``max_spatial_position``), at least
        ``max_n_space + 2 * max_n_outputs + 2``.
    rotary_base : float
        Base period of the rotary embedding.
    activation : type[nn.Module]
        Activation of the feed-forward gate.
    drop_prob : float
        Dropout of the tokens, the attention weights and the layers' outputs.

    References
    ----------
    .. [ye2025] Ye, J., Rizzoglio, F., Smoulder, A., Mao, H., Ma, X., Marino, P.,
       Chowdhury, R., Moore, D., Blumenthal, G., Hockeimer, W., Kunigk, N. G.,
       Mayo, J. P., Batista, A., Chase, S., Rouse, A., Boninger, M. L., Greenspon,
       C., Schwartz, A. B., Hatsopoulos, N. G., Miller, L. E., Bouchard, K. E.,
       Collinger, J. L., Wehbe, L., & Gaunt, R. (2025). A Generalist Intracortical
       Motor Decoder. Advances in Neural Information Processing Systems, 38.
    """

    _time_axis = "free"
    _channel_axis = "free"

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        patch_size: PositiveInt = 32,
        embed_dim: PositiveInt = 1024,
        n_layers: PositiveInt = 6,
        n_heads: PositiveInt = 8,
        mlp_ratio: PositiveFloat = 1.0,
        max_count: PositiveInt = 21,
        max_n_space: PositiveInt = 10,
        max_n_outputs: PositiveInt = 17,
        n_space_embeddings: PositiveInt = 48,
        rotary_base: PositiveFloat = 10000.0,
        activation: type[nn.Module] = nn.SiLU,
        drop_prob: Probability = 0.1,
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

        check_divisible(embed_dim=embed_dim, patch_size=patch_size)
        check_divisible(embed_dim=embed_dim, n_heads=n_heads, factor=2)
        if int(embed_dim * mlp_ratio) < 1:
            raise ValueError(f"mlp_ratio must give a width >= 1, got {mlp_ratio}.")
        if self.n_chans > patch_size * max_n_space:
            raise ValueError(
                f"n_chans must be <= patch_size * max_n_space "
                f"({patch_size * max_n_space}), got {self.n_chans}."
            )
        # the table: one null place, max_n_outputs phase places, the patches, one
        # return place, the behavior dimensions
        self.first_patch = 1 + max_n_outputs
        self.first_output = self.first_patch + max_n_space + 1
        if n_space_embeddings < self.first_output + max_n_outputs:
            raise ValueError(
                f"n_space_embeddings must be >= max_n_space + 2 * max_n_outputs + 2 "
                f"({self.first_output + max_n_outputs}), got {n_space_embeddings}."
            )

        self.patch_size, self.embed_dim = patch_size, embed_dim
        self.max_count, self.max_n_space = max_count, max_n_space
        self.max_n_outputs = max_n_outputs
        self.head_dim, self.rotary_base = embed_dim // n_heads, rotary_base
        # behavior tokens per bin; one in a model built without outputs
        self.n_behavior = self.n_outputs
        self._check_n_outputs(self.n_behavior)
        self._min_n_times = 1

        self.count_embedding = nn.Embedding(max_count, embed_dim // patch_size)
        self.behavior_embedding = nn.Linear(1, embed_dim)
        self.start_token = nn.Parameter(torch.empty(embed_dim))
        self.space_embedding = nn.Embedding(n_space_embeddings, embed_dim)
        self.dropout = nn.Dropout(drop_prob)
        self.layers = nn.ModuleList(
            _NDT3Layer(
                embed_dim=embed_dim,
                n_heads=n_heads,
                ffn_dim=int(embed_dim * mlp_ratio),
                activation=activation,
                drop_prob=drop_prob,
                last=i == n_layers - 1,
            )
            for i in range(n_layers)
        )
        self.count_layer = nn.Linear(embed_dim, patch_size * (max_count + 1))
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Draw the start token from ``N(0, 1 / embed_dim)``, as the reference."""
        nn.init.normal_(self.start_token, std=1 / math.sqrt(self.embed_dim))

    def _check_n_outputs(self, n_outputs: int) -> None:
        if n_outputs > self.max_n_outputs:
            raise ValueError(
                f"n_outputs must be <= max_n_outputs ({self.max_n_outputs}), "
                f"got {n_outputs}."
            )

    def reset_head(self, n_outputs: int) -> None:
        """Decode ``n_outputs`` behavior dimensions with a new readout.

        The number of outputs also sets the number of behavior tokens per bin.

        Parameters
        ----------
        n_outputs : int
            New number of behavior dimensions, at most ``max_n_outputs``.
        """
        self._check_n_outputs(n_outputs)
        super().reset_head(n_outputs)
        self.n_behavior = self.n_outputs

    def forward(
        self,
        x: torch.Tensor,
        behavior: Optional[torch.Tensor] = None,
        behavior_mask: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
        return_counts: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Decode the binned spike counts ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.
        behavior : torch.Tensor, optional
            True behavior given as input, shape ``(batch, n_outputs, n_times)``.
            Each value is read by the later positions only. ``None``, the case of
            decoding, gives none.
        behavior_mask : torch.Tensor, optional
            ``True`` where ``behavior`` is given, same shape; ``None`` gives it
            everywhere.
        ch_mask : torch.Tensor, optional
            ``True`` for real channels, shape ``(batch, n_chans)``.
        return_features : bool
            Return the transformer's output instead of the decoded behavior.
        return_counts : bool
            Also return the predicted spike counts.

        Returns
        -------
        torch.Tensor or dict
            Decoded behavior, shape ``(batch, n_outputs, n_times)``. With
            ``return_counts``, a dict of ``"behavior"`` and ``"count_logits"``,
            the logits of the counts 0 to ``max_count`` of every unit, padded to
            full patches, ``(batch, n_times, n_space, patch_size, max_count + 1)``.
            With ``return_features``, a dict of ``"features"``, the behavior
            positions ``(batch, n_times, n_outputs, embed_dim)``, and
            ``"cls_token"`` (None).
        """
        batch_size, n_times = x.shape[0], x.shape[-1]
        # counts: (batch, n_times, n_space, patch_size); missing: (batch, n_space)
        counts, missing = self.patchify(x, ch_mask)
        n_space, n_outputs = counts.shape[2], self.n_behavior
        # spikes: (batch, n_times, n_space, embed_dim)
        spikes = self.count_embedding(counts.clamp(0, self.max_count - 1)).flatten(-2)
        # given: (batch, n_times, n_outputs, embed_dim), zeros without behavior
        given = self._embed_behavior(behavior, behavior_mask, spikes, n_outputs)
        # tokens: (batch, n_tokens, embed_dim), n_tokens = n_times * (n_space + n_outputs)
        tokens = torch.cat([spikes, given], dim=2).flatten(1, 2)
        # times, spaces: (n_tokens,), the bin and the table row of each token
        times = torch.arange(n_times, device=x.device)
        times = times.unsqueeze(1).expand(-1, n_space + n_outputs).flatten()
        spaces = torch.cat(
            [
                torch.arange(n_space, device=x.device) + self.first_patch,
                torch.arange(n_outputs, device=x.device) + self.first_output,
            ]
        ).repeat(n_times)
        # order: (batch, n_tokens), the tokens of missing patches moved to the end,
        # where the causal attention of the others never reads them
        order: Optional[torch.Tensor] = None
        if missing is not None:
            absent = F.pad(missing.long(), (0, n_outputs)).repeat(1, n_times)
            order = torch.sort(absent, dim=1, stable=True)[1]
            tokens = tokens.gather(1, order.unsqueeze(-1).expand_as(tokens))
            times, spaces = times[order], spaces[order]
        # y: (batch, n_tokens, embed_dim), each position reads the token before it
        start = self.start_token.expand(batch_size, 1, -1)
        y = torch.cat([start, tokens[:, :-1]], dim=1) + self.space_embedding(spaces)
        # cos, sin: (1 or batch, 1, n_tokens, head_dim)
        # computed in float32 at least, as the reference: the bin index loses its last
        # digits in half precision
        dtype = torch.promote_types(tokens.dtype, torch.float32)
        inv_freq = rotary_frequencies(self.head_dim, self.rotary_base, x.device, dtype)
        angles = rotary_angles(times.to(dtype), inv_freq, interleaved=False)
        angles = angles.view(-1, 1, tokens.shape[1], self.head_dim)
        cos, sin = angles.cos(), angles.sin()
        y = self.dropout(y)
        for layer in self.layers:
            y = layer(y, cos, sin)
        if order is not None:
            # back to the order of the tokens
            place = torch.sort(order, dim=1)[1]
            y = y.gather(1, place.unsqueeze(-1).expand_as(y))
        # y: (batch, n_times, n_space + n_outputs, embed_dim)
        y = y.unflatten(1, (n_times, n_space + n_outputs))
        features = y[:, :, n_space:]
        if return_features:
            out: Dict[str, Optional[torch.Tensor]] = {
                "features": features,
                "cls_token": None,
            }
            return out
        # decoded: (batch, n_times, n_outputs, n_outputs), every output at every position
        decoded = self.final_layer(features)
        # decoded: (batch, n_outputs, n_times), each output at its own position
        decoded = decoded.diagonal(dim1=2, dim2=3).transpose(1, 2)
        if return_counts:
            # logits: (batch, n_times, n_space, patch_size, max_count + 1)
            logits = self.count_layer(y[:, :, :n_space])
            logits = logits.unflatten(-1, (self.patch_size, self.max_count + 1))
            both: Dict[str, Optional[torch.Tensor]] = {
                "behavior": decoded,
                "count_logits": logits,
            }
            return both
        return decoded

    def patchify(
        self, x: torch.Tensor, ch_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Cut ``x`` into patches of ``patch_size`` units per bin.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.
        ch_mask : torch.Tensor, optional
            ``True`` for real channels, shape ``(batch, n_chans)``.

        Returns
        -------
        tuple
            Integer counts ``(batch, n_times, n_space, patch_size)``, zeros at the
            missing units; and the patches without a real unit, ``(batch,
            n_space)``, or ``None`` without ``ch_mask``.
        """
        n_chans = x.shape[1]
        n_space = -(-n_chans // self.patch_size)
        if n_space > self.max_n_space:
            raise ValueError(
                f"NDT3 reads at most {self.patch_size * self.max_n_space} channels, "
                f"got {n_chans}."
            )
        n_pad = n_space * self.patch_size - n_chans
        ch_mask = check_ch_mask(ch_mask, x)
        missing: Optional[torch.Tensor] = None
        if ch_mask is not None:
            x = x.masked_fill(~ch_mask.unsqueeze(-1), 0.0)
            real = F.pad(ch_mask, (0, n_pad)).unflatten(1, (n_space, self.patch_size))
            missing = ~real.any(dim=2)
        # counts: (batch, n_times, n_space, patch_size)
        counts = F.pad(x.transpose(1, 2), (0, n_pad)).round().long()
        return counts.unflatten(-1, (n_space, self.patch_size)), missing

    def _embed_behavior(
        self,
        behavior: Optional[torch.Tensor],
        behavior_mask: Optional[torch.Tensor],
        spikes: torch.Tensor,
        n_outputs: int,
    ) -> torch.Tensor:
        """Behavior ``(batch, n_outputs, n_times)`` to tokens ``(batch, n_times,
        n_outputs, embed_dim)``; a value that is not given is a zero token."""
        if behavior is None:
            if behavior_mask is not None:
                raise ValueError("behavior_mask needs behavior.")
            return spikes.new_zeros(
                spikes.shape[0], spikes.shape[1], n_outputs, self.embed_dim
            )
        shape = [spikes.shape[0], n_outputs, spikes.shape[1]]
        if list(behavior.shape) != shape:
            raise ValueError(
                f"behavior must have shape {shape}, got {list(behavior.shape)}."
            )
        tokens = self.behavior_embedding(behavior.transpose(1, 2).unsqueeze(-1))
        if behavior_mask is not None:
            hidden = ~behavior_mask.transpose(1, 2).unsqueeze(-1)
            tokens = tokens.masked_fill(hidden, 0.0)
        return tokens.to(spikes.dtype)


class _NDT3Layer(nn.Module):
    """Pre-norm causal attention and SwiGLU feed-forward.

    Steps: weightless norm, attention, dropout and residual sum; weightless norm,
    feed-forward, then dropout and residual sum, which the last layer leaves out.
    ``(batch, n_tokens, embed_dim)`` in and out.

    Parameters
    ----------
    embed_dim, n_heads, ffn_dim : int
        Token width, attention heads and feed-forward width.
    activation : type[nn.Module]
        Activation of the feed-forward gate.
    drop_prob : float
        Dropout of the attention weights and of both outputs.
    last : bool
        Return the feed-forward output alone.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        ffn_dim: int,
        activation: type[nn.Module],
        drop_prob: float,
        last: bool,
    ):
        super().__init__()
        self.n_heads, self.last, self.drop_prob = n_heads, last, drop_prob
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.q_norm = nn.LayerNorm(embed_dim // n_heads, bias=False)
        self.k_norm = nn.LayerNorm(embed_dim // n_heads, bias=False)
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.fc1 = nn.Linear(embed_dim, 2 * ffn_dim)
        self.activation = activation()
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.dropout = nn.Dropout(drop_prob)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # q, k, v: (batch, n_heads, n_tokens, head_dim)
        qkv = self.qkv(self.norm(x)).unflatten(-1, (3, self.n_heads, -1))
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = cos.to(v.dtype), sin.to(v.dtype)
        q = apply_rotary(self.q_norm(q).to(v.dtype), cos, sin, interleaved=False)
        k = apply_rotary(self.k_norm(k).to(v.dtype), cos, sin, interleaved=False)
        # y: (batch, n_tokens, embed_dim)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop_prob if self.training else 0.0, is_causal=True
        )
        x = x + self.dropout(self.projection(y.transpose(1, 2).flatten(-2)))
        # value, gate: (batch, n_tokens, ffn_dim)
        value, gate = self.fc1(self.norm(x)).chunk(2, dim=-1)
        y = self.fc2(value * self.activation(gate))
        return y if self.last else x + self.dropout(y)
