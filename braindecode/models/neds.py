# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#          Yizi Zhang, Yanchen Wang (original NEDS)
#
# License: MIT
# Adapted from https://github.com/yzhang511/NEDS at 61d2ef6 (MIT).
# Copyright (c) 2024 Yizi Zhang
"""Neural Encoding and Decoding at Scale (NEDS), a transformer over spikes and behavior."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from pydantic import PositiveFloat, PositiveInt
from torch import nn

from braindecode._validation import Probability, check_divisible
from braindecode.functional import check_ch_mask
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import (
    FeedForwardBlock,
    PreNormBlock,
    SessionLayers,
    TimmAttention,
)


class NEDS(EEGModuleMixin, nn.Module, license="mit"):
    r"""Neural Encoding and Decoding at Scale from Zhang et al. (2025) [zhang2025]_.

    :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model`

    .. figure:: ../_static/model/neds_arch.png
       :align: center
       :alt: NEDS architecture and masking schemes
       :width: 100%

       NEDS: (A) the masking schemes of pretraining, from encoding (neural masking)
       to decoding (behavior masking); (B) the tokenizers of the spikes, of the
       continuous behaviors and of the labels, and the shared transformer.
       Reproduced from Fig. 1 of [zhang2025]_ (CC BY 4.0).

    .. versionadded:: 2.2

    NEDS reads the spike counts of a trial and the behavior of the animal as two
    kinds of tokens and predicts the hidden ones from the others: behavior from
    spikes (decoding), spikes from behavior (encoding), or random bins of both.
    One model, pretrained on many sessions with all of these masks, then does
    both. The implementation follows the authors' code
    (github.com/yzhang511/NEDS, MIT).

    .. rubric:: Architecture Overview

    .. code-block:: text

        spike counts                                 (batch, n_chans, n_times)
        labels of the trial, such as the choice      (batch, n_labels)
        continuous behavior, such as wheel speed     (batch, n_outputs, n_times)
          -> per modality, the session's linear, softsign, linear:
             one token per modality and bin          (batch, n_modalities, n_times, embed_dim)
          -> mask_token at the hidden tokens
          -> + modality, time and session embeddings
          -> n_layers pre-norm transformer layers with rotary time, LayerNorm
          -> per modality, the session's linear readout:
             log firing rates                        (batch, n_chans, n_times)
             one set of logits per label             (batch, n_classes[i])
             continuous behavior                     (batch, n_outputs, n_times)

    with ``n_modalities = 1 + n_labels + n_outputs``, in this order. ``forward``
    hides all of the behavior and returns the continuous one; :meth:`reconstruct`
    takes any mask and returns everything.

    .. rubric:: Macro Components

    ``NEDS.embedders``
        **Operations.** For each modality and session, a linear map to
        ``embed_multiplier`` times the input width, softsign and a linear map to
        ``embed_dim``. A label is one number, which the first map spreads over the
        bins.
        **Role.** Brings sessions with different neurons to one space.

    ``NEDS.modality_embedding``, ``NEDS.time_embedding``, ``NEDS.session_embedding``
        **Operations.** Learned vectors added to the tokens, hidden ones too. The
        time and session tables are separate for each modality.
        **Role.** Tell the transformer what a token is.

    ``NEDS.layers``
        **Operations.** Self-attention over the tokens of all modalities, with
        queries and keys rotated by the bin of their token, and a two-layer
        feed-forward block.
        **Role.** Joint model of activity and behavior; pretrained.

    ``NEDS.rate_layer``, ``NEDS.label_layers``
        **Operations.** Linear readouts of each session: of the spike tokens, and
        of a learned weighted sum over the bins of a label's tokens.
        **Role.** Predict spike counts and labels.

    ``NEDS.final_layer``
        **Operations.** One linear map per session from a token to the ``n_outputs``
        continuous behaviors. Behavior ``i`` is output ``i`` at its own tokens.
        **Role.** Decodes the continuous behavior.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** a learned embedding of each bin and rotary attention.
    - **Spatial:** the linear maps of the session. Keep the order of its units
      fixed.
    - **Spectral:** none.

    .. rubric:: Additional Mechanisms

    - Input requirements: raw spike counts in 20 ms bins, 100 bins from 0.5 s
      before to 1.5 s after the stimulus in the paper; continuous behavior scaled
      to [0, 1] over the session; labels as class indices. Sessions may have
      different numbers of units: pass ``ch_mask``, or give fewer channels.
    - Missing units enter the session's map as -1, the padding of the reference,
      which adds to its bias.
    - Pretraining draws a mask with :meth:`mask` and adds the losses of the
      modalities: the mean Poisson negative log-likelihood of the hidden counts, the
      mean squared error of the hidden bins of each continuous behavior, and the
      cross-entropy of each label, which the reference sums over all trials and
      divides by the number of its hidden tokens.
    - ``task="decoding"`` is the unimodal decoder that the paper compares with. It
      has the tokens of the spikes only, hides nothing, and reads all of the
      behavior from them. The reference leaves its readouts at their random initial
      values. The paper's unimodal encoder is not part of this class.

    Parameters
    ----------
    n_classes : sequence of int, default=(2, 3)
        Number of classes of each label; the paper's are the choice (2) and the
        block, the prior of the stimulus side (3).
    task : str, default="multimodal"
        ``"multimodal"`` or ``"decoding"`` (``model_mode``).
    embed_dim : int, default=256
        Token width (``hidden_size``), a multiple of ``2 * n_heads``.
    n_layers : int, default=5
        Transformer layers (``n_layers``): 5 for one session, 22 for the paper's
        74 sessions.
    n_heads : int, default=8
        Attention heads (``n_heads``).
    mlp_ratio : float, default=2.0
        Feed-forward width over ``embed_dim`` (``inter_size / hidden_size``).
    n_sessions : int, default=1
        Sessions with their own input and output maps and embeddings.
    embed_multiplier : int, default=2
        Hidden width of an embedder over its input width (``mult``).
    activation : type[nn.Module], default=nn.GELU
        Feed-forward activation.
    drop_prob : float, default=0.4
        Dropout of the attention weights, of the heads' output before its linear
        map, and of the feed-forward output (``transformer.dropout``).
    drop_prob_embedding : float, default=0.2
        Dropout of the tokens (``embedder.dropout``).

    References
    ----------
    .. [zhang2025] Zhang, Y., Wang, Y., Azabou, M., Andre, A., Wang, Z., Lyu, H.,
       The International Brain Laboratory, Dyer, E., Paninski, L., & Hurwitz, C.
       (2025). Neural Encoding and Decoding at Scale. Proceedings of the 42nd
       International Conference on Machine Learning. arXiv:2504.08201.
    """

    _time_axis = "fixed"  # fixed: time_embedding, label_layers
    _channel_axis = "fixed"  # fixed: embedders.0, rate_layer

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_classes: Sequence[PositiveInt] = (2, 3),
        task: Literal["multimodal", "decoding"] = "multimodal",
        embed_dim: PositiveInt = 256,
        n_layers: PositiveInt = 5,
        n_heads: PositiveInt = 8,
        mlp_ratio: PositiveFloat = 2.0,
        n_sessions: PositiveInt = 1,
        embed_multiplier: PositiveInt = 2,
        activation: type[nn.Module] = nn.GELU,
        drop_prob: Probability = 0.4,
        drop_prob_embedding: Probability = 0.2,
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

        check_divisible(embed_dim=embed_dim, n_heads=n_heads, factor=2)
        mlp_dim = int(embed_dim * mlp_ratio)
        if mlp_dim < 1:
            raise ValueError(f"mlp_ratio must give a width >= 1, got {mlp_ratio}.")

        self.n_classes, self.task = tuple(n_classes), task
        self.embed_dim, self.n_sessions = embed_dim, n_sessions
        self.embed_multiplier = embed_multiplier
        self.n_labels = len(self.n_classes)
        # modalities with tokens: the spikes, the labels, the continuous behaviors
        self.n_tokenized = 1
        embedders = [self._embedder(self.n_chans, None)]
        if task == "multimodal":
            self.n_tokenized += self.n_labels + self.n_outputs
            # a label is one number that gives a token per bin
            embedders += [self._embedder(1, self.n_times) for _ in self.n_classes]
            embedders += [self._embedder(1, None) for _ in range(self.n_outputs)]
        self.embedders = nn.ModuleList(embedders)
        self.mask_token = nn.Parameter(torch.empty(embed_dim))
        self.modality_embedding = nn.Embedding(self.n_tokenized, embed_dim)
        self.time_embedding = nn.Embedding(self.n_tokenized * self.n_times, embed_dim)
        self.session_embedding = nn.Embedding(self.n_tokenized * n_sessions, embed_dim)
        self.dropout = nn.Dropout(drop_prob_embedding)

        layers = []
        for _ in range(n_layers):
            attention = TimmAttention(
                embed_dim,
                n_heads,
                qkv_bias=True,
                attn_drop=drop_prob,
                rotary_runs=self.n_tokenized,
                rotary_run_len=self.n_times,
            )
            # the reference drops the heads' output before its linear map, not after
            attention.proj = nn.Sequential(nn.Dropout(drop_prob), attention.proj)
            feed_forward = FeedForwardBlock(
                embed_dim,
                expansion=1,
                drop_p=0.0,
                activation=activation,
                hidden_features=mlp_dim,
                output_drop_p=drop_prob,
            )
            layers.append(PreNormBlock(embed_dim, attention, feed_forward))
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(embed_dim)

        self.rate_layer: Optional[nn.Module] = None
        if task == "multimodal":
            self.rate_layer = SessionLayers(
                [nn.Linear(embed_dim, self.n_chans) for _ in range(n_sessions)]
            )
        self.label_layers = nn.ModuleList(
            SessionLayers(
                [_LabelReadout(self.n_times, embed_dim, n) for _ in range(n_sessions)]
            )
            for n in self.n_classes
        )
        self.final_layer = self._behavior_readout()
        self._init_parameters()

    def _embedder(self, n_inputs: int, n_bins: int | None) -> SessionLayers:
        """Map of each session from ``(n, n_times, n_inputs)``, or from ``(n,
        n_inputs)`` spread over ``n_bins``, to tokens ``(n, n_times, embed_dim)``."""
        width = self.embed_multiplier * n_inputs
        layers = []
        for _ in range(self.n_sessions):
            steps: List[nn.Module] = [nn.Linear(n_inputs, width * (n_bins or 1))]
            if n_bins is not None:
                steps.append(nn.Unflatten(1, (n_bins, width)))
            steps += [nn.Softsign(), nn.Linear(width, self.embed_dim)]
            layers.append(nn.Sequential(*steps))
        return SessionLayers(layers)

    def _behavior_readout(self) -> SessionLayers:
        """Map of each session from a token to the ``n_outputs`` behaviors."""
        return SessionLayers(
            [nn.Linear(self.embed_dim, self.n_outputs) for _ in range(self.n_sessions)]
        )

    def _init_parameters(self) -> None:
        """PyTorch's defaults, then the reference's T-Fixup scaling of the values
        and of the output of each sub-layer."""
        # 0.67 L^(-1/4), L = n_layers
        gain = 0.67 * len(self.layers) ** (-1.0 / 4.0)
        nn.init.zeros_(self.mask_token)
        with torch.no_grad():
            for block in self.layers:
                block.attn.qkv.weight[2 * self.embed_dim :].mul_(gain * 2.0**0.5)
                block.attn.proj[1].weight.mul_(gain)
                block.mlp[0].weight.mul_(gain)
                block.mlp[3].weight.mul_(gain)

    def _flexible_axes(self, x: torch.Tensor, call_kwargs: dict) -> tuple[bool, bool]:
        # n_chans is the size of the largest session: a recording may have fewer
        return x.ndim >= 2 and 1 <= x.shape[1] <= self.n_chans, False

    def forward(
        self,
        x: torch.Tensor,
        session_ids: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Decode the continuous behavior from the spike counts ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.
        session_ids : torch.Tensor, optional
            Session of each trial, integers in ``[0, n_sessions)``, shape
            ``(batch,)``. Required with more than one session.
        ch_mask : torch.Tensor, optional
            ``True`` for real units, shape ``(batch, n_chans)``.
        return_features : bool
            Return the output tokens of the transformer instead.

        Returns
        -------
        torch.Tensor or dict
            Decoded behavior, shape ``(batch, n_outputs, n_times)``; or
            ``"features"``, the tokens ``(batch, n_modalities, n_times,
            embed_dim)``, and ``"cls_token"`` (None).
        """
        # tokens: (batch, n_tokenized, n_times, embed_dim)
        tokens = self._encode(x, None, None, None, session_ids, ch_mask)
        if return_features:
            out: Dict[str, Optional[torch.Tensor]] = {
                "features": tokens,
                "cls_token": None,
            }
            return out
        # (batch, n_outputs, n_times)
        return self._read_behavior(tokens, session_ids)

    def reconstruct(
        self,
        x: torch.Tensor,
        behavior: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
        session_ids: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """Predict spikes and behavior from the tokens that are not hidden.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.
        behavior : torch.Tensor, optional
            Continuous behavior, shape ``(batch, n_outputs, n_times)``.
        labels : torch.Tensor, optional
            Class index of each label, shape ``(batch, n_labels)``.
        hidden : torch.Tensor, optional
            ``True`` where a token is replaced by ``mask_token``, shape ``(batch,
            n_modalities, n_times)``, as from :meth:`mask`. By default, the
            behavior that is not given. Without effect with ``task="decoding"``.
        session_ids, ch_mask : torch.Tensor, optional
            As in :meth:`forward`.

        Returns
        -------
        dict
            ``"log_rates"``, the log of the expected count per bin ``(batch, n_chans,
            n_times)``, except with ``task="decoding"``; ``"label_logits"``, one
            tensor ``(batch, n_classes[i])`` per label; and ``"behavior"``, ``(batch,
            n_outputs, n_times)``.
        """
        # tokens: (batch, n_tokenized, n_times, embed_dim)
        tokens = self._encode(x, behavior, labels, hidden, session_ids, ch_mask)
        out: Dict[str, Union[torch.Tensor, List[torch.Tensor]]] = {}
        if self.rate_layer is not None:
            # log_rates: (batch, n_times, n_chans), from the spike tokens
            log_rates = self.rate_layer(tokens[:, 0], session_ids)
            out["log_rates"] = log_rates.transpose(1, 2)[:, : x.shape[1]]
        # (batch, n_classes[i]) from the tokens of label i, or from the spike tokens
        multimodal = self.task == "multimodal"
        out["label_logits"] = [
            layer(tokens[:, 1 + i if multimodal else 0], session_ids)
            for i, layer in enumerate(self.label_layers)
        ]
        out["behavior"] = self._read_behavior(tokens, session_ids)
        return out

    def _read_behavior(
        self, tokens: torch.Tensor, session_ids: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Continuous behavior ``(batch, n_outputs, n_times)`` from the output tokens
        ``(batch, n_tokenized, n_times, embed_dim)``."""
        if self.task == "decoding":
            # all behaviors from the spike tokens
            return self.final_layer(tokens[:, 0], session_ids).transpose(1, 2)
        # y: (batch, n_outputs, n_times, n_outputs), the last ones from each behavior
        y = self.final_layer(tokens[:, -self.n_outputs :], session_ids)
        # behavior i is output i at its own tokens
        return y.diagonal(dim1=1, dim2=3).transpose(1, 2)

    def mask(
        self,
        batch_size: int,
        mask_ratio: float = 0.3,
        schemes: Sequence[str] = ("encode", "decode", "spikes", "behavior", "both"),
    ) -> torch.Tensor:
        """Draw the tokens to hide and predict: one scheme per trial, uniformly.

        ``"encode"`` hides all spike tokens and ``"decode"`` all of the behavior;
        ``"spikes"`` hides random bins of the spikes, ``"behavior"`` random bins of
        each behavior, and ``"both"`` the same random bins of all modalities. As in
        the reference, the trials of a batch with the same scheme share its bins.

        Parameters
        ----------
        batch_size : int
            Number of trials.
        mask_ratio : float
            Probability to hide a bin.
        schemes : sequence of str
            Schemes to draw from.

        Returns
        -------
        torch.Tensor
            ``True`` at the hidden tokens, shape ``(batch, n_modalities, n_times)``.
        """
        shape = (self.n_tokenized, self.n_times)
        bins = torch.rand(shape, device=self.mask_token.device) < mask_ratio
        shared = torch.rand(shape[1], device=self.mask_token.device) < mask_ratio
        spikes = torch.zeros_like(bins)
        spikes[0] = True
        masks = {
            "encode": spikes,
            "decode": ~spikes,
            "spikes": bins & spikes,
            "behavior": bins & ~spikes,
            "both": shared.expand(shape),
        }
        drawn = torch.randint(len(schemes), (batch_size,), device=bins.device)
        return torch.stack([masks[scheme] for scheme in schemes])[drawn]

    def _encode(
        self,
        x: torch.Tensor,
        behavior: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        hidden: Optional[torch.Tensor],
        session_ids: Optional[torch.Tensor],
        ch_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Inputs of :meth:`reconstruct` to the transformer's output tokens
        ``(batch, n_tokenized, n_times, embed_dim)``."""
        batch_size, n_chans, n_times = x.shape
        if session_ids is None and self.n_sessions > 1:
            raise ValueError("session_ids is required with n_sessions > 1.")
        ch_mask = check_ch_mask(ch_mask, x)
        if ch_mask is not None:
            x = x.masked_fill(~ch_mask.unsqueeze(-1), -1.0)
        # (batch, n_chans, n_times), missing units at -1
        x = F.pad(x, (0, 0, 0, self.n_chans - n_chans), value=-1.0)
        # values: the input of each embedder, (batch, n_times, n_chans) for the spikes
        values: List[torch.Tensor] = [x.transpose(1, 2)]
        if self.task == "decoding":
            return self._transform(values, None, session_ids)
        # absent: the modalities that are not given
        absent = torch.zeros(self.n_tokenized, dtype=torch.bool, device=x.device)
        n_first = 1 + self.n_labels  # modalities before the continuous behaviors
        if labels is None:
            labels = x.new_zeros(batch_size, self.n_labels)
            absent[1:n_first] = True
        if behavior is None:
            behavior = x.new_zeros(batch_size, self.n_tokenized - n_first, n_times)
            absent[n_first:] = True
        # one input (batch, 1) per label and (batch, n_times, 1) per behavior
        values.extend(v.unsqueeze(1) for v in labels.to(x.dtype).unbind(1))
        values.extend(v.unsqueeze(2) for v in behavior.unbind(1))
        if hidden is None:
            hidden = absent[None, :, None].expand(batch_size, -1, n_times)
        return self._transform(values, hidden, session_ids)

    def _transform(
        self,
        values: List[torch.Tensor],
        hidden: Optional[torch.Tensor],
        session_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Input of each embedder to the transformer's output tokens ``(batch,
        n_tokenized, n_times, embed_dim)``; the ``hidden`` ones enter as
        ``mask_token``."""
        embedded: List[torch.Tensor] = []
        for i, embedder in enumerate(self.embedders):
            embedded.append(embedder(values[i], session_ids))
        # tokens: (batch, n_tokenized, n_times, embed_dim)
        tokens = self.dropout(torch.stack(embedded, dim=1))
        batch_size, _, n_times, _ = tokens.shape
        if hidden is not None:
            mask_token = self.mask_token.to(tokens.dtype)
            tokens = torch.where(hidden.unsqueeze(-1), mask_token, tokens)
        # sessions: (batch, n_tokenized), the row of each modality for the session
        sessions = torch.arange(self.n_tokenized, device=tokens.device)
        sessions = (sessions * self.n_sessions).expand(batch_size, -1)
        if session_ids is not None:
            sessions = sessions + session_ids.unsqueeze(1)
        # place: (batch, n_tokenized, embed_dim)
        place = self.modality_embedding.weight + self.session_embedding(sessions)
        # times: (n_tokenized, n_times, embed_dim), a table for each modality
        times = self.time_embedding.weight.unflatten(0, (self.n_tokenized, n_times))
        # tokens: (batch, n_tokenized * n_times, embed_dim), one modality after another
        tokens = (tokens + place.unsqueeze(2) + times).flatten(1, 2)
        for layer in self.layers:
            tokens = layer(tokens)
        return self.norm(tokens).unflatten(1, (self.n_tokenized, n_times))

    def reset_head(self, n_outputs: int) -> None:
        """Predict ``n_outputs`` continuous behaviors instead.

        Each behavior is a modality with its own tokens, so all that belongs to the
        continuous behaviors is drawn anew; the rest is kept.

        Parameters
        ----------
        n_outputs : int
            New number of continuous behaviors.
        """
        # the new modules take the dtype, device and mode of the model (mixin)
        self.final_layer = self._behavior_readout()
        if self.task == "multimodal":
            n_kept = 1 + self.n_labels
            self.n_tokenized = n_kept + self.n_outputs
            del self.embedders[n_kept:]
            self.embedders.extend(
                self._embedder(1, None) for _ in range(self.n_outputs)
            )
            for name, rows in (
                ("modality_embedding", 1),
                ("time_embedding", self.n_times),
                ("session_embedding", self.n_sessions),
            ):
                old = getattr(self, name).weight
                table = nn.Embedding(self.n_tokenized * rows, self.embed_dim).to(old)
                with torch.no_grad():
                    table.weight[: n_kept * rows] = old[: n_kept * rows]
                setattr(self, name, table)
            for block in self.layers:
                block.attn.rotary_runs = self.n_tokenized


class _LabelReadout(nn.Module):
    """Logits ``(batch, n_classes)`` of a label from tokens ``(batch, n_times,
    embed_dim)``: their learned weighted sum over the bins, then a linear map.

    Parameters
    ----------
    n_times, embed_dim, n_classes : int
        Sizes; the weights of the bins start uniform in [0, 1].
    """

    def __init__(self, n_times: int, embed_dim: int, n_classes: int):
        super().__init__()
        self.bin_weights = nn.Parameter(torch.empty(n_times))
        self.reset_parameters()
        self.linear = nn.Linear(embed_dim, n_classes)

    def reset_parameters(self) -> None:
        """Draw the weights of the bins from ``U(0, 1)``."""
        nn.init.uniform_(self.bin_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, embed_dim) -> (batch, n_classes)
        return self.linear(torch.einsum("btd,t->bd", x, self.bin_weights))
