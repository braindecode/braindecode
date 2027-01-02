# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#          Yizi Zhang, Yanchen Wang (original MtM)
#
# License: MIT
# Adapted from https://github.com/colehurwitz/IBL_MtM_model at e0c39bd (MIT).
# Copyright (c) 2024 Cole Hurwitz
"""Multi-task-masking (MtM) transformers for multi-region binned spiking activity."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode._validation import Probability, check_divisible
from braindecode.functional import check_ch_mask
from braindecode.models.base import EEGModuleMixin
from braindecode.modules import (
    FeedForwardBlock,
    MultiHeadAttention,
    PreNormTransformerBlock,
)


class MtM(EEGModuleMixin, nn.Module, license="mit"):
    r"""Multi-task-masking model from Zhang et al. (2024) [zhang2024]_.

    :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model`

    :Application: Neural population dynamics (spikes)
    :Modality: iEEG
    :Task: Prediction, Embedding
    :Inputs: n_chans, n_outputs, n_times
    :Sampling rate: 50 Hz
    :Example: ``MtM(n_chans=274, n_outputs=2, n_times=100, sfreq=50)``

    .. figure:: ../_static/model/mtm_arch.png
       :align: center
       :alt: MtM architecture and masking schemes
       :width: 100%

       MtM: (A) the four masking schemes, each with its evaluation task; the colored
       counts are hidden and predicted, the hatched ones only hidden; (B) one token
       per bin, after a prompt token that tells the scheme. Reproduced from Fig. 1
       of [zhang2024]_ (CC BY 4.0).

    .. versionadded:: 2.2

    MtM is a way to pretrain a transformer on the spike counts of neurons from
    many brain regions: each batch hides neurons, time bins or a region, and a
    prompt token tells the network which. The same token selects the matching
    behavior at test time. This class holds the two networks of the paper,
    NDT1-stitch (``patch_size=None``) and NDT2 (``patch_size=128``), as
    re-implemented by its authors, and the masks, :meth:`mask`. The
    implementation follows their code (github.com/colehurwitz/IBL_MtM_model,
    MIT).

    .. rubric:: Architecture Overview

    .. code-block:: text

        spike counts (batch, n_chans, n_times), one sample per 20 ms bin
          -> patch_size=None: the session's read-in    (batch, n_times, read_in_dim)
             patch_size=P:    patches of P units       (batch, n_times * n_space, P)
          -> linear, softsign, linear                  (batch, n_tokens, embed_dim)
          -> + time (and space) embeddings, session and prompt tokens in front
          -> n_layers pre-norm transformer layers, LayerNorm
          -> linear log firing rates                   (batch, n_chans, n_times)
        forward():
          -> linear readout of all the rates           (batch, n_outputs)
        reconstruct() returns the log firing rates, the pretraining objective

    with ``n_space = ceil(n_chans / patch_size)``.

    .. rubric:: Macro Components

    ``MtM.read_in``, ``MtM.rate_layer``
        **Operations.** One linear map per session, from its units to
        ``read_in_dim`` and from the tokens back to its units. With patches there
        is no read-in, and one ``rate_layer`` serves all sessions. With
        ``n_sessions=0``, the NDT1 of a single session, there is no read-in
        either.
        **Role.** Lets sessions with different neurons share the transformer.

    ``MtM.embedder``, ``MtM.time_embedding``, ``MtM.space_embedding``
        **Operations.** Linear map to ``embed_multiplier`` times the width,
        softsign and linear map to ``embed_dim``; learned embeddings of the bin
        and, with patches, of the patch, each followed by a LayerNorm.
        **Role.** Turns a population vector or a patch into a token.

    ``MtM.session_embedding``, ``MtM.prompt_embedding``
        **Operations.** One learned token per session and per masking scheme, put
        before the others.
        **Role.** The context of the recording and of the task.

    ``MtM.layers``
        **Operations.** Self-attention and a two-layer feed-forward block. With
        ``scheme="causal"``, a bin attends to itself and to the bins before it.
        **Role.** Models the population across time and units; pretrained.

    ``MtM.final_layer``
        **Operations.** One linear map from the log rates of all units and bins.
        **Role.** Decodes a trial-level variable such as the choice, or one value
        per bin (``n_outputs=n_times``), as the paper's linear decoders.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** learned embedding of each of the ``n_times`` bins.
    - **Spatial:** the session's read-in, or a learned embedding per patch. Units
      are patched in their input order: keep the order of a session fixed.
    - **Spectral:** none.

    .. rubric:: Additional Mechanisms

    - Input requirements: raw spike counts in 20 ms bins, 100 bins from 0.5 s
      before to 1.5 s after the stimulus in the paper. Sessions may have
      different numbers of units: put the missing ones last and pass ``ch_mask``,
      or give fewer channels.
    - ``scheme`` is one of ``"neuron"``, ``"causal"``, ``"inter-region"`` and
      ``"intra-region"``, the order of the prompts. A model built with
      ``prompt=False`` also takes ``"temporal"``, the scheme of the baseline.
    - Pretraining draws one scheme per batch, hides the counts it selects and
      minimizes the Poisson negative log-likelihood of the targets::

          hidden, target = MtM.mask(x, scheme, region=region)
          log_rates = model.reconstruct(hidden, scheme)
          loss = torch.nn.functional.poisson_nll_loss(log_rates[target], x[target])

    - The missing units of the last patch read the counts of the units
      ``patch_size`` before them, as in the reference, and -1 in a recording with
      fewer units than ``patch_size``.
    - With patches, the causal attention compares token indices modulo
      ``n_times``, as the reference, whose released weights were trained so. With
      more than one patch per bin this is not an order in time: hide the future
      counts, as :meth:`mask` does.
    - The session and prompt tokens attend to all bins, also in causal mode.

    Parameters
    ----------
    patch_size : int or None, default=None
        Units per token (``max_space_F``), 128 for NDT2, whose released weights have
        ``embed_dim=128`` and ``mlp_ratio=4``. ``None``, the network of the main
        results, makes one token per bin.
    embed_dim : int, default=512
        Token width (``hidden_size``), a multiple of ``n_heads``.
    n_layers : int, default=5
        Transformer layers (``n_layers``).
    n_heads : int, default=8
        Attention heads (``n_heads``).
    mlp_ratio : float, default=2.0
        Feed-forward width over ``embed_dim`` (``inter_size / hidden_size``).
    n_sessions : int, default=1
        Sessions with their own token and, without patches, read-in and rate
        layer. ``0`` builds the network of a single session without them.
    read_in_dim : int, default=668
        Width of the read-in (``n_channels``).
    embed_multiplier : int, default=2
        Hidden width of ``embedder`` over its input width (``mult``).
    prompt : bool, default=True
        Prepend the token of the masking scheme (``use_prompt``).
    activation : type[nn.Module], default=nn.GELU
        Feed-forward activation.
    drop_prob : float, default=0.4
        Dropout of the attention weights, of the heads' output before its linear
        map, and of the feed-forward output (``transformer.dropout``).
    drop_prob_embedding : float, default=0.2
        Dropout of the tokens (``embedder.dropout``).

    References
    ----------
    .. [zhang2024] Zhang, Y., Wang, Y., Jimenez-Beneto, D., Wang, Z., Azabou, M.,
       Richards, B., Winter, O., The International Brain Laboratory, Dyer, E.,
       Paninski, L., & Hurwitz, C. (2024). Towards a "universal translator" for
       neural dynamics at single-cell, single-spike resolution. Advances in Neural
       Information Processing Systems, 37. arXiv:2407.14668.
    """

    _time_axis = "fixed"  # fixed: time_embedding, final_layer.weight
    _channel_axis = "fixed"  # fixed: read_in, final_layer.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        patch_size: PositiveInt | None = None,
        embed_dim: PositiveInt = 512,
        n_layers: PositiveInt = 5,
        n_heads: PositiveInt = 8,
        mlp_ratio: PositiveFloat = 2.0,
        n_sessions: NonNegativeInt = 1,
        read_in_dim: PositiveInt = 668,
        embed_multiplier: PositiveInt = 2,
        prompt: bool = True,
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

        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        mlp_dim = int(embed_dim * mlp_ratio)
        if mlp_dim < 1:
            raise ValueError(f"mlp_ratio must give a width >= 1, got {mlp_ratio}.")

        self.patch_size, self.embed_dim = patch_size, embed_dim
        self.n_sessions = n_sessions
        # tokens per bin: one, or one per patch of units
        self.n_space = 1 if patch_size is None else -(-self.n_chans // patch_size)
        stitched = patch_size is None and n_sessions > 0
        token_dim = patch_size or (read_in_dim if stitched else self.n_chans)

        self.read_in: Optional[nn.Module] = None
        if stitched:
            self.read_in = _SessionLayers(
                [nn.Linear(self.n_chans, read_in_dim) for _ in range(n_sessions)]
            )
        self.embedder = nn.Sequential(
            nn.Linear(token_dim, embed_multiplier * token_dim),
            nn.Softsign(),
            nn.Linear(embed_multiplier * token_dim, embed_dim),
        )
        self.time_embedding = nn.Sequential(nn.Embedding(self.n_times, embed_dim))
        self.space_embedding: Optional[nn.Module] = None
        if patch_size is not None:
            self.time_embedding.append(nn.LayerNorm(embed_dim))
            self.space_embedding = nn.Sequential(
                nn.Embedding(self.n_space, embed_dim), nn.LayerNorm(embed_dim)
            )
        self.session_embedding = (
            nn.Embedding(n_sessions, embed_dim) if n_sessions > 0 else None
        )
        # masking schemes with a prompt, in the order of the reference
        self.schemes = ["neuron", "causal", "inter-region", "intra-region"]
        self.prompt_embedding = (
            nn.Embedding(len(self.schemes), embed_dim) if prompt else None
        )
        self.dropout = nn.Dropout(drop_prob_embedding)

        layers = []
        for _ in range(n_layers):
            attention = MultiHeadAttention(embed_dim, n_heads, dropout=drop_prob)
            # the reference also drops the heads' output before its linear map
            attention.projection = nn.Sequential(
                nn.Dropout(drop_prob), attention.projection
            )
            feed_forward = FeedForwardBlock(
                embed_dim,
                expansion=1,
                drop_p=0.0,
                activation=activation,
                hidden_features=mlp_dim,
                output_drop_p=drop_prob,
            )
            layers.append(
                PreNormTransformerBlock(
                    embed_dim, attention, feed_forward, drop_prob=0.0
                )
            )
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.rate_layer: nn.Module
        if stitched:
            self.rate_layer = _SessionLayers(
                [nn.Linear(embed_dim, self.n_chans) for _ in range(n_sessions)]
            )
        else:
            self.rate_layer = nn.Linear(embed_dim, patch_size or self.n_chans)
        self.final_layer = nn.Linear(self.n_chans * self.n_times, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """PyTorch's defaults, then the reference's T-Fixup scaling of the values
        and of the output of each sub-layer."""
        # 0.67 L^(-1/4), L = n_layers
        gain = 0.67 * len(self.layers) ** (-1.0 / 4.0)
        with torch.no_grad():
            for block in self.layers:
                attention, feed_forward = block[0].fn[1], block[1].fn[1]
                attention.values.weight.mul_(gain * 2.0**0.5)
                attention.projection[1].weight.mul_(gain)
                feed_forward[0].weight.mul_(gain)
                feed_forward[3].weight.mul_(gain)

    def _flexible_axes(self, x: torch.Tensor, call_kwargs: dict) -> tuple[bool, bool]:
        # n_chans is the size of the largest session: a recording may have fewer
        return x.ndim >= 2 and 1 <= x.shape[1] <= self.n_chans, False

    def forward(
        self,
        x: torch.Tensor,
        scheme: str = "neuron",
        session_ids: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Decode the binned spike counts ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.
        scheme : str
            Masking scheme whose prompt is given. The paper decodes the choice with
            ``"neuron"`` and the whisker motion with ``"causal"``.
        session_ids : torch.Tensor, optional
            Session of each trial, integers in ``[0, n_sessions)``, shape
            ``(batch,)``. Required with more than one session.
        ch_mask : torch.Tensor, optional
            ``True`` for real units, shape ``(batch, n_chans)``. The missing ones
            come last.
        return_features : bool
            Return the output tokens of the transformer instead.

        Returns
        -------
        torch.Tensor or dict
            Decoded variable, shape ``(batch, n_outputs)``; or ``"features"``, the
            tokens ``(batch, n_times * n_space, embed_dim)``, and ``"cls_token"``
            (None).
        """
        if return_features:
            out: Dict[str, Optional[torch.Tensor]] = {
                "features": self._encode(x, scheme, session_ids, ch_mask),
                "cls_token": None,
            }
            return out
        # log_rates: (batch, n_units, n_times), then (batch, n_chans, n_times)
        log_rates = self.reconstruct(x, scheme, session_ids, ch_mask)
        log_rates = F.pad(log_rates, (0, 0, 0, self.n_chans - x.shape[1]))
        return self.final_layer(log_rates.flatten(1))

    def reconstruct(
        self,
        x: torch.Tensor,
        scheme: str = "neuron",
        session_ids: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Log firing rates of all units and bins, the pretraining objective.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, zero where hidden, see :meth:`mask`; shape ``(batch,
            n_chans, n_times)``.
        scheme, session_ids, ch_mask
            As in :meth:`forward`.

        Returns
        -------
        torch.Tensor
            Log of the expected count per bin, shape ``(batch, n_chans,
            n_times)``, zero for missing units.
        """
        batch_size, n_chans, n_times = x.shape
        # tokens: (batch, n_times * n_space, embed_dim)
        tokens = self._encode(x, scheme, session_ids, ch_mask)
        if self.read_in is not None:
            # log_rates: (batch, n_times, n_chans), by the session's layer
            log_rates = self.rate_layer(tokens, session_ids)
        else:
            # log_rates: (batch, n_times, n_space * patch_size)
            log_rates = self.rate_layer(tokens).reshape(batch_size, n_times, -1)
        log_rates = log_rates[..., :n_chans].transpose(1, 2)
        if ch_mask is not None:
            log_rates = log_rates.masked_fill(
                ~ch_mask.to(torch.bool).unsqueeze(-1), 0.0
            )
        return log_rates

    @staticmethod
    def mask(
        x: torch.Tensor,
        scheme: str,
        region: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hide the counts that one masking scheme predicts.

        ``"neuron"`` hides random units of each trial, ``"causal"`` and
        ``"temporal"`` random bins, ``"inter-region"`` a whole region, and
        ``"intra-region"`` random units of a region, given the rest of that region
        only: all other regions are hidden too, but are not targets.

        The reference draws one scheme and one region per batch, uniformly, the
        region among those of the recording, and hides 60 % of the bins with
        ``"causal"`` and 30 % of the units otherwise.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.
        scheme : str
            Masking scheme.
        region : torch.Tensor, optional
            ``True`` for the units of the drawn region, shape ``(n_chans,)`` or
            ``(batch, n_chans)``. Required by the two region schemes.
        mask_ratio : float
            Probability to hide a unit or a bin.

        Returns
        -------
        tuple of torch.Tensor
            ``x`` with zeros where hidden, and ``True`` at the counts to predict,
            both of the shape of ``x``.
        """
        batch_size, n_chans, n_times = x.shape
        if scheme in ("causal", "temporal"):
            # hidden: (batch, 1, n_times)
            hidden = torch.rand(batch_size, 1, n_times, device=x.device) < mask_ratio
            return x.masked_fill(hidden, 0), hidden.expand_as(x)
        # hidden: (batch, n_chans, 1)
        hidden = torch.rand(batch_size, n_chans, 1, device=x.device) < mask_ratio
        if scheme == "neuron":
            return x.masked_fill(hidden, 0), hidden.expand_as(x)
        if scheme not in ("inter-region", "intra-region"):
            raise ValueError(f"unknown masking scheme {scheme!r}.")
        if region is None:
            raise ValueError(f"scheme {scheme!r} needs region.")
        inside = region.bool().unsqueeze(-1)
        if scheme == "inter-region":
            return x.masked_fill(inside, 0), inside.expand_as(x)
        return x.masked_fill(hidden | ~inside, 0), (hidden & inside).expand_as(x)

    def _encode(
        self,
        x: torch.Tensor,
        scheme: str,
        session_ids: Optional[torch.Tensor],
        ch_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Counts ``(batch, n_chans, n_times)`` to the transformer's output tokens
        ``(batch, n_times * n_space, embed_dim)``, without the context tokens."""
        batch_size, n_chans, n_times = x.shape
        if session_ids is None and self.n_sessions > 1:
            raise ValueError("session_ids is required with n_sessions > 1.")
        ch_mask = check_ch_mask(ch_mask, x)
        if ch_mask is not None:
            x = x.masked_fill(~ch_mask.unsqueeze(-1), 0)
        missing: Optional[torch.Tensor] = None
        if self.patch_size is None:
            # y: (batch, n_times, n_chans), one population vector per bin
            y = F.pad(x, (0, 0, 0, self.n_chans - n_chans)).transpose(1, 2)
            if self.read_in is not None:
                y = self.read_in(y, session_ids)  # (batch, n_times, read_in_dim)
        else:
            # y: (batch, n_times * n_space, patch_size); missing: (batch, n_space)
            y, missing = self._patchify(x, ch_mask, self.patch_size)
        # tokens: (batch, n_times * n_space, embed_dim), all patches of a bin in a row
        tokens = self.embedder(y)
        n_tokens = tokens.shape[1]
        n_space = n_tokens // n_times
        order = torch.arange(n_tokens, device=x.device)
        times = torch.div(order, n_space, rounding_mode="floor")
        tokens = tokens + self.time_embedding(times)
        if self.space_embedding is not None:
            tokens = tokens + self.space_embedding(order % n_space)

        # context tokens in front: the session's, then the scheme's
        context = []
        if self.session_embedding is not None:
            if session_ids is None:
                session_ids = torch.zeros(batch_size, dtype=torch.long, device=x.device)
            context.append(self.session_embedding(session_ids).unsqueeze(1))
        if self.prompt_embedding is not None:
            if scheme not in self.schemes:
                raise ValueError(
                    f"no prompt for scheme '{scheme}', only {self.schemes}."
                )
            prompt = self.prompt_embedding.weight[self.schemes.index(scheme)]
            context.append(prompt.expand(batch_size, 1, -1))
        n_context = len(context)
        # tokens: (batch, n_context + n_tokens, embed_dim)
        tokens = self.dropout(torch.cat(context + [tokens], dim=1))

        # visible: (1 or batch, 1, n_context + n_tokens, n_context + n_tokens)
        visible: Optional[torch.Tensor] = None
        if scheme == "causal":
            # bin of a token, and with patches the reference's index modulo n_times,
            # counted with the patches of the largest session
            index = (times * self.n_space + order % n_space) % n_times
            causal = index.unsqueeze(0) <= index.unsqueeze(1)
            visible = F.pad(causal, (n_context, 0, n_context, 0), value=True)
            visible = visible[None, None]
        if missing is not None:
            # nobody reads the patches without a real unit, but themselves
            read = F.pad(~missing.repeat(1, n_times), (n_context, 0), value=True)
            itself = torch.eye(read.shape[1], dtype=torch.bool, device=x.device)
            read = read[:, None, None] | itself
            visible = read if visible is None else read & visible
        for layer in self.layers:
            if visible is None:
                tokens = layer(tokens)
            else:
                tokens = layer.forward_masked(tokens, visible)
        return self.norm(tokens)[:, n_context:]

    @staticmethod
    def _patchify(
        x: torch.Tensor, ch_mask: Optional[torch.Tensor], patch_size: int
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Counts ``(batch, n_chans, n_times)`` to patches ``(batch, n_times *
        n_space, patch_size)`` and, with ``ch_mask``, the patches without a real
        unit, ``(batch, n_space)``."""
        batch_size, n_chans, n_times = x.shape
        n_space = -(-n_chans // patch_size)
        # units: (n_space * patch_size,), the unit that each place reads
        units = torch.arange(n_space * patch_size, device=x.device)
        n_real = torch.full((batch_size, 1), n_chans, device=x.device)
        missing: Optional[torch.Tensor] = None
        if ch_mask is not None:
            n_real = ch_mask.sum(dim=1, keepdim=True)
            missing = units[::patch_size] >= n_real
        # a place after the last real unit reads the same place of the patch before
        units = torch.where(units < n_real, units, units - patch_size)
        # empty: (batch, n_space * patch_size), no patch before, or no real unit
        empty = (units < 0) | (units >= n_real)
        places = units.masked_fill(empty, 0).unsqueeze(-1).expand(-1, -1, n_times)
        # -1, the padding of the reference
        y = x.gather(1, places).masked_fill(empty.unsqueeze(-1), -1)
        # y: (batch, n_times, n_space, patch_size)
        y = y.transpose(1, 2).unflatten(-1, (n_space, patch_size))
        return y.flatten(1, 2), missing


class _SessionLayers(nn.Module):
    """One layer per recording session, each applied to the trials of its session.

    ``(batch, ...)`` is sorted by session, split, passed through the layers and put
    back in order. Unlike :class:`~braindecode.modules.SubjectLayers`, the layers of
    sessions absent from a batch get no gradient at all, so an optimizer leaves them,
    their momentum and their weight decay alone.
    """

    def __init__(self, layers: Sequence[nn.Module]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(
        self, x: torch.Tensor, session_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply to trial ``i`` of ``x`` the layer ``session_ids[i]``, integers of
        shape ``(batch,)``; ``None`` applies the first layer to all of them."""
        if session_ids is None:
            return self.layers[0](x)
        n_sessions = len(self.layers)
        if bool(((session_ids < 0) | (session_ids >= n_sessions)).any()):
            raise ValueError(f"session_ids must be in [0, {n_sessions}).")
        order = torch.argsort(session_ids, stable=True)
        counts: List[int] = torch.bincount(session_ids, minlength=n_sessions).tolist()
        slices = x[order].split(counts)
        out: List[torch.Tensor] = []
        for i, layer in enumerate(self.layers):
            if counts[i] > 0:
                out.append(layer(slices[i]))
        return torch.cat(out)[torch.argsort(order)]
