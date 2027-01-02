# Authors: Julien Gadonneix <juliengado.2001@gmail.com>
#          Joel Ye (original Neural Data Transformer 2)
#
# License: MIT
# Adapted from https://github.com/joel99/context_general_bci at 0b3acbc (MIT).
# Copyright (c) 2024 Joel Ye
"""Neural Data Transformer 2 (NDT2) for multi-session binned spiking activity."""

from __future__ import annotations

import math
from functools import partial
from typing import Dict, Optional, Union

import torch
import torch.nn.functional as F
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn

from braindecode._validation import Probability, check_bounds, check_divisible
from braindecode.functional import check_ch_mask
from braindecode.models.base import EEGModuleMixin


class NDT2(EEGModuleMixin, nn.Module, license="mit"):
    r"""Neural Data Transformer 2 from Ye et al. (2023) [ye2023]_.

    :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model`

    :Application: Neural population dynamics (spikes)
    :Modality: iEEG
    :Task: Prediction, Embedding
    :Sampling rate: 50 Hz
    :Inputs: n_chans, n_outputs, n_times
    :Example: ``NDT2(n_chans=96, n_outputs=2, n_times=50, sfreq=50)``

    .. figure:: ../_static/model/ndt2_arch.png
       :align: center
       :alt: NDT2 architecture
       :width: 100%

       Overview of NDT2: (A) binned single-trial spiking activity is grouped
       into unit patches, unmasked patches and session/subject context
       embeddings enter the spatiotemporal Transformer encoder, and separate
       neural and behavior decoders reconstruct masked spike rates (Poisson
       NLL) or predict kinematics; (B) multi-session, multi-subject and
       multi-task pretraining trade data relevance for volume. Reproduced
       from Fig. 1 of [ye2023]_ (NeurIPS 2023).

    .. versionadded:: 2.2

    NDT2 is a space-time transformer over patches of units, pretrained by
    masked autoencoding on the spike counts of many sessions, subjects and
    tasks, then tuned on a new session and decoded into behavior. The
    implementation follows the authors' code
    (github.com/joel99/context_general_bci, MIT): the flat space-time path that
    its released checkpoints and the paper's experiments use.

    .. rubric:: Architecture Overview

    .. code-block:: text

        spike counts (batch, n_chans, n_times), one sample per 20 ms bin
          -> patches of patch_size units per bin        (batch, n_times * n_space, patch_size)
          -> count embeddings, concatenated             (batch, n_times * n_space, embed_dim)
          -> + time and space embeddings, context tokens
          -> n_layers causal transformer layers         (batch, n_times * n_space, embed_dim)
        decoding, forward():
          -> mean over the patches of each bin          (batch, n_times, embed_dim)
          -> + one query per decoded bin, n_decoder_layers causal layers
          -> linear readout                             (batch, n_outputs, n_times)
        pretraining, reconstruct():
          the encoder reads the visible patches only
          -> + one mask token per hidden patch, n_decoder_layers causal layers
          -> linear log firing rates                    (batch, n_hidden, patch_size)

    with ``n_space = ceil(n_chans / patch_size)``.

    .. rubric:: Macro Components

    ``NDT2.count_embedding``
        **Operations.** A learned ``embed_dim / patch_size``-vector per spike
        count, concatenated over the units of a patch.
        **Role.** Turns a patch of counts into one token.

    ``NDT2.encoder``
        **Operations.** Dropout, learned time and space embeddings, and
        post-norm transformer layers. A token attends to the tokens of its own
        and earlier bins, and to the context tokens; those attend to each other
        only.
        **Role.** Models the population across time and units; pretrained.

    ``NDT2.session_embedding``, ``NDT2.subject_embedding``, ``NDT2.task_embedding``
        **Operations.** One learned token per session, subject and task (the
        last with ``n_tasks > 0``), plus a learned vector per kind in the
        encoder.
        **Role.** Let the shared weights specialize to a recording context.

    ``NDT2.rate_decoder``, ``NDT2.rate_layer``
        **Operations.** Transformer layers over the encoded visible patches and
        ``mask_token`` at the hidden ones, then a linear map to one log rate per
        unit. Used by :meth:`reconstruct` only.
        **Role.** Masked autoencoding, with a Poisson likelihood.

    ``NDT2.behavior_decoder``, ``NDT2.final_layer``
        **Operations.** Transformer layers over the bin means of the encoder and
        ``query_token`` at each decoded bin, then a linear map to ``n_outputs``.
        **Role.** Decodes behavior, such as hand velocity, bin by bin.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** learned embeddings of up to ``max_n_times`` bins; causal
      attention, so an output bin never sees later bins.
    - **Spatial:** learned embeddings of up to ``max_n_space`` patches. Units
      are patched in their input order: the order must stay the same within a
      session.
    - **Spectral:** none.

    .. rubric:: Additional Mechanisms

    - Input requirements: integer spike counts in 20 ms bins (values are
      rounded, and embedded as at most ``max_count``). Recordings may have different
      numbers of units: pad them and pass ``ch_mask``.
    - The first ``n_lag_bins`` output bins are not decoded and hold zeros:
      leave them out of the loss and the score, as the reference does.
    - The embedding of a count of ``zero_count`` is fixed at zero. It is the
      reference's padding index, which its data also reach as a real count.
    - The layers are post-norm, as in the released checkpoints and the
      authors' run configurations; the paper's appendix says pre-norm.
    - The behavior decoder reads the context embeddings without passing them a
      gradient, as the reference.

    .. important::
       **Pre-trained weights available.** The authors' checkpoint pretrained on
       32 recordings of monkey Indy's motor cortex, spikes summed per
       electrode::

           model = NDT2.from_pretrained(
               "braindecode/ndt2-indy-pretrained", n_chans=96, n_outputs=2
           )

       The behavior decoder (``query_token``, ``behavior_decoder``,
       ``final_layer``) is not pretrained: tune the model on your session.

    Parameters
    ----------
    patch_size : int
        Units per token (``neurons_per_token``).
    embed_dim : int
        Token width (``hidden_size``), a multiple of ``patch_size`` and of
        ``n_heads``. The paper uses 128 for its single-session models.
    n_layers : int
        Encoder layers (``transformer.n_layers``).
    n_decoder_layers : int
        Layers of each decoder (``decoder_layers``).
    n_heads : int
        Attention heads (``transformer.n_heads``).
    mlp_ratio : float
        Feed-forward width over ``embed_dim`` (``feedforward_factor``).
    n_sessions, n_subjects : int
        Number of session and subject embeddings.
    n_tasks : int
        Number of task embeddings; ``0`` for no task token.
    max_count : int
        Largest embedded spike count (``max_neuron_count - 1``).
    zero_count : int
        Count whose embedding stays at zero (``pad_value``).
    max_n_times : int
        Number of time embeddings (``max_trial_length``), the longest window.
    max_n_space : int
        Number of space embeddings (``max_channels / neurons_per_token``).
    n_lag_bins : int
        First output bins left undecoded (``behavior_lag`` in bins).
    activation : type[nn.Module]
        Feed-forward activation.
    drop_prob : float
        Dropout of the tokens and of the transformer layers.

    References
    ----------
    .. [ye2023] Ye, J., Collinger, J. L., Wehbe, L., & Gaunt, R. (2023).
       Neural Data Transformer 2: Multi-context pretraining for neural spiking
       activity. Advances in Neural Information Processing Systems, 36.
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
        embed_dim: PositiveInt = 256,
        n_layers: PositiveInt = 6,
        n_decoder_layers: PositiveInt = 2,
        n_heads: PositiveInt = 4,
        mlp_ratio: PositiveFloat = 1.0,
        n_sessions: PositiveInt = 1,
        n_subjects: PositiveInt = 1,
        n_tasks: NonNegativeInt = 0,
        max_count: NonNegativeInt = 20,
        zero_count: NonNegativeInt = 5,
        max_n_times: PositiveInt = 250,
        max_n_space: PositiveInt = 9,
        n_lag_bins: NonNegativeInt = 6,
        activation: type[nn.Module] = nn.GELU,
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
        check_divisible(embed_dim=embed_dim, n_heads=n_heads)
        if int(embed_dim * mlp_ratio) < 1:
            raise ValueError(f"mlp_ratio must give a width >= 1, got {mlp_ratio}.")
        check_bounds(zero_count=zero_count, max_count=max_count)
        if not n_lag_bins < self.n_times <= max_n_times:
            raise ValueError(
                f"n_times must be in (n_lag_bins={n_lag_bins}, "
                f"max_n_times={max_n_times}], got {self.n_times}."
            )
        if self.n_chans > patch_size * max_n_space:
            raise ValueError(
                f"n_chans must be <= patch_size * max_n_space "
                f"({patch_size * max_n_space}), got {self.n_chans}."
            )

        self.patch_size, self.embed_dim = patch_size, embed_dim
        self.max_count, self.zero_count = max_count, zero_count
        self.max_n_times, self.max_n_space = max_n_times, max_n_space
        self.n_lag_bins, self.n_tasks = n_lag_bins, n_tasks
        self._min_n_times = n_lag_bins + 1

        self.count_embedding = nn.Embedding(
            max_count + 1, embed_dim // patch_size, padding_idx=zero_count
        )
        self.session_embedding = nn.Embedding(n_sessions, embed_dim)
        self.session_kind = nn.Parameter(torch.empty(embed_dim))
        self.subject_embedding = nn.Embedding(n_subjects, embed_dim)
        self.subject_kind = nn.Parameter(torch.empty(embed_dim))
        self.task_embedding = nn.Embedding(n_tasks, embed_dim) if n_tasks > 0 else None
        self.task_kind = nn.Parameter(torch.empty(embed_dim)) if n_tasks > 0 else None

        transformer = partial(
            _SpaceTimeTransformer,
            embed_dim=embed_dim,
            n_heads=n_heads,
            ffn_dim=int(embed_dim * mlp_ratio),
            max_n_times=max_n_times,
            activation=activation,
            drop_prob=drop_prob,
        )
        self.encoder = transformer(n_layers=n_layers, max_n_space=max_n_space)
        self.mask_token = nn.Parameter(torch.empty(embed_dim))
        self.rate_decoder = transformer(
            n_layers=n_decoder_layers, max_n_space=max_n_space
        )
        self.rate_layer = nn.Linear(embed_dim, patch_size)
        self.query_token = nn.Parameter(torch.empty(embed_dim))
        # reads one token per bin: no space embedding
        self.behavior_decoder = transformer(n_layers=n_decoder_layers, max_n_space=0)
        self.final_layer = nn.Linear(embed_dim, self.n_outputs)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """The reference's tokens: N(0, 1), and N(0, 1 / embed_dim) for the
        vectors of each context kind; the layers keep PyTorch's defaults."""
        nn.init.normal_(self.mask_token)
        nn.init.normal_(self.query_token)
        kinds = [self.session_kind, self.subject_kind]
        if self.task_kind is not None:
            kinds.append(self.task_kind)
        for kind in kinds:
            nn.init.normal_(kind, std=1 / math.sqrt(self.embed_dim))

    def forward(
        self,
        x: torch.Tensor,
        session_ids: Optional[torch.Tensor] = None,
        subject_ids: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Decode the binned spike counts ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.
        session_ids, subject_ids, task_ids : torch.Tensor, optional
            Embedding index of each sample, shape ``(batch,)``; ``None`` is
            index 0. ``task_ids`` needs ``n_tasks > 0``.
        ch_mask : torch.Tensor, optional
            ``True`` for real channels, shape ``(batch, n_chans)``.
        return_features : bool
            Return the encoder output instead of the decoded behavior.

        Returns
        -------
        torch.Tensor or dict
            Decoded behavior, shape ``(batch, n_outputs, n_times)``, zero in the
            first ``n_lag_bins`` bins; or ``"features"``, the encoder's bin
            means ``(batch, n_times, embed_dim)``, and ``"cls_token"`` (None).
        """
        batch_size, n_times = x.shape[0], x.shape[-1]
        # counts: (batch, n_times * n_space, patch_size); hidden: padded patches
        counts, hidden = self.patchify(x, ch_mask)
        n_space = counts.shape[1] // n_times
        # context, kinds: (batch, n_context, embed_dim)
        context, kinds = self._context(batch_size, session_ids, subject_ids, task_ids)
        bins = torch.arange(n_times, device=x.device)
        # times, spaces: (n_times * n_space,), the bin and the patch of each token
        times = bins.unsqueeze(1).expand(-1, n_space).flatten()
        spaces = torch.arange(n_space, device=x.device).repeat(n_times)
        # tokens: (batch, n_times * n_space, embed_dim)
        tokens = self._embed(counts)
        tokens = self.encoder(tokens, times, spaces, context + kinds, hidden)
        # tokens: (batch, n_times, n_space, embed_dim)
        tokens = tokens.unflatten(1, (n_times, n_space))
        if hidden is None:
            # features: (batch, n_times, embed_dim), mean over the patches of a bin
            features = tokens.mean(dim=2)
        else:
            real = (~hidden).unflatten(1, (n_times, n_space)).unsqueeze(-1).to(tokens)
            features = (tokens * real).sum(dim=2) / real.sum(dim=2)
        if return_features:
            out: Dict[str, Optional[torch.Tensor]] = {
                "features": features,
                "cls_token": None,
            }
            return out
        # y: (batch, n_times + n_decoded, embed_dim), one query per decoded bin
        decoded = bins[self.n_lag_bins :]
        queries = self.query_token.expand(batch_size, decoded.shape[0], -1)
        y = self.behavior_decoder(
            torch.cat([features, queries], dim=1),
            torch.cat([bins, decoded]),
            None,
            context.detach(),
            None,
        )
        # y: (batch, n_decoded, n_outputs)
        y = self.final_layer(y[:, n_times:])
        # (batch, n_outputs, n_times), zeros in the undecoded bins
        return F.pad(y, (0, 0, self.n_lag_bins, 0)).transpose(1, 2)

    def reconstruct(
        self,
        x: torch.Tensor,
        visible: torch.Tensor,
        masked: torch.Tensor,
        session_ids: Optional[torch.Tensor] = None,
        subject_ids: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        ch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict the masked patches of ``x`` from its visible ones, the
        pretraining objective.

        Patch ``t * n_space + s`` holds the ``s``-th group of ``patch_size``
        units at bin ``t``, as :meth:`patchify` returns them. The reference
        draws one random split per batch, half of the patches masked, and
        minimizes the Poisson negative log-likelihood of the masked counts over
        the real units.

        Parameters
        ----------
        x : torch.Tensor
            Spike counts, shape ``(batch, n_chans, n_times)``.
        visible, masked : torch.Tensor
            Indices of the patches the encoder reads and of those to predict.
        session_ids, subject_ids, task_ids, ch_mask : torch.Tensor, optional
            As in :meth:`forward`.

        Returns
        -------
        torch.Tensor
            Log firing rates per bin, shape ``(batch, len(masked), patch_size)``.
        """
        batch_size, n_times = x.shape[0], x.shape[-1]
        counts, hidden = self.patchify(x, ch_mask)
        n_space = counts.shape[1] // n_times
        context, kinds = self._context(batch_size, session_ids, subject_ids, task_ids)
        order = torch.cat([visible, masked])
        # time and space index of each patch
        times = torch.div(order, n_space, rounding_mode="floor")
        spaces = order % n_space
        if hidden is not None:
            hidden = hidden[:, order]
        n_visible = visible.shape[0]
        # tokens: (batch, n_visible, embed_dim)
        tokens = self._embed(counts[:, visible])
        tokens = self.encoder(
            tokens,
            times[:n_visible],
            spaces[:n_visible],
            context + kinds,
            None if hidden is None else hidden[:, :n_visible],
        )
        # y: (batch, n_visible + n_masked, embed_dim)
        mask_tokens = self.mask_token.expand(batch_size, masked.shape[0], -1)
        y = self.rate_decoder(
            torch.cat([tokens, mask_tokens], dim=1), times, spaces, context, hidden
        )
        return self.rate_layer(y[:, n_visible:])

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
            Integer counts ``(batch, n_times * n_space, patch_size)``, bin by
            bin, zeros at the missing units; and the patches without a real unit,
            ``(batch, n_times * n_space)``, or ``None`` without ``ch_mask``.
        """
        n_chans, n_times = x.shape[1], x.shape[2]
        n_space = -(-n_chans // self.patch_size)
        if n_space > self.max_n_space or n_times > self.max_n_times:
            raise ValueError(
                f"NDT2 reads at most {self.patch_size * self.max_n_space} channels and "
                f"{self.max_n_times} time samples, got {n_chans} and {n_times}."
            )
        n_pad = n_space * self.patch_size - n_chans
        ch_mask = check_ch_mask(ch_mask, x)
        hidden: Optional[torch.Tensor] = None
        if ch_mask is not None:
            x = x.masked_fill(~ch_mask.unsqueeze(-1), 0.0)
            # empty: (batch, n_space), patches without a real unit
            empty = ~F.pad(ch_mask, (0, n_pad)).unflatten(1, (n_space, -1)).any(dim=2)
            hidden = empty.repeat(1, n_times)
        # counts: (batch, n_times, n_space * patch_size)
        counts = F.pad(x.transpose(1, 2), (0, n_pad))
        counts = counts.round().long()
        # (batch, n_times * n_space, patch_size)
        return counts.reshape(x.shape[0], n_times * n_space, self.patch_size), hidden

    def _embed(self, counts: torch.Tensor) -> torch.Tensor:
        """Clipped counts ``(batch, n_tokens, patch_size)`` to their concatenated
        embeddings ``(batch, n_tokens, embed_dim)``."""
        return self.count_embedding(counts.clamp(0, self.max_count)).flatten(-2)

    def _context(
        self,
        batch_size: int,
        session_ids: Optional[torch.Tensor],
        subject_ids: Optional[torch.Tensor],
        task_ids: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Context tokens and the vectors of their kinds, each
        ``(batch, n_context, embed_dim)``; index 0 for ids that are None."""
        first = torch.zeros(
            batch_size, dtype=torch.long, device=self.session_kind.device
        )
        tokens = [
            self.session_embedding(first if session_ids is None else session_ids),
            self.subject_embedding(first if subject_ids is None else subject_ids),
        ]
        kinds = [self.session_kind, self.subject_kind]
        if self.task_embedding is not None and self.task_kind is not None:
            tokens.append(self.task_embedding(first if task_ids is None else task_ids))
            kinds.append(self.task_kind)
        elif task_ids is not None:
            raise ValueError("task_ids needs a model built with n_tasks > 0.")
        return torch.stack(tokens, dim=1), torch.stack(kinds).expand(batch_size, -1, -1)


class _SpaceTimeTransformer(nn.Module):
    """Causal transformer over tokens placed in time and space.

    Steps: dropout, learned time (and space) embeddings, the context tokens
    appended, post-norm transformer layers, the context dropped, dropout. A token
    attends to the tokens of its own and earlier times and to the context; the
    context attends to itself only. ``(batch, n_tokens, embed_dim)`` in and out.

    Parameters
    ----------
    embed_dim : int
        Token width.
    n_layers, n_heads, ffn_dim : int
        Layers, attention heads and feed-forward width.
    max_n_times : int
        Number of time embeddings.
    max_n_space : int
        Number of space embeddings; ``0`` for none.
    activation : type[nn.Module]
        Feed-forward activation.
    drop_prob : float
        Dropout before and after the layers, and inside them.
    """

    def __init__(
        self,
        embed_dim: int,
        n_layers: int,
        n_heads: int,
        ffn_dim: int,
        max_n_times: int,
        max_n_space: int,
        activation: type[nn.Module],
        drop_prob: float,
    ):
        super().__init__()
        self.time_embedding = nn.Embedding(max_n_times, embed_dim)
        self.space_embedding = (
            nn.Embedding(max_n_space, embed_dim) if max_n_space > 0 else None
        )
        layer = nn.TransformerEncoderLayer(
            embed_dim,
            n_heads,
            dim_feedforward=ffn_dim,
            dropout=drop_prob,
            activation=activation(),
            batch_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.dropout = nn.Dropout(drop_prob)

    def forward(
        self,
        tokens: torch.Tensor,
        times: torch.Tensor,
        spaces: Optional[torch.Tensor],
        context: torch.Tensor,
        hidden: Optional[torch.Tensor],
    ) -> torch.Tensor:
        n_tokens, n_context = tokens.shape[1], context.shape[1]
        # x: (batch, n_tokens, embed_dim), tokens at their times (and spaces)
        x = self.dropout(tokens) + self.time_embedding(times)
        if self.space_embedding is not None and spaces is not None:
            x = x + self.space_embedding(spaces)
        # blocked: (n_tokens + n_context, n_tokens + n_context), True where the
        # row may not attend to the column: later tokens, and every token for the
        # context rows
        later = times.unsqueeze(0) > times.unsqueeze(1)
        blocked = F.pad(F.pad(later, (0, 0, 0, n_context), value=True), (0, n_context))
        if hidden is not None:
            hidden = F.pad(hidden, (0, n_context))
        # x: (batch, n_tokens + n_context, embed_dim)
        x = self.layers(
            torch.cat([x, context], dim=1),
            mask=blocked,
            src_key_padding_mask=hidden,
            is_causal=False,
        )
        return self.dropout(x[:, :n_tokens])
