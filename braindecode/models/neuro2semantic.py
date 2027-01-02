# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Neuro2Semantic bidirectional LSTM encoder for iEEG semantic decoding."""

from __future__ import annotations

from typing import Annotated

import torch
from pydantic import Field, PositiveFloat, PositiveInt
from torch import nn

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
    check_n_chans,
)


class Neuro2Semantic(EEGModuleMixin, nn.Module):
    r"""Neuro2Semantic from Shams et al. (2025) [shams2025neuro2semantic]_.

    :bdg-secondary:`Recurrent`

    :Application: Speech Decoding
    :Modality: iEEG
    :Task: Prediction, Embedding
    :Sampling rate: 100 Hz
    :Inputs: n_chans, n_outputs
    :Example: ``Neuro2Semantic(n_chans=64, n_outputs=1536, n_times=200, sfreq=100.0)``

    .. figure:: ../_static/model/neuro2semantic_arch.png
       :align: center
       :alt: Neuro2Semantic Architecture
       :width: 640px

    .. versionadded:: 2.2

    Clean-room PyTorch implementation of the neural encoder (``NeuralEncoder``)
    from **Neuro2Semantic** (*A Transfer Learning Framework for Semantic
    Reconstruction of Continuous Language from Human Intracranial EEG*, Shams
    et al., Interspeech 2025) [shams2025neuro2semantic]_. This class implements
    the intracranial EEG-to-semantic-embedding encoder and a linear readout
    head; the external frozen text encoder and Vec2Text language-model
    corrector used for sentence generation are not part of this class.

    .. rubric:: Architecture Overview

    ``Neuro2Semantic`` transposes an intracranial EEG (iEEG) window into a
    time-major sequence, models bidirectional temporal context with a stacked
    LSTM, pools valid time steps by (masked) mean averaging, projects to a
    semantic embedding space with dropout, batch normalization, and unit-sphere
    L2 normalization, and applies a linear readout head::

        (batch, n_chans, n_times)
          -> transpose(1, 2)                                -> (batch, n_times, n_chans)
          -> rnn: n_layers BiLSTM (hidden_dim per dir)      -> (batch, n_times, 2 * hidden_dim)
          -> masked mean over time (dim=1)                  -> (batch, 2 * hidden_dim)
          -> fc -> act -> dropout -> bn -> L2 normalize     -> features: (batch, embed_dim)
          -> final_layer (Linear)                           -> (batch, n_outputs)

    Here ``batch`` is the batch size, ``n_chans`` is the number of electrodes
    (or concatenated band-electrode features), ``n_times`` is the sequence
    length in samples, ``hidden_dim`` is the per-direction LSTM width, and
    ``embed_dim`` is the target semantic embedding dimension.

    .. rubric:: Macro Components

    - ``Neuro2Semantic.rnn`` **(Stacked Bidirectional LSTM)**

      - *Operations:* ``n_layers``-layer bidirectional :class:`torch.nn.LSTM`
        with ``batch_first=True`` mapping ``n_chans`` to ``2 * hidden_dim`` at
        each time step, followed by uniform or masked temporal mean pooling:

        .. math::

           \bar{h}_b = \frac{\sum_{t=1}^{T} m_{b,t}\, h_{b,t}}
                            {\max\left(\sum_{t=1}^{T} m_{b,t},\, \varepsilon\right)}

        where :math:`h_{b,t} \in \mathbb{R}^{2 H}` is the bidirectional LSTM
        output and :math:`m_{b,t}` is the optional time mask (all ones when
        ``mask=None``).
      - *Role:* Captures bidirectional temporal dynamics across variable-length
        word, n-gram, or sentence iEEG segments without fixing ``n_times``.

    - ``Neuro2Semantic.fc``, ``Neuro2Semantic.act``, ``Neuro2Semantic.dropout``,
      and ``Neuro2Semantic.bn`` **(Semantic Space Projector)**

      - *Operations:* Linear projection from ``2 * hidden_dim`` to
        ``embed_dim``, optional non-linearity ``act`` (:class:`torch.nn.Identity`
        by default for exact parity with the paper's ``NeuralEncoder``),
        dropout with rate ``drop_prob``, 1-D batch normalization over
        ``embed_dim``, and unit-norm L2 projection:

        .. math::

           z_b = \frac{\tilde{z}_b}{\max\left(\lVert \tilde{z}_b \rVert_2,\, \varepsilon\right)}

      - *Role:* Maps pooled neural representations onto the unit hypersphere
        for contrastive/triplet alignment against frozen sentence embeddings
        (e.g., 1536-D ``text-embedding-ada-002`` or 768-D ``gtr-t5-base``).
        Returned as ``"features"`` when ``return_features=True``.

    - ``Neuro2Semantic.final_layer`` **(Linear Readout Head)**

      - *Operations:* :class:`torch.nn.Linear` from ``embed_dim`` to
        ``n_outputs``.
      - *Role:* Enables both continuous semantic embedding regression
        (via :class:`~braindecode.EEGRegressor`) and discrete classification
        (via :class:`~braindecode.EEGClassifier`), and supports
        :meth:`reset_head`.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal:** Variable-length sequences (``_time_axis = "free"``) are
      processed recurrently in forward and backward directions by the BiLSTM
      and aggregated via (masked) temporal mean pooling.
    - **Spatial:** All ``n_chans`` electrodes are linearly mixed at every time
      step by the first LSTM input-to-hidden weights (fixed montage size
      ``_channel_axis = "fixed"``).
    - **Spectral:** No explicit spectral transform is applied inside the
      network; in [shams2025neuro2semantic]_, inputs are preprocessed high-gamma
      (or multi-band concatenated) iEEG envelopes.

    .. rubric:: Additional Mechanisms

    - **Optional variable-length mask:** Passing ``mask`` of shape
      ``(batch, n_times)`` (positive/True on valid samples, zero/False on
      padded tail samples) reproduces the masked mean pooling of the reference
      ``NeuralEncoder``; when ``mask=None``, all time steps receive equal weight.
    - **Batch-size-1 BatchNorm handling:** The reference ``NeuralEncoder``
      skips ``BatchNorm1d`` whenever ``batch == 1`` even in eval mode; here
      ``bn`` always runs in eval mode (using learned running statistics so
      single-trial inference matches batched inference) and temporarily uses
      running statistics for ``batch == 1`` in train mode via
      ``_disable_batch_norm_training_if_batch_size_one``. For ``batch > 1``
      with ``activation=nn.Identity``, ``forward(..., return_features=True)``
      matches ``NeuralEncoder`` in float64 to machine precision.
    - **Omitted pipeline components:** Precomputed sentence encoders, CLIP +
      triplet alignment losses, Vec2Text inversion, and pretrained weights are
      not shipped in this class (the authors did not release patient weights).

    Parameters
    ----------
    embed_dim : int, default=1536
        Dimension of the L2-normalized semantic embedding
        (``embedding_dim=1536`` in the reference for ``text-embedding-ada-002``;
        set to ``768`` for ``gtr-t5-base``).
    hidden_dim : int, default=1024
        Hidden size per direction of the bidirectional LSTM
        (``hidden_dim=1024`` in the reference; concatenated width is
        ``2 * hidden_dim``).
    n_layers : int, default=2
        Number of stacked bidirectional LSTM layers (``num_layers=2`` in the
        reference).
    drop_prob : float, default=0.3
        Dropout probability applied after ``fc`` before batch normalization
        (``dropout_rate=0.3`` in the reference).
    activation : type[nn.Module], default=nn.Identity
        Activation class applied between ``fc`` and ``dropout``. Defaults to
        :class:`torch.nn.Identity` to match the reference ``NeuralEncoder``
        without an extra non-linearity.
    bn_eps : float, default=1e-5
        Numerical stability epsilon for :class:`torch.nn.BatchNorm1d`.
    bn_momentum : float, default=0.1
        Running-statistics momentum for :class:`torch.nn.BatchNorm1d`.
    norm_eps : float, default=1e-12
        Numerical stability floor for L2 normalization and masked-mean
        denominator clamping.

    References
    ----------
    .. [shams2025neuro2semantic] Shams, S., Antonello, R., Mischler, G.,
       Bickel, S., Mehta, A., & Mesgarani, N. (2025). Neuro2Semantic: A
       Transfer Learning Framework for Semantic Reconstruction of Continuous
       Language from Human Intracranial EEG. In Proc. Interspeech 2025,
       1488-1492. https://doi.org/10.21437/Interspeech.2025-1010
       (arXiv:2506.00381).
    """

    _time_axis = "free"
    _channel_axis = "fixed"

    def __init__(
        self,
        # braindecode parameters
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        # model-specific parameters
        embed_dim: PositiveInt = 1536,
        hidden_dim: PositiveInt = 1024,
        n_layers: PositiveInt = 2,
        drop_prob: Probability = 0.3,
        activation: type[nn.Module] = nn.Identity,
        bn_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-5,
        bn_momentum: Probability = 0.1,
        norm_eps: Annotated[PositiveFloat, Field(allow_inf_nan=False)] = 1e-12,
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

        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module subclass, got {activation!r}."
            )

        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.drop_prob = float(drop_prob)
        self.activation = activation
        self.bn_eps = float(bn_eps)
        self.bn_momentum = float(bn_momentum)
        self.norm_eps = float(norm_eps)

        self.rnn = nn.LSTM(
            input_size=self.n_chans,
            hidden_size=self.hidden_dim,
            num_layers=self.n_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(self.hidden_dim * 2, self.embed_dim)
        self.act = self.activation()
        self.dropout = nn.Dropout(self.drop_prob)
        self.bn = nn.BatchNorm1d(
            self.embed_dim,
            eps=self.bn_eps,
            momentum=self.bn_momentum,
        )
        self.final_layer = nn.Linear(self.embed_dim, self.n_outputs)

        self._min_n_times = 1
        self._init_parameters()

    @torch.no_grad()
    def _init_parameters(self) -> None:
        """Reset all submodule parameters to their PyTorch defaults."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()

    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Encode intracranial EEG segments into semantic embeddings or outputs.

        Parameters
        ----------
        x : torch.Tensor
            Input iEEG tensor of shape ``(batch, n_chans, n_times)``.
        return_features : bool, default=False
            When ``True``, return ``{"features": embedding, "cls_token": None}``
            containing the unit-L2-normalized semantic embedding of shape
            ``(batch, embed_dim)``.
        mask : torch.Tensor or None, default=None
            Optional temporal validity mask of shape ``(batch, n_times)`` with
            positive/``True`` values on valid time steps and ``0``/``False`` on
            padded steps. When ``None``, all time steps are averaged equally.

        Returns
        -------
        torch.Tensor or dict[str, torch.Tensor | None]
            Readout tensor of shape ``(batch, n_outputs)``, or the semantic
            feature dictionary when ``return_features=True``.
        """
        if x.ndim != 3:
            raise ValueError(
                "Neuro2Semantic expects 3-D input (batch, n_chans, n_times)."
            )
        check_n_chans(x, self.n_chans, "Neuro2Semantic")

        # Transpose to sequence-first layout: (batch, n_times, n_chans)
        seq = x.transpose(1, 2)
        # Stacked bidirectional LSTM encoding: (batch, n_times, 2 * hidden_dim)
        rnn_out, _ = self.rnn(seq)

        # Temporal mean pooling over valid steps: (batch, 2 * hidden_dim)
        if mask is not None:
            if (
                mask.ndim != 2
                or mask.shape[0] != x.shape[0]
                or mask.shape[1] != x.shape[2]
            ):
                raise ValueError("mask must have shape (batch, n_times) matching x.")
            mask_weights = mask.to(device=rnn_out.device, dtype=rnn_out.dtype)
            # Zero padded positions and normalize by valid step count: (batch, 2 * hidden_dim)
            masked_sum = (rnn_out * mask_weights.unsqueeze(-1)).sum(dim=1)
            mask_sum = mask_weights.sum(dim=1, keepdim=True).clamp_min(self.norm_eps)
            pooled = masked_sum / mask_sum
        else:
            pooled = rnn_out.mean(dim=1)

        # Linear projection and optional activation: (batch, embed_dim)
        embedding = self.act(self.fc(pooled))
        # Dropout and feature-wise batch normalization: (batch, embed_dim)
        embedding = self.bn(self.dropout(embedding))
        # Unit-sphere L2 normalization: (batch, embed_dim)
        embedding = torch.nn.functional.normalize(
            embedding, p=2.0, dim=-1, eps=self.norm_eps
        )

        if return_features:
            out: dict[str, torch.Tensor | None] = {
                "features": embedding,
                "cls_token": None,
            }
            return out
        # Linear classification or regression head: (batch, n_outputs)
        return self.final_layer(embedding)
