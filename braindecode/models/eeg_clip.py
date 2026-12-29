# Authors: lindicaphxag-tech
#
# License: BSD-3-Clause

"""Contrastive EEG-text representation learning.

Optional external text-encoder integration
------------------------------------------
This module does not itself distribute pretrained EEGCLIP weights.
For paired text descriptions, users may supply their own external
language encoder without making Transformers a Braindecode dependency::

    from transformers import AutoModel, AutoTokenizer
    from braindecode.models import EEGCLIP

    tokenizer = AutoTokenizer.from_pretrained("medicalai/ClinicalBERT")
    text_encoder = AutoModel.from_pretrained("medicalai/ClinicalBERT")
    model = EEGCLIP(
        n_chans=21,
        n_times=1000,
        n_outputs=64,
        text_encoder=text_encoder,
        text_embedding_dim=text_encoder.config.hidden_size,
    )
    tokens = tokenizer(reports, padding=True, return_tensors="pt")
    output = model.forward_paired(
        eeg_batch,
        tokens["input_ids"],
        attention_mask=tokens["attention_mask"],
    )
    loss = model.contrastive_loss(
        output["eeg_embeds"], output["text_embeds"]
    )
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.distributed as dist
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt
from torch import nn
from torch.nn import functional as F

from braindecode.models.base import EEGModuleMixin, deprecated_forward_kwargs
from braindecode.models.deep4 import Deep4Net
from braindecode.models.util import (
    Probability,
    _disable_batch_norm_training_if_batch_size_one,
)


class EEGCLIP(EEGModuleMixin, nn.Module, license="bsd-3-clause"):
    r"""Dual encoder for contrastive alignment of EEG and text [eegclip]_.

    :bdg-danger:`Foundation Model` :bdg-success:`Convolution`

    .. figure:: https://www.frontiersin.org/files/Articles/1625731/frobt-12-1625731-HTML/image_m/frobt-12-1625731-g001.jpg
        :align: center
        :alt: EEG-CLIP overview (N'dir et al., 2025, Fig. 1).

    EEG-CLIP learns a shared embedding space for paired EEG recordings and
    clinical text reports with a symmetric contrastive objective. The default
    EEG encoder is a dense-prediction :class:`~braindecode.models.Deep4Net`
    whose 128 log-softmax outputs per time step are projected and averaged
    over time, as in the authors' code. The text encoder is any
    :class:`torch.nn.Module` (e.g. a Hugging Face ClinicalBERT, kept as an
    optional user dependency); with ``text_encoder=None`` the text inputs are
    precomputed features.

    ``forward(X)`` returns the projected EEG embeddings only, so the model
    keeps braindecode's Tensor-valued contract. Train with
    :meth:`forward_paired` and :meth:`contrastive_loss`; score zero-shot with
    :meth:`compute_logits` against embedded candidate descriptions.

    Parameters
    ----------
    text_encoder : torch.nn.Module | None
        Text encoder called as ``text_encoder(text_inputs, **kwargs)``. It
        returns a tensor, or a tuple / Hugging Face output whose first element
        is the tensor. ``None`` treats ``text_inputs`` as precomputed features.
    text_embedding_dim : int
        Dimension of the pooled text features.
    eeg_encoder : torch.nn.Module | None
        EEG encoder returning ``(batch, features)`` or
        ``(batch, features, time)``. ``None`` builds the default Deep4Net.
    eeg_embedding_dim : int
        Feature dimension of the EEG encoder output.
    text_pooling : {"cls", "mean"}
        Pooling of token-sequence text outputs: first token, or the mean over
        tokens (masked when ``attention_mask`` is given).
    projection_layers : int
        Linear layers in each projection head; 3 as in the paper.
    activation : type[nn.Module]
        Activation of the non-final projection blocks.
    drop_prob : float
        Dropout probability of the non-final projection blocks.
    initial_temperature : float
        The logit scale starts at ``log(1 / initial_temperature)`` and, as in
        the authors' code, multiplies the similarities without ``exp``.
    channel_strategy : str
        How another montage reaches the encoder; see
        :class:`~braindecode.models.base.EEGModuleMixin`.
    channel_strategy_kwargs : dict or None
        Options of ``channel_strategy``.

    Notes
    -----
    ``n_outputs`` is the shared embedding dimension, not a number of classes.
    The released ``modelsexample.ckpt`` predates the authors' current
    projection head and is not loadable. Models with a custom ``eeg_encoder``
    or ``text_encoder`` cannot be rebuilt from a config, so :meth:`get_config`
    and ``save_pretrained`` raise for them; save their ``state_dict``.

    The authors' repository has no license file; this implementation follows
    braindecode's BSD-3-Clause license, and its projection head mirrors the
    authors' five-line ``ProjectionHead``.

    Examples
    --------
    Train on paired EEG windows and precomputed text features::

        import torch
        from braindecode.models import EEGCLIP

        model = EEGCLIP(
            n_chans=21, n_times=1000, n_outputs=64, text_embedding_dim=768
        )
        eeg_windows = torch.randn(2, 21, 1000)
        text_features = torch.randn(2, 768)
        paired = model.forward_paired(eeg_windows, text_features)
        loss = model.contrastive_loss(
            paired["eeg_embeds"], paired["text_embeds"]
        )

    References
    ----------
    .. [eegclip] N'dir, T. C., Schirrmeister, R. T., & Ball, T. (2025).
       EEG-CLIP: Learning EEG representations from natural language descriptions.
       Frontiers in Robotics and AI, 12, 1625731.
       https://doi.org/10.3389/frobt.2025.1625731

    .. versionadded:: 2.0
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: eeg_encoder.conv_time_spat.conv_spat.weight

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        n_times: int | None = None,
        text_encoder: nn.Module | None = None,
        text_embedding_dim: PositiveInt = 768,
        eeg_encoder: nn.Module | None = None,
        eeg_embedding_dim: PositiveInt = 128,
        text_pooling: Literal["cls", "mean"] = "cls",
        projection_layers: NonNegativeInt = 3,
        activation: type[nn.Module] = nn.ReLU,
        drop_prob: Probability = 0.1,
        initial_temperature: PositiveFloat = 0.07,
        chs_info: list[dict] | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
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
        self.text_pooling = text_pooling
        self.text_embedding_dim = text_embedding_dim
        self.eeg_embedding_dim = eeg_embedding_dim
        self.projection_layers = projection_layers
        self.activation = activation
        self.drop_prob = drop_prob
        self._custom_encoders = eeg_encoder is not None or text_encoder is not None

        if eeg_encoder is None:
            eeg_encoder = Deep4Net(
                n_chans=self.n_chans,
                n_times=self.n_times,
                n_outputs=eeg_embedding_dim,
                final_conv_length=2,
                stride_before_pool=True,
            )
            eeg_encoder.to_dense_prediction_model()
            # The authors' Deep4Net (braindecode <= 0.8) ends with a
            # log-softmax over its outputs; their projection sees log-probs.
            eeg_encoder.final_layer.add_module("log_softmax", nn.LogSoftmax(dim=1))
        self.eeg_encoder = eeg_encoder
        self.text_encoder = text_encoder

        self.text_projection = _projection_head(
            text_embedding_dim, self.n_outputs, projection_layers, activation, drop_prob
        )
        # EEG projection, named final_layer for braindecode's head conventions.
        self.final_layer = _projection_head(
            eeg_embedding_dim, self.n_outputs, projection_layers, activation, drop_prob
        )
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / initial_temperature))
        )
        self.initial_temperature = initial_temperature
        if isinstance(self.eeg_encoder, Deep4Net):
            rf = 1
            for m in self.eeg_encoder.modules():
                if isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
                    k = (
                        m.kernel_size[0]
                        if isinstance(m.kernel_size, tuple)
                        else m.kernel_size
                    )
                    d = (
                        m.dilation[0]
                        if isinstance(getattr(m, "dilation", 1), tuple)
                        else getattr(m, "dilation", 1)
                    )
                    rf += int(k - 1) * int(d)
            self._min_n_times = rf
        else:
            enc_min = getattr(self.eeg_encoder, "_min_n_times", 1)
            self._min_n_times = enc_min if isinstance(enc_min, int) else 1

    def _init_parameters(self) -> None:
        """Model-specific initialization (see ``reset_parameters``)."""
        nn.init.constant_(self.logit_scale, math.log(1.0 / self.initial_temperature))

    def _accepts_any_n_chans(self, args: tuple, kwargs: dict) -> bool:
        return super()._accepts_any_n_chans(args, kwargs) or not isinstance(
            self.eeg_encoder, Deep4Net
        )

    @deprecated_forward_kwargs(X="x")
    @_disable_batch_norm_training_if_batch_size_one
    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Return projected EEG embeddings, shape ``(batch, n_outputs)``."""
        features = self.eeg_encoder(x)
        if features.ndim == 2:
            features = features.unsqueeze(-1)
        if not torch.jit.is_scripting() and return_features:
            return {"features": features.transpose(1, 2), "cls_token": None}
        batch_size = features.shape[0]
        # Project every dense prediction, then average over time.
        per_step = features.transpose(1, 2).reshape(-1, features.shape[1])
        projected = self.final_layer(per_step)
        return projected.reshape(
            batch_size, features.shape[-1], projected.shape[-1]
        ).mean(dim=1)

    @_disable_batch_norm_training_if_batch_size_one
    def encode_text(
        self,
        text_inputs: torch.Tensor | dict[str, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        **text_kwargs: Any,
    ) -> torch.Tensor:
        """Encode text tokens or features as shared-space projection vectors."""
        features = text_inputs
        if self.text_encoder is not None:
            if attention_mask is not None:
                text_kwargs["attention_mask"] = attention_mask
            features = self.text_encoder(text_inputs, **text_kwargs)
        if not isinstance(features, torch.Tensor):
            features = features[0]  # tuple or Hugging Face last_hidden_state
        if features.ndim == 3:
            if self.text_pooling == "cls":
                features = features[:, 0]
            elif attention_mask is None:
                features = features.mean(dim=1)
            else:
                mask = attention_mask.to(features.dtype).unsqueeze(-1)
                features = (features * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.text_projection(features)

    def compute_logits(
        self, eeg_embeds: torch.Tensor, text_embeds: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return EEG-to-text and text-to-EEG similarity logits.

        As in the authors' ``ClipLoss``, embeddings are not L2-normalized and
        the raw ``logit_scale`` multiplies the dot products.
        """
        logits_per_eeg = self.logit_scale * eeg_embeds @ text_embeds.T
        return logits_per_eeg, logits_per_eeg.T

    def contrastive_loss(
        self,
        eeg_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
        *,
        distributed: bool = False,
        group: torch.distributed.ProcessGroup | None = None,
    ) -> torch.Tensor:
        """Symmetric cross-entropy over a batch of paired EEG/text embeddings.

        With ``distributed=True`` in an initialized process group, the pairs of
        every rank of ``group`` serve as negatives (ranks may hold different
        batch sizes), and all its ranks must call this method. Each rank's loss
        is scaled so that DDP's gradient mean gives the gradient of the loss on
        the concatenated batch, which equals the mean of the ranks' losses.
        """
        if not (
            distributed
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(group) > 1
        ):
            logits_per_eeg, logits_per_text = self.compute_logits(
                eeg_embeds, text_embeds
            )
            labels = torch.arange(eeg_embeds.shape[0], device=eeg_embeds.device)
            return (
                F.cross_entropy(logits_per_eeg, labels)
                + F.cross_entropy(logits_per_text, labels)
            ) / 2

        from torch.distributed.nn.functional import all_gather

        world_size, rank = dist.get_world_size(group), dist.get_rank(group)
        # Preflight all ranks with ONE collective before any autograd gather.
        # A rank-local early error would leave peers blocked in collectives.
        # Derive both EEG and text row counts, not just EEG row counts.
        local_rows = torch.tensor(
            [eeg_embeds.shape[0], text_embeds.shape[0]],
            device=eeg_embeds.device,
        )
        per_rank_rows = [torch.zeros_like(local_rows) for _ in range(world_size)]
        dist.all_gather(per_rank_rows, local_rows, group=group)
        if any(int(rows[0]) != int(rows[1]) for rows in per_rank_rows):
            raise ValueError(
                "Distributed EEGCLIP requires equal EEG/text paired rows on every rank."
            )
        sizes = [int(rows[0]) for rows in per_rank_rows]
        if sum(sizes) == 0:
            raise ValueError(
                "Distributed EEGCLIP needs at least one paired sample "
                "globally; every rank is empty."
            )

        def gather(x):  # autograd all_gather needs equal shapes: pad, then trim
            x = F.pad(x, (0, 0, 0, max(sizes) - sizes[rank]))
            return torch.cat([p[:n] for p, n in zip(all_gather(x, group=group), sizes)])

        labels = torch.arange(sizes[rank], device=eeg_embeds.device) + sum(sizes[:rank])
        loss = F.cross_entropy(
            self.logit_scale * eeg_embeds @ gather(text_embeds).T,
            labels,
            reduction="sum",
        ) + F.cross_entropy(
            self.logit_scale * text_embeds @ gather(eeg_embeds).T,
            labels,
            reduction="sum",
        )
        return loss * (world_size / (2 * sum(sizes)))

    def forward_paired(
        self,
        X: torch.Tensor,
        text_inputs: torch.Tensor | dict[str, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        **text_kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Return paired EEG/text embeddings and bidirectional similarity logits."""
        eeg_embeds = self(X)
        text_embeds = self.encode_text(
            text_inputs, attention_mask=attention_mask, **text_kwargs
        )
        logits_per_eeg, logits_per_text = self.compute_logits(eeg_embeds, text_embeds)
        return {
            "eeg_embeds": eeg_embeds,
            "text_embeds": text_embeds,
            "logits_per_eeg": logits_per_eeg,
            "logits_per_text": logits_per_text,
        }

    def reset_head(self, n_outputs: int) -> None:
        """Rebuild both projection heads for a new shared embedding dimension."""
        self._set_n_outputs(n_outputs)
        for name, in_dim in (
            ("text_projection", self.text_embedding_dim),
            ("final_layer", self.eeg_embedding_dim),
        ):
            old_head = getattr(self, name)
            new_head = _projection_head(
                in_dim,
                n_outputs,
                self.projection_layers,
                self.activation,
                self.drop_prob,
            )
            new_head.to(next(old_head.parameters())).train(old_head.training)
            setattr(self, name, new_head)

    def get_config(self) -> dict[str, Any]:
        """Return the config; custom encoders cannot be rebuilt from one."""
        if self._custom_encoders:
            raise ValueError(
                "EEGCLIP cannot serialize custom encoder architectures; build "
                "the encoders yourself and save the model state_dict."
            )
        return super().get_config()

    def _save_pretrained(self, save_directory):
        self.get_config()  # raises for custom encoders
        return super()._save_pretrained(save_directory)


def _projection_head(in_dim, out_dim, n_layers, activation, drop_prob):
    """Authors' ``ProjectionHead``: (Linear, BatchNorm, act, Dropout) blocks, then Linear.

    ``braindecode.modules.MLP`` uses LayerNorm/GELU, not BatchNorm, so it does not fit.
    """
    layers = []
    for _ in range(n_layers - 1):
        layers += [
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            activation(),
            nn.Dropout(drop_prob),
        ]
        in_dim = out_dim
    layers.append(nn.Linear(in_dim, out_dim))
    return nn.Sequential(*layers)
