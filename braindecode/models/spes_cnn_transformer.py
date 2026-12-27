# License: MIT (see NOTICE.txt)
# Adapted from Brandon Moretti's PyHealth SPESCNNTransformer, copyright 2025 SunLab.
"""Classify an electrode from a set of evoked responses."""

from __future__ import annotations

import math

import torch
from torch import nn

from braindecode.functional import check_ch_mask, pack_channels, unpack_channels
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import _disable_batch_norm_training_if_batch_size_one


class SPESCNNTransformer(EEGModuleMixin, nn.Module, license="mit"):
    r"""SPESCNNTransformer from Norris et al. (2024) [norris2024]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer`

    .. versionadded:: 2.2.0

    Estimate whether an electrode belongs to the seizure onset zone from
    single-pulse electrical stimulation (SPES) responses. One example represents
    one electrode. Rows can be its responses to stimulation at different sites
    (convergent) or responses at other sites when stimulating it (divergent).
    The PyHealth implementation [spespyhealth]_ uses a single binary logit
    (``n_outputs=1``). Apply the loss and any class weighting outside the model.

    .. rubric:: Architecture Overview

    For B electrodes, C response slots per electrode, T samples, N valid
    responses in the batch and embedding width E, the default branches give::

        Averaged responses                 (B, C, T)
        Pack valid responses               (N, 1, T)
        Three temporal branches, each      (N, 32, ceil(T / 32))
        Time average and concatenate       (N, 96)
        Project and restore slots          (B, C, E)
        Prepend CLS and attend             (B, C + 1, E)
        Classify CLS                       (B, n_outputs)

    .. rubric:: Macro Components

    - ``SPESCNNTransformer.branches``. **Operations.** Strided convolution,
      then projected residual convolutions and temporal averaging.
      **Role.** Summarize each waveform at multiple scales.
    - ``SPESCNNTransformer.proj``. **Operations.** Linearly mix the pooled
      scales. **Role.** Produce one token per response.
    - ``SPESCNNTransformer.transformer``. **Operations.** Pre-norm self-attention
      and GELU feed-forward layers. **Role.** Pool evidence across sites
      into a learned classification token (CLS).
    - ``SPESCNNTransformer.pre_classifier`` and ``final_layer``. **Operations.**
      Linear projection, activation, dropout and linear readout.
      **Role.** Map the CLS representation to logits.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - Temporal. Average repeated trials for each stimulation pair. PyHealth
      uses 9 ms to 1 s after stimulation at 2048 Hz. Standardize with training
      patient statistics. Keep the same sampling rate at inference.
    - Spatial. No positional embeddings. Reordering responses and their mask
      together preserves predictions in evaluation mode.
    - Spectral. The branches learn temporal filters directly on waveforms.

    .. rubric:: Additional Mechanisms

    Masked responses bypass the CNN, including its batch normalization.
    To reproduce PyHealth's training augmentation, set ``noise_std=0.1`` and
    ``max_channel_dropout=0.5``. Both are opt-in so a training pipeline can
    supply its own augmentation. When only one response remains and it
    reduces to one time point, the CNN uses running batch statistics.

    Parameters
    ----------
    kernel_sizes : tuple of int, default=(7, 15, 31)
        Odd temporal kernel sizes in samples, one per branch.
    widths : tuple of int, default=(8, 16, 32, 32)
        Stem and stage widths. PyHealth scales ``base_channels`` by 1, 2, 4, 4.
    strides : tuple of int, default=(4, 2, 2, 2)
        Temporal stride at each width.
    embedding_dim : int, default=16
        Response and CLS token width, at least two for layer normalization.
    num_layers : int, default=2
        Transformer depth.
    num_heads : int or None, default=None
        Attention heads. Defaults to ``max(1, embedding_dim // 8)``.
    dim_feedforward : int or None, default=None
        Transformer hidden width. Defaults to four times the embedding width.
    activation : type of nn.Module, default=nn.ELU
        Activation in the convolutions and classifier.
    drop_prob : float, default=0.46
        Transformer and classifier dropout (PyHealth ``dropout``).
    cls_std : float, default=0.02
        Initial standard deviation of CLS.
    noise_std : float, default=0.0
        Standard deviation of additive Gaussian noise during training.
    max_channel_dropout : float, default=0.0
        Upper bound of a uniformly sampled per-example probability of
        dropping each response during training. If all are dropped, the
        first valid response is retained.

    References
    ----------
    .. [norris2024] Norris, J. et al. (2024). Localising the seizure onset
       zone from single-pulse electrical stimulation responses with a CNN
       transformer. PMLR 252. https://proceedings.mlr.press/v252/norris24a.html
    .. [spespyhealth] Moretti, B. PyHealth.
       `SPESCNNTransformer <https://github.com/sunlabuiuc/PyHealth/blob/e8b572a013e1dd6f54e8b1d8ac85655d9761bff6/pyhealth/models/spes_cnn_transformer.py>`__.
    """

    _time_axis = "free"
    _channel_axis = "free"

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        kernel_sizes: tuple[int, ...] = (7, 15, 31),
        widths: tuple[int, ...] = (8, 16, 32, 32),
        strides: tuple[int, ...] = (4, 2, 2, 2),
        embedding_dim: int = 16,
        num_layers: int = 2,
        num_heads: int | None = None,
        dim_feedforward: int | None = None,
        activation: type[nn.Module] = nn.ELU,
        drop_prob: float = 0.46,
        cls_std: float = 0.02,
        noise_std: float = 0.0,
        max_channel_dropout: float = 0.0,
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
        if num_heads is None:
            num_heads = max(1, embedding_dim // 8)
        if dim_feedforward is None:
            dim_feedforward = 4 * embedding_dim
        for name, sizes in (
            ("n_outputs", (self.n_outputs,)),
            ("kernel_sizes", kernel_sizes),
            ("widths", widths),
            ("strides", strides),
            ("embedding_dim", (embedding_dim,)),
            ("num_layers", (num_layers,)),
            ("num_heads", (num_heads,)),
            ("dim_feedforward", (dim_feedforward,)),
        ):
            if not sizes or any(type(v) is not int or v < 1 for v in sizes):
                raise ValueError(f"{name} requires positive integers, got {sizes}.")
        if len(widths) != len(strides):
            raise ValueError(
                f"widths and strides must match in length, got {widths}, {strides}."
            )
        if any(k % 2 == 0 for k in kernel_sizes):
            raise ValueError(f"kernel_sizes must be odd, got {kernel_sizes}.")
        if embedding_dim == 1:
            raise ValueError("embedding_dim must be at least 2 for LayerNorm.")
        if embedding_dim % num_heads:
            raise ValueError(
                f"num_heads={num_heads} must divide embedding_dim={embedding_dim}."
            )
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )
        for name, p in (
            ("drop_prob", drop_prob),
            ("max_channel_dropout", max_channel_dropout),
        ):
            if not 0 <= p < 1:
                raise ValueError(f"{name} must be in [0, 1), got {p}.")
        if not math.isfinite(cls_std) or cls_std <= 0:
            raise ValueError(f"cls_std must be finite and positive, got {cls_std}.")
        if not math.isfinite(noise_std) or noise_std < 0:
            raise ValueError(
                f"noise_std must be finite and nonnegative, got {noise_std}."
            )

        self._min_n_times = (
            1  # Symmetric padding keeps one sample through every stride.
        )
        self._check_declared_n_times()
        self._downsample = math.prod(strides)
        self.noise_std = float(noise_std)
        self.max_channel_dropout = float(max_channel_dropout)
        self.branches = nn.ModuleList()
        for k in kernel_sizes:
            # Symmetric padding k // 2 leaves ceil(T / stride) samples.
            self.branches.append(
                nn.Sequential(
                    nn.Conv1d(1, widths[0], k, strides[0], k // 2, bias=False),
                    nn.BatchNorm1d(widths[0]),
                    activation(),
                    *(
                        _ResponseStage(a, b, k, s, activation)
                        for a, b, s in zip(widths, widths[1:], strides[1:])
                    ),
                )
            )
        self.proj = nn.Linear(len(kernel_sizes) * widths[-1], embedding_dim)
        self.cls_std = cls_std
        self.cls_token = nn.Parameter(torch.empty(1, 1, embedding_dim))
        self._init_parameters()
        layer = nn.TransformerEncoderLayer(
            embedding_dim,
            num_heads,
            dim_feedforward,
            drop_prob,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers,
            norm=nn.LayerNorm(embedding_dim),
            enable_nested_tensor=False,
        )
        self.pre_classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim), activation(), nn.Dropout(drop_prob)
        )
        self.final_layer = nn.Linear(embedding_dim, self.n_outputs)

    def _init_parameters(self) -> None:
        nn.init.normal_(self.cls_token, std=self.cls_std)

    def _pool_responses(self, x: torch.Tensor) -> torch.Tensor:
        # Concatenate time averages across scales (N, scales * last width).
        return torch.cat([branch(x).mean(-1) for branch in self.branches], dim=1)

    @_disable_batch_norm_training_if_batch_size_one
    def _single_response(self, x: torch.Tensor) -> torch.Tensor:
        return self._pool_responses(x)

    def forward(
        self, x: torch.Tensor, ch_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Classify one set of evoked responses per example.

        Parameters
        ----------
        x : torch.Tensor
            Averaged responses (batch, responses, time).
        ch_mask : torch.Tensor or None
            Boolean mask (batch, responses), True for real responses.
            Each example must contain at least one real response.

        Returns
        -------
        torch.Tensor
            Unnormalized logits (batch, n_outputs).
        """
        # Mark valid response slots (B, C), or None for dense input.
        n_chans = x.size(1)
        mask = check_ch_mask(ch_mask, x)
        if self.training and self.noise_std > 0:
            # Perturb standardized waveforms (B, C, T).
            x = x + self.noise_std * torch.randn_like(x)
        if self.training and self.max_channel_dropout > 0:
            # Sample a response dropout probability per electrode (B, 1).
            rate = torch.rand(x.size(0), 1, device=x.device) * self.max_channel_dropout
            # Consider only genuine responses (B, C).
            valid = (
                torch.ones_like(x[:, :, 0], dtype=torch.bool) if mask is None else mask
            )
            # Draw independent keep decisions (B, C).
            keep = valid & (torch.rand(valid.shape, device=x.device) >= rate)
            # Restore the first real response in empty rows (B, C).
            mask = torch.where(
                keep.any(1, keepdim=True), keep, valid & (valid.cumsum(1) == 1)
            )
        # Exclude padding before temporal convolutions (N, 1, T).
        x = pack_channels(x, mask).unsqueeze(1)
        if self.training and x.size(0) == 1 and x.size(-1) <= self._downsample:
            x = self._single_response(x)
        else:
            x = self._pool_responses(x)
        # Project each response and restore padding (B, C, E).
        tokens = unpack_channels(self.proj(x), mask, n_chans)
        # Prepend the summary token (B, C+1, E).
        x = torch.cat([self.cls_token.expand(tokens.size(0), -1, -1), tokens], dim=1)
        # Always include CLS in the attention context (B, C+1).
        ignore = None if mask is None else nn.functional.pad(~mask, (1, 0), value=0.0)
        # Read out the contextualized summary (B, E).
        x = self.transformer(x, src_key_padding_mask=ignore)[:, 0]
        # Classify each electrode (B, n_outputs).
        return self.final_layer(self.pre_classifier(x))


class _ResponseStage(nn.Module):
    """Map (N, A, T) to (N, B, ceil(T / stride)) with two convolutions.

    The shortcut projects and downsamples, unlike the identity in Residual.
    """

    def __init__(
        self, a: int, b: int, k: int, stride: int, activation: type[nn.Module]
    ):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(a, b, k, stride, k // 2, bias=False),
            nn.BatchNorm1d(b),
            activation(),
            nn.Conv1d(b, b, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(b),
        )
        self.shortcut = (
            nn.Identity()
            if stride == 1 and a == b
            else nn.Sequential(
                nn.Conv1d(a, b, 1, stride, bias=False), nn.BatchNorm1d(b)
            )
        )
        self.activation = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Combine both paths at the reduced resolution (N, B, ceil(T / stride)).
        return self.activation(self.main(x) + self.shortcut(x))
