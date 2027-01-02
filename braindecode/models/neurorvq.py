# Authors: Konstantinos Barmpas et al. (original implementation)
#          Braindecode contributors (adaptation)
#
# License: CC BY-NC 4.0
"""NeuroRVQ EEG foundation model."""

from __future__ import annotations

import math
import warnings
from functools import partial
from typing import Annotated, Callable, Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor, nn

from braindecode.functional import init_weights_, patch_count, spectral_input
from braindecode.functional.functions import _is_onnx_export
from braindecode.functional.patches import _check_on_non_divisible
from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    Probability,
    _in_model_resample,
    check_bounds,
    check_divisible,
)
from braindecode.modules import MLP, PatchTokenizer, PreNormBlock, TimmAttention
from braindecode.modules.quantization import _all_reduce_sum, _broadcast_tensors

# Channel order used to train NeuroRVQ-EEG v1. Keep in sync with the released
# inference module: https://github.com/KonstantinosBarmpas/NeuroRVQ
NEURORVQ_CHANNELS = (
    "a1",
    "a2",
    "af3",
    "af4",
    "af7",
    "af8",
    "afz",
    "c1",
    "c2",
    "c3",
    "c4",
    "c5",
    "c6",
    "ccp1",
    "ccp2",
    "ccp3",
    "ccp4",
    "ccp5",
    "ccp6",
    "ccp7",
    "ccp8",
    "cfc1",
    "cfc2",
    "cfc3",
    "cfc4",
    "cfc5",
    "cfc6",
    "cfc7",
    "cfc8",
    "cp1",
    "cp2",
    "cp3",
    "cp4",
    "cp5",
    "cp6",
    "cpz",
    "cz",
    "eog",
    "f1",
    "f10",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "fc1",
    "fc2",
    "fc3",
    "fc4",
    "fc5",
    "fc6",
    "fcz",
    "fp1",
    "fp2",
    "fpz",
    "ft7",
    "ft8",
    "fz",
    "iz",
    "loc",
    "o1",
    "o2",
    "oz",
    "p08",
    "p1",
    "p10",
    "p2",
    "p3",
    "p4",
    "p5",
    "p6",
    "p7",
    "p8",
    "p9",
    "po1",
    "po10",
    "po2",
    "po3",
    "po4",
    "po7",
    "po8",
    "po9",
    "poz",
    "pz",
    "roc",
    "sp1",
    "sp2",
    "t1",
    "t10",
    "t2",
    "t3",
    "t4",
    "t5",
    "t6",
    "t7",
    "t8",
    "t9",
    "tp10",
    "tp7",
    "tp8",
    "tp9",
)

# The four released packages (ntinosbarmpas/NeuroRVQ, NeuroRVQ_{EEG,ECG,EMG,PPG})
# differ only in these values: sampling rate, patch size, temporal-embedding
# length, the two rows of temporal kernel sizes, the fine-tuning head pooling,
# the residual codebooks per scale and the channel list.
_MODALITIES = {
    "eeg": dict(
        sfreq=200,
        patch_size=200,
        max_patches=256,
        kernels=((21, 15, 9, 5), (9, 7, 5, 3)),
        head_pooling="flatten",
        num_quantizers=8,
        channels=NEURORVQ_CHANNELS,
    ),
    "ecg": dict(
        sfreq=200,
        patch_size=40,
        max_patches=600,
        kernels=((21, 15, 9, 5), (9, 7, 5, 3)),
        head_pooling="mean",
        num_quantizers=8,
        channels=tuple("avf avl avr i ii iii v1 v2 v3 v4 v5 v6 vx vy vz".split()),
    ),
    "emg": dict(
        sfreq=1000,
        patch_size=200,
        max_patches=256,
        kernels=((51, 17, 8, 5), (25, 9, 4, 3)),
        head_pooling="mean",
        num_quantizers=16,
        channels=tuple(sorted(f"c{i}" for i in range(1, 17))),
    ),
    "ppg": dict(
        sfreq=100,
        patch_size=80,
        max_patches=12,
        kernels=((41, 31, 17, 9), (17, 13, 9, 5)),
        head_pooling="mean",
        num_quantizers=8,
        channels=("ppg_c1",),
    ),
}


def _input_sfreq(model) -> float | None:
    """The input's sampling rate, given or inferred from the window length."""
    if model._sfreq is None and model._input_window_seconds is not None:
        sfreq = model.n_times / model._input_window_seconds
        # The division is inexact (220 / 1.1 gives 199.99999999999997): snap to the
        # integer rate within the 1e-6 Hz tolerance of warn_if_sfreq_differs.
        return float(round(sfreq)) if abs(sfreq - round(sfreq)) <= 1e-6 else sfreq
    return model._sfreq


def _modality(model, modality: str, resample: bool = False) -> dict:
    """Return the preset of ``modality``; without ``resample`` the input must be
    at the modality's rate."""
    if modality not in _MODALITIES:
        raise ValueError(f"modality must be one of {sorted(_MODALITIES)}.")
    preset = _MODALITIES[modality]
    model_sfreq = _input_sfreq(model)
    if not resample and model_sfreq is not None and model_sfreq != preset["sfreq"]:
        raise ValueError(
            f"NeuroRVQ-{modality.upper()} was trained at {preset['sfreq']} Hz; "
            "resample before calling the model."
        )
    return preset


def _check_channel_strategy(model, modality, channel_strategy, strategy_kwargs):
    """The channel layer maps electrodes: ECG, EMG and PPG channels stay native."""
    if modality in _MODALITIES and modality != "eeg":
        if channel_strategy != "native" or strategy_kwargs:
            raise ValueError(
                f"{type(model).__name__} with modality={modality!r} takes "
                f"{modality.upper()} channels, not electrodes the channel layer "
                f"can map: only channel_strategy='native' is supported."
            )


def _channel_slots(
    model, channel_names, channels: tuple[str, ...], on_missing: str = "error"
):
    """Normalized channel names, their slots in the pretrained ``channels`` and
    the indices of the input channels kept (``None``: all of them)."""
    if channel_names is None and model._chs_info is not None:
        channel_names = [ch["ch_name"] for ch in model._chs_info]
    if channel_names is None:
        # Fallback for training from scratch; pass channel_names or chs_info
        # with pretrained weights so electrodes map to their spatial slots.
        channel_names = channels[: model.n_chans]
    if len(channel_names) != model.n_chans:
        raise ValueError("channel_names must have one entry per input channel.")
    names = tuple(str(name).strip().lower() for name in channel_names)
    if len(set(names)) != len(names):
        raise ValueError("channel_names must be unique.")
    unknown = [name for name in names if name not in channels]
    if not unknown:
        return names, torch.tensor([channels.index(name) for name in names]), None
    if on_missing != "drop" or len(unknown) == len(names):
        raise ValueError(
            f"Unsupported NeuroRVQ channel name(s): {unknown}. Pass "
            'on_missing="drop" to leave them out of the input.'
        )
    warnings.warn(
        f"NeuroRVQ has no pretrained slot for {unknown}; these channels are dropped.",
        UserWarning,
    )
    keep = [i for i, name in enumerate(names) if name in channels]
    names = tuple(names[i] for i in keep)
    slots = torch.tensor([channels.index(name) for name in names])
    return names, slots, torch.tensor(keep)


def _stack_scales(x: Tensor, dropout: bool) -> bool:
    """Whether the four scales run the shared blocks as one batch.

    Yes on accelerators (2-3x faster on Gaudi). Not on CPU, where the 4x taller
    GEMMs are not faster at batch 32 and round differently at small batches,
    nor while dropout draws masks (the per-scale order keeps the RNG stream).
    """
    return x.device.type != "cpu" and not dropout


def _block(
    dim: int,
    num_heads: int,
    mlp_ratio: float,
    qkv_bias: bool,
    qk_norm: Callable[..., nn.Module] | None,
    drop: float,
    attn_drop: float,
    drop_path: float,
    init_values: float,
) -> PreNormBlock:
    """LaBraM's transformer block: pre-norm, BEiT/LaBraM attention, timm MLP, layer scale."""
    return PreNormBlock(
        dim,
        TimmAttention(
            dim,
            num_heads=num_heads,
            qv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=drop,
        ),
        MLP(
            in_features=dim,
            hidden_features=(int(dim * mlp_ratio),),
            out_features=dim,
            drop=drop,
        ),
        drop_path=drop_path,
        layer_scale=init_values if init_values > 0 else None,
    )


class NeuroRVQ(EEGModuleMixin, nn.Module, license="cc-by-nc-4.0"):
    r"""NeuroRVQ foundation model for EEG, ECG and EMG from Barmpas et al. [neurorvq]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: EEG
    :Task: Prediction, Embedding
    :Example: ``NeuroRVQ(n_chans=64, n_outputs=4, n_times=800, sfreq=200)``

    .. figure:: ../_static/model/neurorvq_arch.png
       :align: center
       :alt: NeuroRVQ architecture
       :width: 1000px

       The NeuroRVQ foundation model: multi-scale temporal encoder, Transformer
       encoder and the frozen RVQ codebooks whose tokens it predicts, reproduced
       from [neurorvq]_ (CC BY 4.0).

    The model combines four temporal convolution scales with a shared
    Transformer encoder and learned channel/time embeddings; this class adapts
    the pretrained encoder to Braindecode's window classifier API.

    Inputs are ``(batch, channels, time)``, sampled at the modality's rate
    (EEG 200 Hz, ECG 200 Hz, EMG 1000 Hz, PPG 100 Hz), made of whole patches
    (EEG 200, ECG 40, EMG 200, PPG 80 samples), with channel names from the
    modality's pretrained list. This model does not preprocess signals; the
    authors' EEG example applies a 0.5--45 Hz band-pass, resamples to 200 Hz
    and clips amplitudes to +/-500.

    The upstream implementation [neurorvqcode]_ and checkpoints are licensed
    CC BY-NC 4.0.
    This is a non-commercial research license.

    `License <https://github.com/KonstantinosBarmpas/NeuroRVQ/blob/main/LICENSE>`_

    .. important::
       **Pre-trained Weights Available**

       The released foundation models (`ntinosbarmpas/NeuroRVQ
       <https://huggingface.co/ntinosbarmpas/NeuroRVQ>`_, revision ``d944b87``,
       CC BY-NC 4.0) are hosted as ``braindecode/neurorvq-eeg-pretrained``,
       ``braindecode/neurorvq-ecg-pretrained`` and
       ``braindecode/neurorvq-emg-pretrained``; the tokenizers are in
       ``braindecode/neurorvq-tokenizer-{eeg,ecg,emg,ppg}-pretrained``
       (:class:`NeuroRVQTokenizer`). The classification head is not
       pretrained:

       .. code-block:: python

           from braindecode.models import NeuroRVQ

           model = NeuroRVQ.from_pretrained(
               "braindecode/neurorvq-eeg-pretrained", chs_info=raw.info["chs"], n_outputs=4
           )

    Parameters
    ----------
    n_outputs : int
        Number of task-specific output classes.
    n_chans : int
        Number of channels in each input window.
    chs_info : list of dict or None
        MNE channel metadata. Channel names are used to select the pretrained
        spatial embedding slots when ``channel_names`` is not provided.
    n_times : int
        Number of input time samples. It gives ``n_patches`` patches
        (``ceil(n_times / patch_size)`` by default, see ``on_non_divisible``),
        at most ``max_patches``.
    sfreq : float or None
        Sampling frequency. An integer rate other than the modality's (EEG
        200 Hz) is resampled to it inside the model with
        :class:`torchaudio.transforms.Resample`, with a warning; the patch count
        follows the resampled length.
    channel_names : tuple of str, list of str, or None
        Ordered channel names. Names are case-insensitive and must occur in
        the modality's pretrained list (EEG: 104 electrodes; ECG: the 12
        standard leads and ``vx``, ``vy``, ``vz``; EMG: ``c1``-``c16``; PPG:
        ``ppg_c1``). If omitted,
        names are read from ``chs_info``; without either, the first entries
        of that list are used, which only suits training from scratch.
    modality : {"eeg", "ecg", "emg", "ppg"}, default="eeg"
        Released configuration: sampling rate, temporal kernel sizes, channel
        list, head pooling (EEG flattens the tokens, the others average them)
        and the defaults of ``patch_size`` and ``max_patches``. No PPG
        foundation model was released.
    patch_size : int or None, default=None
        Samples per temporal patch; ``None`` uses the modality's value.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How :class:`~braindecode.modules.PatchTokenizer` treats a time axis that
        is not a multiple of ``patch_size`` (right zero-pad, crop, or raise).
        The reference implementation requires a multiple (``"error"``); all
        three give the same model and output when ``n_times`` is a multiple of
        ``patch_size``.
    on_missing : {"error", "drop"}, default="error"
        Input channels whose name has no pretrained slot: ``"error"`` raises,
        ``"drop"`` leaves them out of the input (with a warning), so the model
        reads the channels it knows. Channels are never mapped by guesswork.
    max_patches : int or None, default=None
        Length of the temporal embedding table (EEG 256, ECG 600, EMG 256,
        PPG 12); ``None`` uses the modality's value.
    depth : int, default=12
        Number of shared Transformer blocks applied to each temporal branch.
    num_heads : int, default=10
        Number of attention heads.
    mlp_ratio : float, default=4.0
        Transformer feed-forward expansion ratio.
    out_chans : int, default=8
        Channels per temporal convolution branch. Must be divisible by four.
    qkv_bias : bool, default=True
        Whether to use the released query/value attention biases.
    qk_norm : bool, default=True
        Whether to normalize query and key vectors with LayerNorm.
    init_values : float, default=1e-5
        LayerScale initialization value used by the released EEG checkpoint.
    drop_prob : float, default=0.0
        Dropout probability in the patch embedding, feed-forward blocks, and
        positional embedding path.
    attn_drop_rate : float, default=0.0
        Attention-probability dropout.
    drop_path_rate : float, default=0.0
        Maximum stochastic-depth probability across Transformer depth.
    activation : type[nn.Module], default=nn.GELU
        Activation in the multi-scale temporal patch embedding. GELU reproduces
        the released model.
    channel_strategy : str, default="native"
        How another montage reaches the encoder; see
        :class:`~braindecode.models.base.EEGModuleMixin`. EEG only: the channel
        layer maps electrodes, so with another ``modality`` any value but
        ``"native"`` raises a ``ValueError``.
    channel_strategy_kwargs : dict or None, default=None
        Options of ``channel_strategy``.

    Notes
    -----
    Input shape: ``(batch, n_chans, n_times)``.

    Output shape: by default, ``(batch, n_outputs)`` logits. With
    ``return_features=True``, returns a dictionary whose ``"features"`` entry has shape
    ``(batch, 4 * embed_dim * n_chans * n_patches)`` for EEG
    and ``(batch, 4 * embed_dim)`` for the other modalities, where
    ``embed_dim = out_chans * patch_size // 8``.

    .. versionadded:: 2.0

    References
    ----------
    .. [neurorvq] Barmpas et al. (2025). NeuroRVQ: Multi-Scale Biosignal
       Tokenization for Generative Foundation Models. https://arxiv.org/abs/2510.13068
    .. [neurorvqcode] https://github.com/KonstantinosBarmpas/NeuroRVQ
    """

    _time_axis = "fixed"  # fixed: fc_norm.bias
    _channel_axis = "fixed"  # fixed: fc_norm.bias

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        channel_names: tuple[str, ...] | list[str] | None = None,
        modality: Literal["eeg", "ecg", "emg", "ppg"] = "eeg",
        patch_size: PositiveInt | None = None,
        on_non_divisible: str = "pad",
        on_missing: Literal["error", "drop"] = "error",
        max_patches: PositiveInt | None = None,
        depth: PositiveInt = 12,
        num_heads: PositiveInt = 10,
        mlp_ratio: PositiveFloat = 4.0,
        # a multiple of the 4 groups of the GroupNorm
        out_chans: Annotated[int, Field(gt=0, multiple_of=4)] = 8,
        qkv_bias: bool = True,
        qk_norm: bool = True,
        init_values: NonNegativeFloat = 1e-5,
        drop_prob: Probability = 0.0,
        attn_drop_rate: Probability = 0.0,
        drop_path_rate: Probability = 0.0,
        activation: type[nn.Module] = nn.GELU,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
        _check_channel_strategy(
            self, modality, channel_strategy, channel_strategy_kwargs
        )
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
        preset = _modality(self, modality, resample=True)
        patch_size = patch_size or preset["patch_size"]
        max_patches = max_patches or preset["max_patches"]
        _check_on_non_divisible(on_non_divisible)
        # Another input rate is resampled to the modality's rate inside forward.
        in_sfreq = _input_sfreq(self)
        self.resample: nn.Module = nn.Identity()
        self._n_times_model = self.n_times
        if in_sfreq is not None and in_sfreq != preset["sfreq"]:
            self.resample, self._n_times_model = _in_model_resample(
                f"NeuroRVQ-{modality.upper()}", in_sfreq, preset["sfreq"], self.n_times
            )
        # ceil for "pad", floor for "crop", exact for "error" (raises otherwise).
        num_patches = patch_count(self._n_times_model, patch_size, on_non_divisible)
        check_bounds(num_patches=num_patches, max_patches=max_patches)
        embed_dim = out_chans * (patch_size // 8)
        check_divisible(embed_dim=embed_dim, num_heads=num_heads)

        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.on_non_divisible = on_non_divisible
        self.on_missing = on_missing
        self.max_patches = max_patches
        self.head_pooling = preset["head_pooling"]
        self.num_patches = num_patches
        # Pads, crops or rejects a non-multiple of patch_size at forward; a pure
        # reshape (no parameters) otherwise.
        self.patch_tokenizer = PatchTokenizer(
            patch_size, self._n_times_model, on_non_divisible=on_non_divisible
        )
        self.channel_names, slots, keep = _channel_slots(
            self, channel_names, preset["channels"], on_missing
        )
        self.register_buffer("spatial_embedding_ix", slots, persistent=False)
        # Input channels read by the backbone (all unless on_missing="drop" left
        # some out); a flag keeps the full-montage path free of an index copy.
        self._drops_channels = keep is not None
        self.register_buffer(
            "channel_keep_ix",
            keep if keep is not None else torch.arange(self.n_chans),
            persistent=False,
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.patch_embed = _MultiScaleTemporalConv(
            out_chans, activation, preset["kernels"]
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(len(preset["channels"]) + 1, embed_dim)
        )
        self.time_embed = nn.Parameter(torch.zeros(max_patches, embed_dim))
        self.pos_drop = nn.Dropout(drop_prob)
        self._dropout = max(drop_prob, attn_drop_rate, drop_path_rate) > 0
        drop_paths = torch.linspace(0, drop_path_rate, depth, device="cpu").tolist()
        # LaBraM's attention builds ``qk_norm(head_dim, eps=1e-6)``.
        norm = nn.LayerNorm if qk_norm else None
        self.blocks = nn.ModuleList(
            [
                _block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias,
                    norm,
                    drop_prob,
                    attn_drop_rate,
                    drop_paths[i],
                    init_values,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.Identity()
        head_dim = embed_dim * 4
        if self.head_pooling == "flatten":
            head_dim *= len(slots) * self.num_patches
        self.fc_norm = nn.LayerNorm(head_dim)
        self.final_layer = nn.Linear(head_dim, self.n_outputs)
        self._n_times_step = (
            math.ceil(patch_size * int(in_sfreq) / preset["sfreq"])
            if in_sfreq is not None and in_sfreq != preset["sfreq"]
            else patch_size
        )
        self._init_parameters()

    def _init_parameters(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        trunc = partial(nn.init.trunc_normal_, std=0.02)
        self.apply(partial(init_weights_, weights={(nn.Linear, nn.Conv2d): trunc}))
        with torch.no_grad():
            for i, block in enumerate(self.blocks, start=1):
                block.attn.proj.weight.div_(math.sqrt(2.0 * i))
                # block.mlp[2] is the MLP's output Linear (``mlp.fc2`` upstream).
                block.mlp[2].weight.div_(math.sqrt(2.0 * i))

    def _features(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1] != self.n_chans or x.shape[2] != self.n_times:
            raise ValueError(
                "Expected input shape (batch, {}, {}), got {}.".format(
                    self.n_chans, self.n_times, list(x.shape)
                )
            )
        if self._drops_channels:
            x = x.index_select(1, self.channel_keep_ix)
        x = self.resample(x)
        # (batch, n_chans, num_patches, patch_size)
        x = self.patch_tokenizer(x)
        b1, b2, b3, b4 = self.patch_embed(x)
        branches = [b1, b2, b3, b4]
        if _stack_scales(x, self.training and self._dropout):
            branches = [torch.cat(branches)]
        scales = []
        spatial_ix = self.spatial_embedding_ix.repeat_interleave(self.num_patches)
        spatial_ix = F.pad(spatial_ix, (1, 0), value=0.0)
        spatial = self.pos_embed[spatial_ix].unsqueeze(0)
        temporal_ix = torch.arange(
            self.max_patches - self.num_patches, self.max_patches, device=x.device
        ).repeat(self.spatial_embedding_ix.numel())
        temporal = self.time_embed[temporal_ix].unsqueeze(0)
        cls = self.cls_token.expand(branches[0].shape[0], -1, -1)
        for branch in branches:
            branch = torch.cat((cls, branch), dim=1)
            branch = branch + spatial
            branch[:, 1:] = branch[:, 1:] + temporal
            branch = self.pos_drop(branch)
            for block in self.blocks:
                branch = block(branch)
            scales.append(self.norm(branch[:, 1:]))
        tokens = torch.cat(torch.cat(scales).chunk(4), dim=-1)
        return tokens.flatten(1) if self.head_pooling == "flatten" else tokens.mean(1)

    def forward(
        self, x: Tensor, return_features: bool = False
    ) -> Union[Tensor, Dict[str, Optional[Tensor]]]:
        features = self.fc_norm(self._features(x))
        if return_features:
            out: Dict[str, Optional[Tensor]] = {"features": features, "cls_token": None}
            return out
        return self.final_layer(features)


class NeuroRVQTokenizer(EEGModuleMixin, nn.Module, license="cc-by-nc-4.0"):
    r"""NeuroRVQ multi-scale residual-vector-quantized biosignal tokenizer from Barmpas et al. [neurorvq]_.

    :bdg-success:`Convolution` :bdg-info:`Attention/Transformer` :bdg-danger:`Foundation Model` :bdg-dark-line:`Channel`

    :Application: General
    :Modality: EEG
    :Task: Embedding
    :Inputs: n_chans, n_outputs, n_times, sfreq, chs_info
    :Example: ``NeuroRVQTokenizer(n_chans=3, chs_info=eeg_chs_info, n_outputs=2, n_times=200, sfreq=200)``

    .. figure:: ../_static/model/neurorvq_tokenizer_arch.png
       :align: center
       :alt: NeuroRVQTokenizer architecture
       :width: 1000px

       The NeuroRVQ tokenizer: multi-scale temporal encoder, Transformer encoder,
       one RVQ codebook per temporal branch and the Fourier-based decoder,
       reproduced from [neurorvq]_ (CC BY 4.0).

    The tokenizer encodes EEG, ECG, EMG or PPG patches through four temporal
    scales, quantizes each scale with a separate residual vector quantizer,
    and reconstructs the signal from amplitude and phase components. The
    Transformer blocks, temporal convolution, channel lists and ``modality``
    presets are shared with :class:`NeuroRVQ`.

    Inputs must be sampled at the modality's rate and use channel names from the modality's pretrained list (see
    :class:`NeuroRVQ`). The model does not preprocess signals; the released
    EEG example applies notch filters at 50, 60 and 100 Hz, a 0.5-44.5 Hz
    band-pass, clipping at 500 uV and resampling to 200 Hz.

    .. important::
       **Pre-trained Weights Available**

       The released tokenizers (`ntinosbarmpas/NeuroRVQ
       <https://huggingface.co/ntinosbarmpas/NeuroRVQ>`_, revision ``d944b87``,
       CC BY-NC 4.0) are hosted as
       ``braindecode/neurorvq-tokenizer-eeg-pretrained``,
       ``braindecode/neurorvq-tokenizer-ecg-pretrained``,
       ``braindecode/neurorvq-tokenizer-emg-pretrained`` and
       ``braindecode/neurorvq-tokenizer-ppg-pretrained``; the foundation models
       are in ``braindecode/neurorvq-{eeg,ecg,emg}-pretrained``
       (:class:`NeuroRVQ`):

       .. code-block:: python

           from braindecode.models import NeuroRVQTokenizer

           model = NeuroRVQTokenizer.from_pretrained(
               "braindecode/neurorvq-tokenizer-eeg-pretrained", chs_info=raw.info["chs"]
           )

       Raw reconstruction MSE (Table 10 of [neurorvq]_), with the data preparation
       of the EEG-Benchmarking code linked from the NeuroRVQ repository: the port
       gives 0.0858 on Pavlov 2022 (paper: 0.084) and 0.0748 on High Gamma
       (paper: 0.090); the authors' released code gives the same numbers on the
       same data.

    .. versionadded:: 2.0

    `License <https://github.com/KonstantinosBarmpas/NeuroRVQ/blob/main/LICENSE>`_

    Parameters
    ----------
    n_chans : int
        Number of channels.
    n_times : int
        Number of samples. It gives ``n_patches`` patches
        (``ceil(n_times / patch_size)`` by default, see ``on_non_divisible``),
        at most ``max_patches``.
    sfreq : float
        Sampling frequency; must be the modality's rate.
    channel_names : sequence of str or None
        Ordered channel names. If omitted, names are inferred from
        ``chs_info`` or default to the first channels in the pretrained order.
    modality : {"eeg", "ecg", "emg", "ppg"}, default="eeg"
        Released configuration (see :class:`NeuroRVQ`); also sets the
        defaults of ``patch_size``, ``max_patches`` and ``num_quantizers``.
    patch_size : int or None, default=None
        Samples per patch; ``None`` uses the modality's value.
    on_non_divisible : {"pad", "crop", "error"}, default="pad"
        How :class:`~braindecode.modules.PatchTokenizer` treats a time axis that
        is not a multiple of ``patch_size`` (right zero-pad, crop, or raise).
        The reference implementation requires a multiple (``"error"``); all
        three give the same model and output when ``n_times`` is a multiple of
        ``patch_size``. With ``"pad"`` the zero samples are part of the
        target (and of its per-window z-scoring).
    on_missing : {"error", "drop"}, default="error"
        Input channels whose name has no pretrained slot: ``"error"`` raises,
        ``"drop"`` leaves them out of the input (with a warning), so the
        tokenizer encodes and reconstructs the channels it knows. Channels are
        never mapped by guesswork; a montage with no known channel still raises.
    max_patches : int or None, default=None
        Length of the temporal embedding table; ``None`` uses the modality's
        value.
    out_chans : int, default=8
        Number of channels per temporal-convolution branch; must be divisible
        by four. The Transformer width is ``out_chans * patch_size // 8``.
    encoder_depth : int, default=12
        Number of shared encoder Transformer blocks.
    decoder_depth : int, default=3
        Number of shared decoder Transformer blocks.
    num_heads : int, default=10
        Number of attention heads in both Transformer stacks.
    n_code : int, default=8192
        Number of entries per EMA codebook.
    code_dim : int, default=128
        Dimension of each quantized latent vector.
    num_quantizers : int or None, default=None
        Number of residual codebooks per temporal scale (EMG 16, the others
        8); ``None`` uses the modality's value.
    drop_prob : float, default=0.0
        Dropout probability in the Transformer stacks.
    attn_drop_rate : float, default=0.0
        Attention-probability dropout.
    drop_path_rate : float, default=0.0
        Maximum stochastic-depth probability.
    init_values : float, default=0.0
        LayerScale initialization used by the tokenizer checkpoint.
    activation : type[nn.Module], default=nn.GELU
        Activation in the temporal patch embedding.
    statistic_code_usage : bool, default=False
        ``True`` lets eval forwards update the ``cluster_size`` code-usage EMA, as the authors' code.
    channel_strategy : str, default="native"
        How another montage reaches the tokenizer; see
        :class:`~braindecode.models.base.EEGModuleMixin`. EEG only: the channel
        layer maps electrodes, so with another ``modality`` any value but
        ``"native"`` raises a ``ValueError``. :meth:`tokenize` takes the
        tokenizer's own (``chs_info``) channels.
    channel_strategy_kwargs : dict or None, default=None
        Options of ``channel_strategy``.

    Notes
    -----
    Output shape: ``forward`` returns the target and reconstruction patches,
    each z-scored per window, shaped
    ``(batch, n_chans * n_patches, patch_size)``; their mean squared
    difference is the reconstruction error. ``tokenize`` returns integer codes
    shaped ``(4, num_quantizers, batch, n_chans * n_patches)``.
    With ``on_missing="drop"``, ``n_chans`` counts the kept channels.

    Examples
    --------
    >>> import torch
    >>> from braindecode.models import NeuroRVQTokenizer
    >>> model = NeuroRVQTokenizer(
    ...     n_chans=3, n_times=800, sfreq=200, channel_names=["C3", "Cz", "C4"]
    ... ).eval()
    >>> x = torch.randn(2, 3, 800)  # (batch, channels, 4 s at 200 Hz)
    >>> target, reconstruction = model(x)
    >>> target.shape  # (batch, n_chans * n_patches, patch_size)
    torch.Size([2, 12, 200])
    >>> mse = (target - reconstruction).square().mean()
    >>> model.tokenize(x).shape  # (scale, quantizer, batch, n_chans * n_patches)
    torch.Size([4, 8, 2, 12])

    References
    ----------
    .. [neurorvq] Barmpas et al. (2025). NeuroRVQ: Multi-Scale Biosignal
       Tokenization for Generative Foundation Models. https://arxiv.org/abs/2510.13068
    """

    _time_axis = "dense"
    _channel_axis = "fixed"  # fixed: spatial_embedding_ix

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        channel_names: tuple[str, ...] | list[str] | None = None,
        modality: Literal["eeg", "ecg", "emg", "ppg"] = "eeg",
        patch_size: PositiveInt | None = None,
        on_non_divisible: str = "pad",
        on_missing: Literal["error", "drop"] = "error",
        max_patches: PositiveInt | None = None,
        out_chans: PositiveInt = 8,
        encoder_depth: NonNegativeInt = 12,
        decoder_depth: NonNegativeInt = 3,
        num_heads: PositiveInt = 10,
        n_code: PositiveInt = 8192,
        code_dim: PositiveInt = 128,
        num_quantizers: PositiveInt | None = None,
        drop_prob: Probability = 0.0,
        attn_drop_rate: Probability = 0.0,
        drop_path_rate: Probability = 0.0,
        init_values: NonNegativeFloat = 0.0,
        activation: type[nn.Module] = nn.GELU,
        statistic_code_usage: bool = False,
        channel_strategy: str = "native",
        channel_strategy_kwargs: dict | None = None,
    ) -> None:
        _check_channel_strategy(
            self, modality, channel_strategy, channel_strategy_kwargs
        )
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
        preset = _modality(self, modality)
        patch_size = patch_size or preset["patch_size"]
        max_patches = max_patches or preset["max_patches"]
        num_quantizers = num_quantizers or preset["num_quantizers"]
        _check_on_non_divisible(on_non_divisible)
        # ceil for "pad", floor for "crop", exact for "error" (raises otherwise).
        self.num_patches = patch_count(self.n_times, patch_size, on_non_divisible)
        check_bounds(num_patches=self.num_patches, max_patches=max_patches)
        self.on_non_divisible = on_non_divisible
        # Pads, crops or rejects a non-multiple of patch_size at forward; a pure
        # reshape (no parameters) otherwise.
        self.patch_tokenizer = PatchTokenizer(
            patch_size, self.n_times, on_non_divisible=on_non_divisible
        )
        self._n_times_step = patch_size
        embed_dim = out_chans * (patch_size // 8)
        # LaBraM's attention would silently floor the head width otherwise.
        check_divisible(embed_dim=embed_dim, num_heads=num_heads)

        self.on_missing = on_missing
        self.channel_names, slots, keep = _channel_slots(
            self, channel_names, preset["channels"], on_missing
        )
        # Input channels encoded (all unless on_missing="drop" left some out).
        self._drops_channels = keep is not None
        self.register_buffer(
            "channel_keep_ix",
            keep if keep is not None else torch.arange(self.n_chans),
            persistent=False,
        )
        self.patch_size = patch_size
        self.max_patches = max_patches
        self._min_n_times = 1 if self.on_non_divisible == "pad" else self.patch_size
        self.code_dim = code_dim
        self.num_quantizers = num_quantizers
        self.register_buffer("spatial_embedding_ix", slots, persistent=False)
        transformer: dict = dict(
            n_channels=len(preset["channels"]),
            max_patches=max_patches,
            embed_dim=embed_dim,
            num_heads=num_heads,
            drop_prob=drop_prob,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            init_values=init_values,
        )
        self.encoder = _BranchTransformer(
            {
                "patch_embed": _MultiScaleTemporalConv(
                    out_chans, activation, preset["kernels"]
                )
            },
            depth=encoder_depth,
            **transformer,
        )
        self.decoder = _BranchTransformer(
            {
                f"patch_embed_{i}": _PatchProjection(code_dim, embed_dim)
                for i in range(1, 5)
            },
            depth=decoder_depth,
            **transformer,
        )
        for i in range(1, 5):
            setattr(
                self,
                f"quantize_{i}",
                _ResidualVectorQuantizer(
                    num_quantizers, n_code, code_dim, statistic_code_usage
                ),
            )
            setattr(
                self,
                f"encode_task_layer_{i}",
                nn.Sequential(
                    nn.Linear(embed_dim, embed_dim),
                    nn.Tanh(),
                    nn.Linear(embed_dim, code_dim),
                ),
            )
        self.decode_task_layer_amplitude = nn.Sequential(
            nn.Linear(4 * embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, patch_size),
        )
        self.decode_task_layer_angle_sin = nn.Sequential(
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Tanh(),
            nn.Linear(embed_dim, patch_size),
            nn.Tanh(),
        )
        self.decode_task_layer_angle_cos = nn.Sequential(
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Tanh(),
            nn.Linear(embed_dim, patch_size),
            nn.Tanh(),
        )
        self.final_layer = nn.Identity()
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Model-specific initialization (see ``reset_parameters``)."""
        task_layers = [getattr(self, f"encode_task_layer_{i}") for i in range(1, 5)]
        task_layers += [
            self.decode_task_layer_amplitude,
            self.decode_task_layer_angle_sin,
            self.decode_task_layer_angle_cos,
        ]
        for layer in task_layers:
            for module in layer:
                if isinstance(module, nn.Linear):
                    nn.init.trunc_normal_(module.weight, std=0.02)
                    nn.init.zeros_(module.bias)

    def _embedding_indices(self, device: torch.device, n_patches: Optional[int] = None):
        num_patches = self.num_patches if n_patches is None else n_patches
        if num_patches > self.max_patches:
            raise ValueError(
                f"Input produces {num_patches} patches, exceeding max_patches "
                f"({self.max_patches})."
            )
        time = torch.arange(
            self.max_patches - num_patches,
            self.max_patches,
            device=device,
        ).repeat(self.spatial_embedding_ix.numel())
        spatial = self.spatial_embedding_ix.to(device).repeat_interleave(num_patches)
        return time.unsqueeze(0), spatial.unsqueeze(0)

    def _patches(self, x: Tensor) -> Tensor:
        """Validate ``(batch, n_chans, time)`` input and split it into patches."""
        if x.ndim != 3 or x.shape[1] != self.n_chans:
            raise ValueError(
                "Expected input shape (batch, {}, time), got {}.".format(
                    self.n_chans, list(x.shape)
                )
            )
        if self._drops_channels:
            x = x.index_select(1, self.channel_keep_ix)
        # (batch, n_kept_chans, num_patches, patch_size)
        return self.patch_tokenizer(x)

    def _branch_latents(
        self, patches: Tensor, time: Tensor, spatial: Tensor
    ) -> List[Tensor]:
        """Project the four encoder scales to ``(batch, code_dim, n_chans, n_patches)``."""
        batch, channels, n_patches, _ = patches.shape
        b1, b2, b3, b4 = self.encoder.patch_embed(patches)
        spatial, temporal = self.encoder.embeddings(time, spatial)
        f1, f2, f3, f4 = self.encoder([b1, b2, b3, b4], spatial, temporal)
        latents = [
            self.encode_task_layer_1(f1),
            self.encode_task_layer_2(f2),
            self.encode_task_layer_3(f3),
            self.encode_task_layer_4(f4),
        ]
        return [
            latent.reshape(batch, channels, n_patches, self.code_dim)
            .permute(0, 3, 1, 2)
            .contiguous()
            for latent in latents
        ]

    def _encode(
        self, x: Tensor, time: Tensor, spatial: Tensor
    ) -> Tuple[List[Tensor], Tensor]:
        l1, l2, l3, l4 = self._branch_latents(x, time, spatial)
        q1, c1 = self.quantize_1(l1)
        q2, c2 = self.quantize_2(l2)
        q3, c3 = self.quantize_3(l3)
        q4, c4 = self.quantize_4(l4)
        codes = [
            c.reshape(self.num_quantizers, x.shape[0], -1) for c in [c1, c2, c3, c4]
        ]
        return [q1, q2, q3, q4], torch.stack(codes)

    @torch.no_grad()
    def tokenize(self, x: Tensor) -> Tensor:
        """Return four-scale codes without applying EMA updates.

        A cold codebook is initialized once from the input vectors by cosine
        k-means; load pretrained weights first for pretrained codes.
        """
        patches = self._patches(x)
        time, spatial = self._embedding_indices(x.device, patches.shape[2])
        scale_codes = []
        for i, latent in enumerate(
            self._branch_latents(patches, time, spatial), start=1
        ):
            codes = getattr(self, f"quantize_{i}").encode(latent)
            scale_codes.append(codes.reshape(self.num_quantizers, x.shape[0], -1))
        return torch.stack(scale_codes)

    @staticmethod
    def _standardize(x: Tensor):
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = torch.sqrt(x.var(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8))
        return (x - mean) / std, mean, std

    def forward(self, x: Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the per-window z-scored target and reconstruction."""
        patches = self._patches(x)
        time, spatial = self._embedding_indices(x.device, patches.shape[2])
        # Double precision avoids ONNX DFT roundoff on constant patches.
        fft_dtype = torch.float64 if _is_onnx_export(patches) else torch.float32
        spectrum = torch.fft.fft(spectral_input(patches, fft_dtype), dim=-1)
        amplitude = torch.log1p(spectrum.abs()).to(patches)
        amplitude, amp_mean, amp_std = self._standardize(amplitude)
        quantized, _ = self._encode(patches, time, spatial)
        q1, q2, q3, q4 = quantized
        # The four scales unrolled (no getattr with a computed name) for TorchScript.
        tokens = [
            self.decoder.patch_embed_1(q1),
            self.decoder.patch_embed_2(q2),
            self.decoder.patch_embed_3(q3),
            self.decoder.patch_embed_4(q4),
        ]
        spatial, temporal = self.decoder.embeddings(time, spatial)
        decoded = torch.cat(self.decoder(tokens, spatial, temporal), dim=-1)
        rec_amp = self.decode_task_layer_amplitude(decoded)
        rec_sin = self.decode_task_layer_angle_sin(decoded).reshape_as(patches)
        rec_cos = self.decode_task_layer_angle_cos(decoded).reshape_as(patches)
        # Undo the log-amplitude standardization, then invert the patch FFT
        # from the amplitude and the predicted phase (cos, sin).
        rec_amp = torch.expm1(rec_amp.reshape_as(patches) * amp_std + amp_mean)
        reconstructed = torch.fft.ifft(
            torch.complex(
                spectral_input(rec_amp * rec_cos, fft_dtype),
                spectral_input(rec_amp * rec_sin, fft_dtype),
            ),
            dim=-1,
        ).real.to(patches)
        # Remove a shared offset before reduction so a near-constant window
        # does not amplify mean rounding error when divided by the std floor.
        dims = (1, 2, 3)
        offset = patches.amin(dims, keepdim=True).clamp_min(0) + patches.amax(
            dims, keepdim=True
        ).clamp_max(0)
        target_std, _, _ = self._standardize(patches - offset)
        # The authors z-score a contiguous (batch, tokens, 1, patch) copy; the
        # reduction order (float rounding) depends on that shape and layout.
        reconstructed_std, _, _ = self._standardize(
            reconstructed.reshape(x.shape[0], -1, 1, self.patch_size).contiguous()
        )
        n_tokens = patches.shape[1] * patches.shape[2]
        return (
            target_std.reshape(x.shape[0], n_tokens, -1),
            reconstructed_std.reshape(x.shape[0], n_tokens, -1),
        )


class _MultiScaleTemporalConv(nn.Module):
    """Released four-branch patch embedding; ``kernels`` = (first, second) rows.

    ``forward`` stacks the patches ``(batch, n_chans, n_patches, patch_size)`` as
    ``(batch, 1, n_chans * n_patches, patch_size)``. Each branch applies two stages,
    a 2D convolution, a GroupNorm with 4 groups, the activation and an average
    pooling over time (by 2, then by 4), giving
    ``(batch, out_chans, n_chans * n_patches, patch_size // 8)``. ``forward``
    returns one ``(batch, n_chans * n_patches, patch_size // 8 * out_chans)``
    tensor per branch.
    """

    def __init__(self, out_chans: int, activation: type[nn.Module], kernels):
        super().__init__()
        for i, kernel in enumerate(kernels[0], start=1):
            setattr(
                self,
                f"conv1_{i}",
                nn.Conv2d(1, out_chans, (1, kernel), padding=(0, kernel // 2)),
            )
            setattr(self, f"norm1_{i}", nn.GroupNorm(4, out_chans))
            setattr(self, f"pool1_{i}", nn.AvgPool2d((1, 2)))
        for i, kernel in enumerate(kernels[1], start=1):
            setattr(
                self,
                f"conv2_{i}",
                nn.Conv2d(out_chans, out_chans, (1, kernel), padding=(0, kernel // 2)),
            )
            setattr(self, f"norm2_{i}", nn.GroupNorm(4, out_chans))
            setattr(self, f"pool2_{i}", nn.AvgPool2d((1, 4)))
        self.gelu1 = activation()
        self.gelu2 = activation()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # x: batch x channels x patches x patch_size, in channel-major order.
        batch, channels, patches, patch_size = x.shape
        x = x.reshape(batch, channels * patches, patch_size).unsqueeze(1)
        # Unrolled (no getattr with a computed name) so TorchScript compiles it.
        return (
            self._tokens(self._branch1(x), batch, channels * patches),
            self._tokens(self._branch2(x), batch, channels * patches),
            self._tokens(self._branch3(x), batch, channels * patches),
            self._tokens(self._branch4(x), batch, channels * patches),
        )

    @staticmethod
    def _tokens(branch: Tensor, batch: int, n_tokens: int) -> Tensor:
        # Match the reference reshape B,C,channel*patch,time -> B,token,time*C.
        return branch.permute(0, 2, 3, 1).reshape(batch, n_tokens, -1)

    def _branch1(self, x: Tensor) -> Tensor:
        x = self.pool1_1(self.gelu1(self.norm1_1(self.conv1_1(x))))
        return self.pool2_1(self.gelu2(self.norm2_1(self.conv2_1(x))))

    def _branch2(self, x: Tensor) -> Tensor:
        x = self.pool1_2(self.gelu1(self.norm1_2(self.conv1_2(x))))
        return self.pool2_2(self.gelu2(self.norm2_2(self.conv2_2(x))))

    def _branch3(self, x: Tensor) -> Tensor:
        x = self.pool1_3(self.gelu1(self.norm1_3(self.conv1_3(x))))
        return self.pool2_3(self.gelu2(self.norm2_3(self.conv2_3(x))))

    def _branch4(self, x: Tensor) -> Tensor:
        x = self.pool1_4(self.gelu1(self.norm1_4(self.conv1_4(x))))
        return self.pool2_4(self.gelu2(self.norm2_4(self.conv2_4(x))))


class _EMAEmbedding(nn.Module):
    """Codebook under the released key names, initialized by cosine k-means."""

    def __init__(self, n_codes: int, code_dim: int):
        super().__init__()
        weights = torch.zeros(n_codes, code_dim)
        self.weight = nn.Parameter(weights, requires_grad=False)
        self.cluster_size = nn.Parameter(torch.zeros(n_codes), requires_grad=False)
        self.embed_avg = nn.Parameter(weights.clone(), requires_grad=False)
        self.register_buffer("initted", torch.tensor([0.0]))

    def _check_onnx_export(self) -> None:
        if not bool(self.initted.item()):
            raise ValueError(
                "Initialize the NeuroRVQTokenizer codebook with representative data or load a fitted checkpoint before ONNX export."
            )

    def initialize(self, vectors: Tensor) -> None:
        if _is_onnx_export(vectors):
            return
        if bool(self.initted.item()):
            return
        # ``with``, not ``@torch.no_grad()``: TorchScript resolves a decorated
        # method's names in torch's wrapper module.
        with torch.no_grad():
            n_codes, n_samples = self.weight.shape[0], vectors.shape[0]
            if n_samples >= n_codes:
                indices = torch.randperm(n_samples, device=vectors.device)[:n_codes]
            else:
                indices = torch.randint(n_samples, (n_codes,), device=vectors.device)
            means = vectors[indices]
            counts = torch.zeros((n_codes,), dtype=torch.long, device=vectors.device)
            for _ in range(10):
                assignments = (vectors @ means.T).argmax(dim=-1)
                counts = torch.bincount(assignments, minlength=n_codes)
                sums = torch.zeros_like(means)
                sums.index_add_(0, assignments, vectors)
                updated = F.normalize(sums / counts.clamp_min(1).unsqueeze(-1), dim=-1)
                means = torch.where(counts[:, None] == 0, means, updated)
            self.weight.copy_(means)
            self.cluster_size.copy_(counts)
            self.initted.fill_(1.0)
            # A cold quantizer can be initialized from different first batches
            # on different DDP ranks. Global EMA count/sum reductions are not
            # sufficient if the initial code assignments already disagree.
            # Broadcast the complete rank-zero codebook state once, before
            # computing any token indices. Pretrained/initted paths are unchanged.
            if not torch.jit.is_scripting():
                _broadcast_tensors(
                    (self.weight, self.cluster_size, self.embed_avg, self.initted)
                )


class _EMAVectorQuantizer(nn.Module):
    """EMA vector quantizer on L2-normalized vectors (cosine codebook)."""

    def __init__(self, n_codes: int, code_dim: int, statistic_code_usage=False):
        super().__init__()
        self.decay = 0.99
        self.statistic_code_usage = statistic_code_usage
        self.embedding = _EMAEmbedding(n_codes, code_dim)
        self.register_buffer("cluster_size", torch.zeros(n_codes))

    def _indices(self, vectors: Tensor) -> Tensor:
        self.embedding.initialize(vectors)
        weight = self.embedding.weight.to(vectors.dtype)
        distances = vectors.square().sum(dim=1, keepdim=True)
        distances = distances + weight.square().sum(dim=1)
        # - 2 * vectors @ weight.T, accumulated in place by the GEMM (one pass less)
        return distances.addmm_(vectors, weight.T, alpha=-2).argmin(dim=1)

    def encode(self, z: Tensor) -> Tensor:
        z = F.normalize(z.permute(0, 2, 3, 1), dim=-1)
        return self._indices(z.reshape(-1, z.shape[-1]))

    def forward(self, z: Tensor):
        z = F.normalize(z.permute(0, 2, 3, 1), dim=-1)
        vectors = z.reshape(-1, z.shape[-1])
        indices = self._indices(vectors)
        quantized = F.embedding(indices, self.embedding.weight.to(z.dtype)).view_as(z)

        if (self.training or self.statistic_code_usage) and not _is_onnx_export(z):
            with torch.no_grad():
                weight = self.embedding.weight
                # Per-code counts and sums by index_add_ (at least float32: exact
                # counts) instead of a dense (N, n_codes) one-hot GEMM; no host sync
                # (bincount reads the index range).
                work = torch.promote_types(vectors.dtype, torch.float32)
                ones = vectors.new_ones(indices.shape[0], dtype=work)
                counts = ones.new_zeros(weight.shape[0]).index_add_(0, indices, ones)
                if not torch.jit.is_scripting():
                    _all_reduce_sum(counts)
                self.cluster_size.mul_(self.decay).add_(
                    counts.to(self.cluster_size.dtype), alpha=1 - self.decay
                )
                if self.training:
                    safe_counts = counts.masked_fill(counts == 0, 1.0)
                    embed_sum = ones.new_zeros(weight.shape)
                    embed_sum = embed_sum.index_add_(0, indices, vectors.to(work))
                    if not torch.jit.is_scripting():
                        _all_reduce_sum(embed_sum)
                    means = F.normalize(embed_sum / safe_counts.unsqueeze(1), dim=-1)
                    means = torch.where(
                        counts[:, None] == 0, weight, means.to(weight.dtype)
                    )
                    weight.mul_(self.decay).add_(means, alpha=1 - self.decay)
                    weight.copy_(F.normalize(weight, dim=-1))

        quantized = z + (quantized - z).detach()
        return quantized.permute(0, 3, 1, 2).contiguous(), indices


class _ResidualVectorQuantizer(nn.Module):
    def __init__(self, n_quantizers: int, *args):
        super().__init__()
        self.layers = nn.ModuleList(
            [_EMAVectorQuantizer(*args) for _ in range(n_quantizers)]
        )

    def forward(self, x: Tensor):
        quantized_out = torch.zeros_like(x)
        residual = x
        codes = []
        for layer in self.layers:
            quantized, indices = layer(residual)
            residual = residual - quantized
            quantized_out = quantized_out + quantized
            codes.append(indices)
        return quantized_out, torch.stack(codes)

    def encode(self, x: Tensor) -> Tensor:
        """Codes without the straight-through estimator or EMA updates."""
        residual = x
        codes = []
        for layer in self.layers:
            indices = layer.encode(residual)
            quantized = F.embedding(
                indices, layer.embedding.weight.to(residual.dtype)
            ).view(x.shape[0], x.shape[2], x.shape[3], x.shape[1])
            residual = residual - quantized.permute(0, 3, 1, 2).contiguous()
            codes.append(indices)
        return torch.stack(codes)


class _PatchProjection(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)
        return x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, x.shape[1])


class _BranchTransformer(nn.Module):
    """Transformer shared by the four scales, with one ``fc_norm_i`` per scale.

    ``patch_embeds`` are registered right after ``cls_token`` so the state-dict
    layout matches the released checkpoint.
    """

    def __init__(
        self,
        patch_embeds: dict[str, nn.Module],
        *,
        n_channels: int,
        max_patches: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        drop_prob: float,
        attn_drop_rate: float,
        drop_path_rate: float,
        init_values: float,
    ):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        for name, module in patch_embeds.items():
            setattr(self, name, module)
        # One spatial slot per pretrained channel plus slot 0 for the class token.
        self.pos_embed = nn.Parameter(torch.zeros(n_channels + 1, embed_dim))
        self.time_embed = nn.Parameter(torch.zeros(max_patches, embed_dim))
        self.pos_drop = nn.Dropout(drop_prob)
        self._dropout = max(drop_prob, attn_drop_rate, drop_path_rate) > 0
        drop_paths = torch.linspace(0, drop_path_rate, depth, device="cpu").tolist()
        self.blocks = nn.ModuleList(
            [
                _block(
                    embed_dim,
                    num_heads,
                    4.0,
                    True,
                    nn.LayerNorm,
                    drop_prob,
                    attn_drop_rate,
                    drop_paths[i],
                    init_values,
                )
                for i in range(depth)
            ]
        )
        for i in range(1, 5):
            setattr(self, f"fc_norm_{i}", nn.LayerNorm(embed_dim))

    def reset_parameters(self) -> None:
        """Set the class token and both embeddings to zero."""
        for embedding in (self.cls_token, self.pos_embed, self.time_embed):
            nn.init.zeros_(embedding)

    def embeddings(self, time_indices: Tensor, spatial_indices: Tensor):
        """Spatial (class-token slot 0 prepended) and temporal embeddings."""
        spatial = self.pos_embed[F.pad(spatial_indices, (1, 0), value=0.0)]
        return spatial, self.time_embed[time_indices]

    def forward(
        self, scales: List[Tensor], spatial: Tensor, temporal: Tensor
    ) -> List[Tensor]:
        """Encode the four scales' ``(batch, n_tokens, embed_dim)`` tokens."""
        if _stack_scales(scales[0], self.training and self._dropout):
            scales = [torch.cat(scales)]
        outs = []
        for tokens in scales:
            tokens = torch.cat(
                (self.cls_token.expand(tokens.shape[0], -1, -1), tokens), dim=1
            )
            tokens = tokens + spatial
            tokens[:, 1:] = tokens[:, 1:] + temporal
            tokens = self.pos_drop(tokens)
            for block in self.blocks:
                tokens = block(tokens)
            outs.append(tokens[:, 1:])
        f1, f2, f3, f4 = torch.cat(outs).chunk(4)
        return [
            self.fc_norm_1(f1),
            self.fc_norm_2(f2),
            self.fc_norm_3(f3),
            self.fc_norm_4(f4),
        ]
