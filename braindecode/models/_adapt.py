# Authors: Pierre Guetschel
#          Maciej Sliwowski
#          Bruno Aristimunha
#
# License: BSD-3
"""Channel-montage and sampling-rate input adaptation for Braindecode models."""

from __future__ import annotations

import functools
import inspect
import math
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch

from braindecode.models import util as model_util
from braindecode.models.util import (
    _in_model_resample,
    _is_jsonable,
    _modalities,
)
from braindecode.modules.layers import Ensure4d

if TYPE_CHECKING:
    from braindecode.models.base import EEGModuleMixin


_ADAPT_STRATEGIES = (
    "exact",
    "zero",
    "nearest",
    "idw",
    "spline",
    "field",
    "source",
    "region",
)


def _channel_dicts(target: list) -> list[dict]:
    """Channel dicts of a montage given as dicts or names."""
    return [
        c if isinstance(c, dict) else {"ch_name": c, "kind": "eeg", "loc": np.zeros(12)}
        for c in target
    ]


def _uses_ensure4d(model: EEGModuleMixin) -> bool:
    cached = getattr(model, "_has_ensure4d", None)
    if cached is None:
        cached = any(isinstance(m, Ensure4d) for m in model.modules())
        model._has_ensure4d = cached
    return cached


def _on_3d(model: EEGModuleMixin, x: torch.Tensor, fn: Callable) -> torch.Tensor:
    """Apply ``fn`` to ``x`` as (batch, channels, time), preserving Ensure4d 4D."""
    if x.ndim == 4 and x.shape[-1] == 1 and _uses_ensure4d(model):
        return fn(x[..., 0])[..., None]
    return fn(x)


def _map_channels(model: EEGModuleMixin, *args, chs_info=None, ch_names=None, **kwargs):
    from braindecode.models.base import _forward_param_names

    ch_mask, pos = kwargs.pop("ch_mask", None), kwargs.pop("pos", None)
    bound = inspect.signature(type(model).forward).bind_partial(model, *args, **kwargs)
    if bound.arguments.get("ch_mask") is not None:
        raise ValueError(
            "Pass ch_mask by keyword under a channel_strategy: the channel layer "
            "uses it to map each sample, the backbone never sees it."
        )
    if chs_info is None and pos is not None and ch_mask is not None:  # no names
        chs_info = model.channel_layer.montages(pos, ch_mask)
    elif ch_mask is not None and not (chs_info and isinstance(chs_info[0], list)):
        raise ValueError(
            "ch_mask under a channel_strategy needs the montage of each sample: "
            "pos (set_return_ch_pos(True)) or chs_info as a list of montages."
        )
    if chs_info is None and ch_names is not None:  # LaBraM: names of x's channels
        chs_info = [{"ch_name": n} for n in ch_names]

    x_key = None if args else _forward_param_names(type(model))[0]
    x = args[0] if args else kwargs[x_key]
    mapped = _on_3d(model, x, lambda t: model.channel_layer(t, chs_info, ch_mask)[0])
    if args:
        return (mapped, *args[1:]), kwargs
    kwargs[x_key] = mapped
    return args, kwargs


def _adapt_pre_hook(model: EEGModuleMixin, args: tuple, kwargs: dict):
    """PyTorch forward pre-hook applying input resampling and/or channel mapping."""
    if model._input_sfreq is not None:  # check and snap lengths at model.sfreq
        from braindecode.models.base import _prepare_inputs, _replace_time_inputs

        args, kwargs = _replace_time_inputs(
            model, args, kwargs, lambda _key, t: _on_3d(model, t, model.input_resample)
        )
        args, kwargs = _prepare_inputs(model, args, kwargs)
    if getattr(model, "channel_layer", None) is not None:
        args, kwargs = _map_channels(model, *args, **kwargs)
    return args, kwargs


def _ensure_adapt_hook(model: EEGModuleMixin) -> None:
    """Register ``_adapt_pre_hook`` on ``model`` once."""
    if not any(h is _adapt_pre_hook for h in model._forward_pre_hooks.values()):
        model.register_forward_pre_hook(_adapt_pre_hook, with_kwargs=True)


def build_init_channel_layer(
    model: EEGModuleMixin,
    channel_strategy: str,
    channel_strategy_kwargs: dict | None,
    chs_info: list[dict] | None,
    n_chans: int | None,
):
    """Build the ``ChannelLayer`` requested at model construction, if any."""
    if channel_strategy == "native":
        if channel_strategy_kwargs:
            raise ValueError(
                "channel_strategy='native' takes no channel_strategy_kwargs."
            )
        return None, chs_info, n_chans

    target = model._channel_target or chs_info
    if target is None:
        raise ValueError(f"channel_strategy={channel_strategy!r} needs chs_info.")
    from braindecode.modules.channels import ChannelLayer

    layer = ChannelLayer(
        _channel_dicts(target),
        channel_strategy,
        chs_info,
        **(channel_strategy_kwargs or {}),
    )
    return layer, layer.target, None


def _adapted_forward(model: EEGModuleMixin, *args, **kwargs):
    args, kwargs = _adapt_pre_hook(model, args, kwargs)
    return type(model).forward(model, *args, **kwargs)


def attach_init_channel_layer(model: EEGModuleMixin, layer) -> None:
    """Register ``layer`` as a submodule and wrap ``model.forward``."""
    if layer is not None:
        model.channel_layer = layer
        setattr(model, "forward", functools.partial(_adapted_forward, model))


def adapt_model_input(
    model: EEGModuleMixin,
    *,
    chs_info: list[dict] | None = None,
    sfreq: float | None = None,
    channel_strategy: str | None = None,
    channel_strategy_kwargs: dict | None = None,
) -> EEGModuleMixin:
    """Adapt ``model`` in place to another montage or sampling rate."""
    name = type(model).__name__
    config = dict(model._adapt_config or {})
    layer = resample = None  # validate everything, then change the model

    if chs_info is not None and not (
        chs_info and all(isinstance(c, dict) for c in chs_info)
    ):
        raise ValueError(
            f"{name}.adapt_input takes chs_info as a non-empty list of channel "
            f"dicts (raw.info['chs']), got {chs_info!r:.80}."
        )

    if chs_info is not None or channel_strategy is not None:
        if channel_strategy is None:  # keep the stored strategy and its options
            channel_strategy = config.get("channel_strategy", "nearest")
            channel_strategy_kwargs = channel_strategy_kwargs or config.get(
                "channel_strategy_kwargs"
            )
        strategy = channel_strategy
        kwargs = {  # saved in the config: numpy values as python ones
            k: v.tolist() if isinstance(v, (np.generic, np.ndarray)) else v
            for k, v in (channel_strategy_kwargs or {}).items()
        }
        bad = [k for k, v in kwargs.items() if not _is_jsonable(v)]
        if bad:
            raise ValueError(
                f"{name}.adapt_input saves channel_strategy_kwargs in the config "
                f"and needs JSON values; not JSON: {bad}."
            )
        from braindecode.modules.channels import (
            _ELECTRODES,
            STRATEGIES,
            ChannelLayer,
            _resolve,
        )

        if (strategy in STRATEGIES and strategy not in _ADAPT_STRATEGIES) or (
            strategy == "source" and kwargs.get("trainable")
        ):
            raise ValueError(
                f"adapt_input takes {_ADAPT_STRATEGIES}: {strategy!r} adds "
                "learned or fitted state to the state_dict."
            )
        if "channel_layer" in model._modules:  # registered by __init__
            raise ValueError(
                f"{name} was built with a channel_strategy and maps any montage "
                "already: pass the montage of x to forward (chs_info=...)."
            )
        target = model._signal_param("chs_info") or model._channel_target
        if target is None:
            raise ValueError(
                f"{name}.adapt_input needs the montage the model was built "
                "with (chs_info)."
            )
        target = _channel_dicts(target)
        table = model_util._summary_table
        modality = table.at[name, "Modality"] if name in table.index else "EEG"
        kinds = sorted(set(_resolve(target)[3]) - set(_ELECTRODES))
        if "EEG" not in _modalities(modality) or kinds or len(model._time_inputs) > 1:
            raise ValueError(
                f"{name}.adapt_input cannot map channels: the channel layer maps "
                f"one input of EEG electrodes, and {name} takes {modality} "
                f"(channel kinds {kinds}, inputs {model._time_inputs})."
            )
        if chs_info is not None and isinstance(chs_info[0].get("loc"), list):
            from braindecode.models._hub import _deserialize_chs_info

            chs_info = _deserialize_chs_info(chs_info)  # from a config
        layer = ChannelLayer(target, strategy, chs_info, **kwargs)
        config.update(
            chs_info=chs_info,
            channel_strategy=strategy,
            channel_strategy_kwargs=kwargs or None,
        )
    elif channel_strategy_kwargs:
        raise ValueError("channel_strategy_kwargs needs a channel_strategy.")

    if sfreq is not None:
        model_sfreq = model._signal_param("sfreq")
        if model_sfreq is None or model_sfreq != round(model_sfreq):
            raise ValueError(
                f"{name}.adapt_input(sfreq=...) needs the integer sampling rate "
                f"the model was built with, got sfreq={model_sfreq}."
            )
        if not math.isfinite(sfreq) or sfreq <= 0:
            raise ValueError(
                f"{name}.adapt_input needs a finite sfreq > 0, got {sfreq=}."
            )
        if sfreq != model_sfreq:
            resample = _in_model_resample(
                name, sfreq, int(model_sfreq), model._signal_param("n_times") or 0
            )[0]
        config["sfreq"] = None if resample is None else float(sfreq)

    # Kept out of _modules so state_dict keys do not change; _apply forwards .to().
    ref = next(
        (t for t in (*model.parameters(), *model.buffers()) if t.is_floating_point()),
        None,
    )
    for key, module in (("channel_layer", layer), ("input_resample", resample)):
        if module is not None:
            model.__dict__[key] = (
                module if ref is None else module.to(ref.device, ref.dtype)
            )
            _ensure_adapt_hook(model)
    if sfreq is not None:
        if resample is None:
            model.__dict__.pop("input_resample", None)
        model._input_sfreq = config["sfreq"]
    model._adapt_config = {k: v for k, v in config.items() if v is not None} or None
    return model
