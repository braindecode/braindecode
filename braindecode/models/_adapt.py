# Authors: Pierre Guetschel
#          Maciej Sliwowski
#          Bruno Aristimunha
#
# License: BSD-3
"""Input-shape contract validation, grid snapping, and montage/sfreq adaptation."""

from __future__ import annotations

import functools
import inspect
import math
import warnings
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parameter import UninitializedParameter

from braindecode.models import util as model_util
from braindecode.models.util import (
    _in_model_resample,
    _is_jsonable,
)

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


@functools.lru_cache(maxsize=None)
def _forward_param_names(cls: type) -> tuple[str, ...]:
    """Ordered input parameter names of ``cls.forward`` (excluding ``self``)."""
    params = list(inspect.signature(cls.forward).parameters.values())
    return tuple(
        p.name
        for p in params[1:]
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    )


def _first_input(
    model: EEGModuleMixin, args: tuple, kwargs: dict
) -> torch.Tensor | None:
    """The primary signal tensor of this call, passed by position or keyword."""
    names = _forward_param_names(type(model))
    first = args[0] if args else (kwargs.get(names[0]) if names else None)
    return first if isinstance(first, torch.Tensor) else None


def _channel_dicts(target: list) -> list[dict]:
    """Channel dicts of a montage given as dicts or names."""
    return [
        c if isinstance(c, dict) else {"ch_name": c, "kind": "eeg", "loc": np.zeros(12)}
        for c in target
    ]


def _uses_ensure4d(model: EEGModuleMixin) -> bool:
    cached = getattr(model, "_has_ensure4d", None)
    if cached is None:
        from braindecode.modules.layers import Ensure4d

        cached = any(isinstance(m, Ensure4d) for m in model.modules())
        model._has_ensure4d = cached
    return cached


def _on_3d(model: EEGModuleMixin, x: torch.Tensor, fn: Callable) -> torch.Tensor:
    """Apply ``fn`` to ``x`` as (batch, channels, time), preserving Ensure4d 4D."""
    if x.ndim == 4 and x.shape[-1] == 1 and _uses_ensure4d(model):
        return fn(x[..., 0])[..., None]
    return fn(x)


def _input_chans_and_times(
    model: EEGModuleMixin, x: torch.Tensor
) -> tuple[int, int | None, bool]:
    if x.ndim < 3:
        return x.shape[1], None, False
    if x.ndim == 4:
        layout = getattr(model, "_four_d_layout", None)
        if layout == "b1ct" and x.shape[1] == 1:
            return x.shape[2], x.shape[3], True
        if layout == "bect":
            return x.shape[2], x.shape[3], True
        if layout == "bsct":
            return x.shape[2], x.shape[1] * x.shape[3], False
        if x.shape[3] == 1 and _uses_ensure4d(model):
            return x.shape[1], x.shape[2], False
    return x.shape[1], x.shape[-1], True


def _flexible_axes_for_call(
    model: EEGModuleMixin, x: torch.Tensor, args: tuple, kwargs: dict
) -> tuple[bool, bool]:
    from braindecode.models.base import EEGModuleMixin as _BaseMixin

    any_chans = getattr(model, "channel_layer", None) is not None
    any_times = False
    dyn_kw = getattr(model, "_dynamic_chan_kwarg", None)
    feat_chans, feat_times = getattr(model, "_feature_axes_flexible", (False, False))
    has_hook = type(model)._flexible_axes is not _BaseMixin._flexible_axes
    if dyn_kw is None and not (feat_chans or feat_times) and not has_hook:
        return any_chans, any_times

    call_kwargs = dict(zip(_forward_param_names(type(model)), args)) | kwargs
    if dyn_kw is not None and call_kwargs.get(dyn_kw) is not None:
        any_chans = True
    if (feat_chans or feat_times) and bool(call_kwargs.get("return_features", False)):
        any_chans = any_chans or feat_chans
        any_times = any_times or feat_times
    if has_hook and not (any_chans and any_times):
        hook_chans, hook_times = model._flexible_axes(x, call_kwargs)
        any_chans = any_chans or hook_chans
        any_times = any_times or hook_times
    return any_chans, any_times


def _check_input_shape(
    model: EEGModuleMixin, x: torch.Tensor, args: tuple, kwargs: dict
) -> str | None:
    """Validate ``x`` against declared channel/time contracts."""
    expected_ndim = getattr(model, "_expected_input_ndim", None)
    if expected_ndim is not None and (
        x.ndim != expected_ndim
        or (
            model._expected_freq_bins is not None
            and x.shape[2] != model._expected_freq_bins
        )
    ):
        return None
    time_axis = getattr(model, "_time_axis", None)
    channel_axis = getattr(model, "_channel_axis", None)
    if (time_axis is None and channel_axis is None) or x.ndim < 2:
        return None
    name = type(model).__name__
    got_chans, got_times, can_snap_last_dim = _input_chans_and_times(model, x)
    any_chans, any_times = _flexible_axes_for_call(model, x, args, kwargs)

    if channel_axis == "fixed" and not any_chans:
        n_chans = model._signal_param("n_chans")
        if n_chans is not None and got_chans != n_chans:
            raise ValueError(
                f"{name} was built for n_chans={n_chans} and got {got_chans} "
                f"channels (input shape {tuple(x.shape)}). Rebuild it with "
                f"n_chans={got_chans}, or map the montage with "
                "model.adapt_input(chs_info=...)."
            )

    if got_times is None:
        return None

    min_n_times = getattr(model, "_min_n_times", None)
    if min_n_times is not None and got_times < min_n_times:
        raise ValueError(
            f"{name} needs at least {min_n_times} time samples and got "
            f"{got_times} (input shape {tuple(x.shape)})."
        )

    on_non_divisible = getattr(model, "on_non_divisible", "crop")
    step = getattr(model, "_n_times_step", 1)
    offset = getattr(model, "_n_times_offset", 0)

    if time_axis == "fixed" and not any_times:
        n_times = model._signal_param("n_times")
        if n_times is not None and got_times != n_times:
            diff = abs(got_times - n_times)
            if (
                on_non_divisible != "error"
                and diff <= max(1, n_times // 100)
                and diff <= max(1, step)
                and can_snap_last_dim
            ):
                return "fixed_snap"
            resampled = (
                f" after resampling from {model._input_sfreq:g} Hz"
                if model._input_sfreq is not None
                else ""
            )
            raise ValueError(
                f"{name} was built for n_times={n_times} and got {got_times} "
                f"samples{resampled} (input shape {tuple(x.shape)}). Rebuild it "
                f"with n_times={got_times}, cut the signal into windows of "
                f"{n_times} samples, or call model.adapt_input(sfreq=...)."
            )
        return None

    if step > 1 and can_snap_last_dim:
        rem = (got_times - offset) % step if got_times >= offset else -1
        if rem != 0:
            if on_non_divisible == "error":
                patch = offset if offset > 0 else step
                raise ValueError(
                    f"Time dimension ({got_times}) is not divisible by "
                    f"patch_size ({patch})"
                    + ("." if step == patch else f" with patch step {step}.")
                )
            return "grid_snap"
    return None


def _snap_grid_target(model: EEGModuleMixin, got_times: int) -> int:
    from braindecode.functional.patches import patch_count

    step = getattr(model, "_n_times_step", 1)
    offset = getattr(model, "_n_times_offset", 0)
    patch, grid_step = (offset, step) if offset > 0 else (step, 0)
    on_non_divisible = getattr(model, "on_non_divisible", "crop")
    n_patches = patch_count(got_times, patch, on_non_divisible, step=grid_step)
    return patch + (n_patches - 1) * (grid_step or patch)


def _snap_grid_tensor(
    model: EEGModuleMixin, name: str, x: torch.Tensor
) -> torch.Tensor:
    from braindecode.functional.patches import pad_or_crop_to_patches

    custom = getattr(model, "_input_patch_sizes", None)
    if custom and name in custom:
        patch, grid_step = custom[name], 0
    else:
        step = getattr(model, "_n_times_step", 1)
        offset = getattr(model, "_n_times_offset", 0)
        patch, grid_step = (offset, step) if offset > 0 else (step, 0)
    return pad_or_crop_to_patches(
        x, patch, getattr(model, "on_non_divisible", "crop"), step=grid_step
    )


def _replace_time_inputs(
    model: EEGModuleMixin,
    args: tuple,
    kwargs: dict,
    fn: Callable[[str, torch.Tensor], torch.Tensor],
) -> tuple[tuple, dict]:
    names = _forward_param_names(type(model))
    # One time input: the first forward argument, whatever its name (X, eeg...).
    time_inputs = model._time_inputs if len(model._time_inputs) > 1 else names[:1]
    args = (
        tuple(
            fn(n, a) if n in time_inputs and isinstance(a, torch.Tensor) else a
            for n, a in zip(names, args)
        )
        + args[len(names) :]
    )
    return args, {
        k: fn(k, v) if k in time_inputs and isinstance(v, torch.Tensor) else v
        for k, v in kwargs.items()
    }


def _prepare_inputs(
    model: EEGModuleMixin, args: tuple, kwargs: dict
) -> tuple[tuple, dict, bool]:
    """Validate input axes and apply configured length snapping before forward."""
    x = _first_input(model, args, kwargs)
    if x is None:
        return args, kwargs, False
    action = _check_input_shape(model, x, args, kwargs)
    if action is None:
        return args, kwargs, False
    name = type(model).__name__
    got_times = x.shape[-1]
    explicit_policy = getattr(model, "_on_non_divisible_explicit", False)
    if action == "fixed_snap":
        n_times = model._signal_param("n_times")
        assert n_times is not None
        args, kwargs = _replace_time_inputs(
            model,
            args,
            kwargs,
            lambda _name, t: F.pad(
                t[..., :n_times], (0, max(0, n_times - t.shape[-1]))
            ),
        )
        if not explicit_policy and not getattr(model, "_warned_length_snap", False):
            model._warned_length_snap = True
            warnings.warn(
                f"{name} snapped input length {got_times} to n_times={n_times}.",
                UserWarning,
                stacklevel=3,
            )
        return args, kwargs, True

    nominal = model._signal_param("n_times")
    on_non_divisible = getattr(model, "on_non_divisible", "crop")
    snapped_len = _snap_grid_target(model, got_times)
    snap_mode = getattr(model, "_snaps_in_prepare_inputs", True)
    snap_here = snap_mode is True or (
        snap_mode == "pad_only" and on_non_divisible == "pad"
    )
    snapped_anywhere = snap_here or snap_mode is False
    if snap_here:
        args, kwargs = _replace_time_inputs(
            model, args, kwargs, functools.partial(_snap_grid_tensor, model)
        )
    if (
        snapped_anywhere
        and not explicit_policy
        and got_times != nominal
        and snapped_len != got_times
        and not getattr(model, "_warned_length_snap", False)
    ):
        model._warned_length_snap = True
        warnings.warn(
            f"{name} snapped input length {got_times} to {snapped_len} "
            f"(step={getattr(model, '_n_times_step', 1)}, "
            f"on_non_divisible={on_non_divisible!r}).",
            UserWarning,
            stacklevel=3,
        )
    return args, kwargs, True


def _record_materialized_axes(
    model: EEGModuleMixin,
    args: tuple,
    kwargs: dict,
    had_lazy: bool,
    need_chans: bool,
    need_times: bool,
) -> None:
    if not had_lazy or any(
        isinstance(p, UninitializedParameter) for p in model.parameters()
    ):
        return
    x = _first_input(model, args, kwargs)
    if x is None or x.ndim < 3:
        return
    n_chans, n_times, _ = _input_chans_and_times(model, x)
    any_chans, any_times = _flexible_axes_for_call(model, x, args, kwargs)
    if need_chans and not any_chans:
        model._materialized_n_chans = n_chans
    if need_times and not any_times and n_times is not None:
        if model._input_sfreq is not None:  # the length at model.sfreq
            n_times = -(
                -n_times * int(model._signal_param("sfreq")) // int(model._input_sfreq)
            )
        # the length the weights saw: on the model's length grid
        model._materialized_n_times = _snap_grid_target(model, n_times)


def _map_channels(model: EEGModuleMixin, *args, chs_info=None, ch_names=None, **kwargs):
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
        args, kwargs = _replace_time_inputs(
            model, args, kwargs, lambda _key, t: _on_3d(model, t, model.input_resample)
        )
        args, kwargs, _ = _prepare_inputs(model, args, kwargs)
    if getattr(model, "channel_layer", None) is not None:
        args, kwargs = _map_channels(model, *args, **kwargs)
    return args, kwargs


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
        if (
            "EEG" not in {m.strip() for m in modality.split(",")}
            or kinds
            or len(model._time_inputs) > 1
        ):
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
            if not any(h is _adapt_pre_hook for h in model._forward_pre_hooks.values()):
                model.register_forward_pre_hook(_adapt_pre_hook, with_kwargs=True)
    if sfreq is not None:
        if resample is None:
            model.__dict__.pop("input_resample", None)
        model._input_sfreq = config["sfreq"]
    model._adapt_config = {k: v for k, v in config.items() if v is not None} or None
    model._fast_call_shape = None
    return model
