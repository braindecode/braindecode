# Authors: Pierre Guetschel
#          Maciej Sliwowski
#
# License: BSD-3
"""Deprecation decorators and argument-mapping helpers for Braindecode models."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Sequence
from typing import Any, Callable

import torch


def deprecated_forward_kwargs(
    *,
    removed_in: str = "2.3",
    old_positional: Sequence[str] | None = None,
    **aliases: Any,
) -> Callable:
    """Keep the old ``forward`` arguments of braindecode 2.0 working until ``removed_in``.

    Each alias maps an old keyword to its new name, or to ``(new_name, convert)``
    when the value changes meaning too (``convert`` is skipped for ``None``).
    ``old_positional`` names the arguments after ``x`` in their 2.0 order; it is
    used when the argument after ``x`` is a tensor or ``None``, i.e. a 2.0
    positional call. The decorated ``forward`` is returned unchanged, so
    TorchScript, ``torch.export`` and ``torch.compile`` see only the new names:
    :meth:`EEGModuleMixin.__call__` maps the old arguments, with a
    ``FutureWarning``, before the call reaches ``forward``. Calling
    ``model.forward`` directly takes the new names only.
    """

    def mark(forward):
        forward._deprecated_kwargs = (removed_in, aliases, old_positional)
        return forward

    return mark


def deprecated_init_flags(
    *, removed_in: str = "2.3", identity_head: Sequence[str] = (), **flags: Any
) -> Callable:
    """Keep the constructor feature flags of braindecode 2.0 working until ``removed_in``.

    Each flag maps to its 2.0 output, read from ``model(x, return_features=True)``:
    a key, a tuple or a dict of keys, or a function of that dict (``"logits"``
    falls back to ``model(x)``). Passing a flag warns; when it is true, calling
    the model returns that output, and the last true flag wins. A true flag
    listed in ``identity_head`` also replaces ``final_layer`` by
    ``nn.Identity``, as 2.0 did, so its checkpoints load; :meth:`reset_head`
    puts a head back and clears the flag. Eager only: ``torch.jit.script``
    refuses a model built with a true flag.
    """

    def mark(cls):
        cls._deprecated_init_flags = (removed_in, flags, frozenset(identity_head))
        return cls

    return mark


def deprecated_init_kwargs(*, removed_in: str = "3.0", **aliases: str) -> Callable:
    """Keep renamed constructor keyword arguments working until ``removed_in``."""

    def mark(cls):
        cls._deprecated_init_kwargs = (removed_in, aliases)
        defaults = getattr(cls, "_hub_mixin_jsonable_default_values", None)
        if isinstance(defaults, dict):
            for old in aliases:
                defaults.pop(old, None)
        return cls

    return mark


def _forward_deprecation(cls):
    """The old ``forward`` arguments that ``cls`` still maps, or ``None``.

    Read from the nearest decorated ``forward`` in the MRO, and kept only where
    ``cls``'s own ``forward`` does not take the old name and takes the new one
    (or ``**kwargs``): a subclass whose ``forward`` still says ``input`` keeps it.
    """
    owner = next((k for k in cls.__mro__ if "forward" in vars(k)), None)
    decorated = next(
        (
            vars(k)["forward"]
            for k in cls.__mro__
            if hasattr(vars(k).get("forward"), "_deprecated_kwargs")
        ),
        None,
    )
    if owner is None or decorated is None:
        return None
    removed_in, aliases, old_positional = decorated._deprecated_kwargs
    params = inspect.signature(vars(owner)["forward"]).parameters
    takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    kept = {
        old: new
        for old, new in aliases.items()
        if old not in params
        and (takes_any or (new[0] if isinstance(new, tuple) else new) in params)
    }
    positional = old_positional if vars(owner)["forward"] is decorated else None
    return (removed_in, kept, positional) if kept or positional else None


def _warn_deprecated_argument(
    owner, old, new, convert=None, *, removed_in="2.3", note="", stacklevel=3
):
    """``FutureWarning`` for an old argument, silent under ``torch.compile``."""
    if torch.compiler.is_compiling():
        return
    value = f"{convert.__name__}({old})" if convert is not None else "..."
    warnings.warn(
        f"Calling {owner} with {old}=... is deprecated and will be removed in "
        f"braindecode {removed_in}; pass {new}={value} instead.{note}",
        FutureWarning,
        stacklevel=stacklevel,
    )


def _map_deprecated_args(name, args, kwargs, removed_in, aliases, old_positional):
    """Map 2.0 positional order and old keywords to the new ones, with a warning."""
    if (
        old_positional
        and len(args) > 1
        and (args[1] is None or torch.is_tensor(args[1]))
    ):
        extra = args[1:]
        if len(extra) > len(old_positional):
            raise TypeError(
                f"{name} takes at most {len(old_positional) + 1} positional "
                f"arguments in the 2.0 order, got {len(args)}."
            )
        for key in old_positional[: len(extra)]:
            if key in kwargs:
                raise TypeError(f"{name} got multiple values for argument {key!r}.")
        kwargs = {**kwargs, **dict(zip(old_positional, extra))}
        args = args[:1]
    renames = [old for old in aliases if old in kwargs]
    if not renames:
        return args, kwargs
    kwargs = dict(kwargs)
    for old in renames:
        new, convert = (
            aliases[old] if isinstance(aliases[old], tuple) else (aliases[old], None)
        )
        if new in kwargs:
            raise TypeError(f"{name} got both {old!r} (deprecated) and {new!r}.")
        value = kwargs.pop(old)
        kwargs[new] = value if convert is None or value is None else convert(value)
        _warn_deprecated_argument(
            name, old, new, convert, removed_in=removed_in, stacklevel=4
        )
    return args, kwargs


def _apply_deprecated_init_flags(model) -> None:
    """Warn for a 2.0 constructor feature flag; remember a true one's output."""
    spec = getattr(type(model), "_deprecated_init_flags", None)
    if spec is None:
        return
    removed_in, flags, identity_head = spec
    for flag in flags:
        if flag in model._braindecode_explicit_init_keys:
            warnings.warn(
                f"{type(model).__name__}({flag}=...) is deprecated and will be "
                f"removed in braindecode {removed_in}; call "
                "model(x, return_features=True) instead.",
                FutureWarning,
                stacklevel=3,
            )
        if flag in identity_head and model._braindecode_init_kwargs.get(flag):
            if model._head_spec is None:  # 2.0 built no head: like n_outputs=None
                model._head_spec = (model.final_layer,)
                model.final_layer = torch.nn.Identity()
            model._legacy_head_flag = flag
    model._legacy_flag = _true_legacy_flag(model)


def _true_legacy_flag(model):
    """The last true deprecated flag, which decides the output (as in 2.0)."""
    flags = type(model)._deprecated_init_flags[1]
    kwargs = model._braindecode_init_kwargs
    return next((f for f in reversed(list(flags)) if kwargs.get(f)), None)


def _legacy_call(model, args, kwargs):
    """The 2.0 output of the true constructor feature flag."""
    output = type(model)._deprecated_init_flags[1][model._legacy_flag]
    kwargs = {k: v for k, v in kwargs.items() if k != "return_features"}
    out = model(*args, return_features=True, **kwargs)
    if callable(output):
        return output(out)
    if isinstance(output, str):
        return out[output]
    if isinstance(output, tuple):
        return tuple(out[k] for k in output)
    return {k: out.get(v) for k, v in output.items()}
