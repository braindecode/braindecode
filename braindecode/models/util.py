# Authors: Robin Schirrmeister <robintibor@gmail.com>
#          Hubert Banville <hubert.jbanville@gmail.com>
#          Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import inspect
import sys
from collections.abc import Callable as CallableABC
from copy import deepcopy
from functools import wraps
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np
import torch  # noqa: F401  # exposed so TorchScript can resolve ``torch`` through the BatchNorm-guard wrapper's __globals__
from torch import nn

from braindecode import modules as bd_modules
from braindecode._validation import (
    Fraction as Fraction,
)
from braindecode._validation import (
    OddInt as OddInt,
)
from braindecode._validation import (
    Probability as Probability,
)
from braindecode._validation import (
    Sizes as Sizes,
)
from braindecode._validation import (
    check_bounds as check_bounds,
)
from braindecode._validation import (
    check_divisible as check_divisible,
)
from braindecode._validation import (
    check_ranges as check_ranges,
)
from braindecode._validation import (
    check_same_length as check_same_length,
)
from braindecode.functional import check_n_chans  # noqa: F401

# Read through ``models_dict`` (module ``__getattr__`` below), which fills it on
# first access so importing braindecode does not import every model.
_models_dict: dict[str, Any] = {}
# Annotations only, for type checkers; the values come from ``__getattr__``.
models_dict: dict[str, Any]

_EXAMPLE_EXPORTS = frozenset(
    {
        "_canonical_example_channels",
        "_draw_chs_info",
        "_fixture_montage_chs",
        "_fnirs_chs_info",
        "dkt_region_slots",
        "models_mandatory_parameters",
    }
)
_HUB_EXPORTS = frozenset(
    {
        "TrainingDataBlock",
        "TrainingDataEntry",
        "validate_training_data",
    }
)

if TYPE_CHECKING:
    import pandas as pd

    from ._examples import (
        _canonical_example_channels as _canonical_example_channels,
    )
    from ._examples import (
        _draw_chs_info as _draw_chs_info,
    )
    from ._examples import (
        _fixture_montage_chs as _fixture_montage_chs,
    )
    from ._examples import (
        _fnirs_chs_info as _fnirs_chs_info,
    )
    from ._examples import _model_cases
    from ._examples import (
        dkt_region_slots as dkt_region_slots,
    )
    from ._hub import (
        TrainingDataBlock as TrainingDataBlock,
    )
    from ._hub import (
        TrainingDataEntry as TrainingDataEntry,
    )
    from ._hub import (
        validate_training_data as validate_training_data,
    )
    from ._summary import get_summary_table as get_summary_table

    models_mandatory_parameters = _model_cases()
    _summary_table: pd.DataFrame
else:  # hidden from checkers so misspelled names stay errors

    def __getattr__(name):
        if name == "models_dict":
            if not _models_dict:
                _init_models_dict()
            return _models_dict
        if name in _EXAMPLE_EXPORTS:
            from . import _examples

            val = (
                _examples._model_cases()
                if name == "models_mandatory_parameters"
                else getattr(_examples, name)
            )
            globals()[name] = val
            return val
        if name in _HUB_EXPORTS:
            from . import _hub

            val = getattr(_hub, name)
            globals()[name] = val
            return val
        if name in {"_summary_table", "get_summary_table"}:
            from ._summary import get_summary_table

            if name == "get_summary_table":
                return get_summary_table

            table = globals()[name] = get_summary_table()
            return table
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Resolve serialized classes by exact lookup, never by importing a config path.
# Include public aliases and the defining paths emitted by get_config().
_CONFIG_MODULE_TYPES: dict[str, type[nn.Module]] = {}
for _name, _type in vars(nn).items():
    if (
        not _name.startswith("_")
        and isinstance(_type, type)
        and issubclass(_type, nn.Module)
    ):
        _CONFIG_MODULE_TYPES[f"{nn.__name__}.{_name}"] = _type
        _CONFIG_MODULE_TYPES[f"{_type.__module__}.{_type.__qualname__}"] = _type


def resolve_config_type(value: object) -> Any:
    """Decode a shipped module class without importing user-selected modules.

    Python class/callable objects supplied by application code are left intact;
    serialized strings must name a public torch.nn or braindecode.modules class.
    """
    if not isinstance(value, str):
        return value
    if value in _CONFIG_MODULE_TYPES:
        return _CONFIG_MODULE_TYPES[value]
    if not value.startswith("braindecode.modules."):
        raise ValueError(f"Unsupported serialized module type: {value!r}")
    parts = value.split(".")
    name = parts[-1]
    submod = bd_modules._LAZY.get(name)
    valid_path = submod is not None and (
        len(parts) == 3 or (len(parts) == 4 and parts[2] == submod)
    )
    if not valid_path:
        raise ValueError(f"Unsupported serialized module type: {value!r}")
    candidate = getattr(bd_modules, name)
    if not (isinstance(candidate, type) and issubclass(candidate, nn.Module)):
        raise ValueError(f"Unsupported serialized module type: {value!r}")
    _CONFIG_MODULE_TYPES[f"braindecode.modules.{name}"] = candidate
    _CONFIG_MODULE_TYPES[f"{candidate.__module__}.{candidate.__qualname__}"] = candidate
    return candidate


def _has_type_annotation(annotation):
    """Whether an annotation includes a class or callable argument."""
    return (
        annotation in (type, CallableABC)
        or get_origin(annotation) in (type, CallableABC)
        or any(_has_type_annotation(arg) for arg in get_args(annotation))
    )


SigArgName = Literal[
    "n_outputs",
    "n_chans",
    "chs_info",
    "n_times",
    "input_window_seconds",
    "sfreq",
]
_EEG_PARAMS = frozenset(get_args(SigArgName))

_JSON_SAFE = (int, float, str, bool, type(None))
_BATCH_NORM_MODULES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
)


def _disable_batch_norm_training_if_batch_size_one(forward):
    """Temporarily set BatchNorm layers to train(False) for batch size one.

    TorchScript resolves the names of a wrapped forward in this module, hence
    the imports of ``torch`` and ``check_n_chans`` at the top.
    """
    forward_signature = inspect.signature(forward)

    @wraps(forward)
    def wrapped(self, *args, **kwargs):
        bound = forward_signature.bind(self, *args, **kwargs)
        x = next(value for name, value in bound.arguments.items() if name != "self")
        batch_norms = []
        if self.training and x.shape[0] == 1:
            batch_norms = [
                layer
                for layer in self.modules()
                if isinstance(layer, _BATCH_NORM_MODULES) and layer.training
            ]
            for batch_norm in batch_norms:
                batch_norm.train(False)
        try:
            return forward(self, *args, **kwargs)
        finally:
            for batch_norm in batch_norms:
                batch_norm.train(True)

    return wrapped


def _is_jsonable(val):
    """Return True if *val* is directly JSON-serializable."""
    if isinstance(val, _JSON_SAFE):
        return True
    if isinstance(val, (list, tuple)):
        return all(_is_jsonable(v) for v in val)
    if isinstance(val, dict):
        return all(isinstance(k, str) and _is_jsonable(v) for k, v in val.items())
    return False


def _numpy_scalars_to_python(val):
    """Return *val* with NumPy scalars, also in lists, tuples and dicts, as Python ones.

    ``np.int64`` (the type of ``y.max() + 1``) is not an ``int``, so the JSON
    checks would leave such an argument out of the config.
    """
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return val.item()
    if isinstance(val, (list, tuple)):
        items = [_numpy_scalars_to_python(v) for v in val]
        return type(val)(items) if type(val) in (list, tuple) else items
    if isinstance(val, dict):
        return {
            _numpy_scalars_to_python(k): _numpy_scalars_to_python(v)
            for k, v in val.items()
        }
    return val


def track_model_init_kwargs(cls) -> None:
    """Instrument a model class so constructor kwargs are checked and tracked."""
    init = cls.__init__
    if getattr(init, "_braindecode_tracks_init_kwargs", False):
        return

    init_signature = inspect.signature(init)
    accepts_channel_strategy = "channel_strategy" in init_signature.parameters or any(
        p.kind is p.VAR_KEYWORD for p in init_signature.parameters.values()
    )

    @wraps(init)
    def wrapped(self, *args, **kwargs):
        outermost = type(self).__init__ is wrapped
        if outermost and "channel_strategy" in kwargs and not accepts_channel_strategy:
            name = type(self).__name__
            raise TypeError(
                f"{name} takes no channel_strategy: it reads its input "
                "natively (see the channel strategies page of the models documentation)."
            )
        bound = init_signature.bind(self, *args, **kwargs)
        explicit_keys = set(bound.arguments.keys() - {"self"})
        bound.apply_defaults()
        check_ranges(
            init, bound.arguments, type(self).__name__, allow_whole_float=_EEG_PARAMS
        )
        # Reached through super(): the subclass already captured its own kwargs,
        # and this parent sees only the ones the subclass forwards.
        if not outermost:
            return init(self, *args, **kwargs)

        captured_kwargs = {}
        for name, param in init_signature.parameters.items():
            if name == "self" or name not in bound.arguments:
                continue
            value = bound.arguments[name]
            if param.kind == param.VAR_KEYWORD:
                captured_kwargs.update(value)
            elif param.kind != param.VAR_POSITIONAL:
                captured_kwargs[name] = value
        self._braindecode_explicit_init_keys = frozenset(explicit_keys)
        self._braindecode_init_kwargs = captured_kwargs
        init(self, *args, **kwargs)
        # Headless build (n_outputs=None): swap final_layer for Identity so no
        # unused head parameters remain until reset_head() attaches one.
        if self.__dict__.pop("_headless_build", None) and isinstance(
            getattr(self, "final_layer", None), nn.Module
        ):
            self._head_spec = (self.final_layer,)
            self.final_layer = nn.Identity()
        declared = self._signal_param("n_times")
        min_n_times = getattr(self, "_min_n_times", None)
        if declared is not None and min_n_times is not None and declared < min_n_times:
            raise ValueError(
                f"{type(self).__name__} needs at least {min_n_times} time "
                f"samples and got n_times={declared}."
            )

    setattr(wrapped, "_braindecode_tracks_init_kwargs", True)
    cls.__init__ = wrapped


def build_model_config(model: nn.Module) -> dict:
    """Build a JSON-serializable config dict from a model instance.

    Uses the ``__init__`` keyword arguments captured at construction time and
    any custom ``coders`` registered on the model class.

    Parameters
    ----------
    model : EEGModuleMixin
        The model instance.

    Returns
    -------
    dict
        All ``__init__`` parameters, JSON-serializable.
    """
    init_kwargs = getattr(model, "_braindecode_init_kwargs", None)
    if init_kwargs is None:
        raise RuntimeError(
            f"{type(model).__name__} was instantiated without captured init kwargs; "
            "cannot build a reliable config."
        )

    coders = getattr(type(model), "_hub_mixin_coders", {})
    config = {}
    for name, val in deepcopy(init_kwargs).items():
        if name == "chs_info":
            continue
        val = _numpy_scalars_to_python(val)
        if val is not None:
            for coder_type, (encoder, _) in coders.items():
                if isinstance(val, coder_type):
                    val = encoder(val)
                    break
        if not _is_jsonable(val):
            continue
        config[name] = val
    adaptation = deepcopy(getattr(model, "_adapt_config", None) or {})
    # Save the input montage, not the target; an adapted layer is saved apart.
    layer = (
        None
        if "channel_strategy" in adaptation
        else getattr(model, "channel_layer", None)
    )
    chs_info = (
        layer.chs_info if layer is not None else getattr(model, "_chs_info", None)
    )
    if chs_info is not None or adaptation.get("chs_info") is not None:
        from braindecode.models._hub import _serialize_chs_info

        if chs_info is not None:
            config["chs_info"] = _serialize_chs_info(chs_info)
        if adaptation.get("chs_info") is not None:
            adaptation["chs_info"] = _serialize_chs_info(adaptation["chs_info"])
    if adaptation:
        config["input_adaptation"] = adaptation
    return config


def resolve_type_kwargs(cls, kwargs: Any) -> dict[str, Any]:
    """Resolve type-encoded strings in *kwargs* back to Python types.

    When a model config is saved to JSON, ``type[nn.Module]`` parameters
    (e.g. ``activation=nn.ELU``) are stored as dotted import paths like
    ``"torch.nn.modules.activation.ELU"``.  This function resolves them
    back to known shipped module classes without importing config-selected modules.

    Parameters
    ----------
    cls : type
        The model class whose ``__init__`` signature is inspected.
    kwargs : dict
        Keyword arguments to resolve in-place.

    Returns
    -------
    dict
        The same *kwargs* dict, with type strings resolved.
    """
    init = inspect.unwrap(cls.__init__)
    for name, param in inspect.signature(init).parameters.items():
        val = kwargs.get(name)
        if not isinstance(val, str):
            continue
        is_type = param.default is not inspect.Parameter.empty and isinstance(
            param.default, type
        )
        if not is_type and param.annotation is not inspect.Parameter.empty:
            # Resolve only this effective argument, not unrelated metadata or
            # return annotations (which may use TYPE_CHECKING-only imports).
            annotation = get_type_hints(
                SimpleNamespace(__annotations__={name: param.annotation}),
                globalns=init.__globals__,
                localns=dict(vars(cls)),
            )[name]
            is_type = _has_type_annotation(annotation)
        if is_type:
            kwargs[name] = resolve_config_type(val)
    return kwargs


# For the models inside the init model, go through all the models
# check those have the EEGMixin class inherited. If they are, add them to the
# list.


def _init_models_dict():
    from braindecode import models
    from braindecode.models.base import EEGModuleMixin

    # Skip utility exports: models_mandatory_parameters reads the CSV we generate.
    found = {}
    for name in sorted(models._LAZY):
        if models._LAZY[name] == "util":
            continue
        obj = getattr(models, name)
        is_model = inspect.isclass(obj) and issubclass(obj, EEGModuleMixin)
        if is_model and obj is not EEGModuleMixin:
            found[name] = obj
    # One update() publishes every entry at once, so no thread sees a partial dict.
    _models_dict.update(found)


def _get_model_class(model_name: str):
    """Return the model class registered under ``model_name``.

    Looks the name up lazily in ``braindecode.models`` when :data:`models_dict`
    has not been materialized or patched yet, so string lookups (e.g. for skorch
    wrappers and pydantic configs) import only the requested model.
    """
    if "models_dict" in globals() or _models_dict:
        registry = sys.modules[__name__].models_dict
        if model_name in registry:
            return registry[model_name]
        raise ValueError(f"Unknown model name {model_name!r}.")
    from braindecode import models
    from braindecode.models.base import EEGModuleMixin

    if model_name in models._LAZY:
        obj = getattr(models, model_name)
        if (
            inspect.isclass(obj)
            and issubclass(obj, EEGModuleMixin)
            and obj is not EEGModuleMixin
        ):
            return obj
    raise ValueError(f"Unknown model name {model_name!r}.")


from braindecode.models._channels import (  # noqa: F401, E402
    INTRACRANIAL_CH_TYPES,
    _coil_names,
    _extract_xyz_row,
    _in_model_resample,
    _positions_from_tensor,
    channel_types_from_chs_info,
    chs_info_positions,
    extract_channel_locations_from_chs_info,
    fnirs_channel_order,
    fnirs_chromophores_from_chs_info,
    fnirs_split_hbo_hbr,
    geometry_from_chs_info,
    has_valid_locations,
    positions_from_chs_info,
    resolve_channel_indices,
    sensor_type_of,
    valid_location_mask,
    warn_if_sfreq_differs,
)
