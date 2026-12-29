# Authors: Sarthak Tayal <sarthaktayal2@gmail.com>
from collections.abc import Callable
from inspect import signature
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    Union,
    get_args,
    get_origin,
)

import numpy as np
import pydantic
from typing_extensions import TypedDict

from braindecode.models.base import EEGModuleMixin
from braindecode.models.util import (
    SigArgName,
    _get_model_class,
    models_mandatory_parameters,
    resolve_config_type,
)

try:
    from numpydantic import NDArray, Shape

    _loc_type = NDArray[Shape[Literal[12]], np.float64]  # ty: ignore[invalid-type-form]
except ImportError:
    # Without numpydantic, loc (12,) is a plain ndarray written to JSON as floats
    _loc_type = Annotated[
        np.ndarray,
        pydantic.PlainSerializer(
            np.ndarray.tolist, return_type=list[float], when_used="json"
        ),
    ]


def _loc_from_json(loc):
    # JSON list (null for MNE's NaN entries) -> float64 array: loc (12,)
    return np.asarray(loc, dtype=np.float64) if isinstance(loc, list) else loc


@pydantic.with_config(pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class ChsInfoType(TypedDict, total=False):
    cal: float
    ch_name: str
    ch_type: str
    coil_type: int
    coord_frame: int
    kind: str | int
    loc: Annotated[_loc_type, pydantic.BeforeValidator(_loc_from_json)]  # type: ignore[valid-type,misc]
    logno: int
    range: float
    scanno: int
    unit: int
    unit_mul: int


def _replace_type_hints(type_hint: Any) -> Any:
    origin = get_origin(type_hint)
    args = get_args(type_hint)
    if origin is type or origin is Callable or type_hint is Callable:
        return Annotated[
            type_hint,
            pydantic.BeforeValidator(resolve_config_type),
            pydantic.PlainSerializer(
                lambda value: f"{value.__module__}.{value.__qualname__}",
                return_type=str,
                when_used="json",
            ),
        ]
    if origin is None:
        return type_hint
    replaced_args = tuple(_replace_type_hints(arg) for arg in args)
    if origin is UnionType:
        origin = Union
    return origin[replaced_args]


SIGNAL_ARGS_TYPES = {
    "n_chans": int,
    "n_times": int,
    "sfreq": float,
    "input_window_seconds": float,
    "n_outputs": int,
    "chs_info": list[ChsInfoType],
}


class BaseBraindecodeModelConfig(pydantic.BaseModel):
    """Base class for braindecode model pydantic configs."""

    _required_signal_args: ClassVar[tuple[SigArgName, ...]] = ()

    @pydantic.model_validator(mode="before")
    @classmethod
    def _validate_signal_params(cls, data: Any):
        required = cls._required_signal_args
        n_outputs = data.get("n_outputs")
        n_chans = data.get("n_chans")
        chs_info = data.get("chs_info")
        n_times = data.get("n_times")
        input_window_seconds = data.get("input_window_seconds")
        sfreq = data.get("sfreq")

        # Check that required parameters are provided or can be inferred
        if "n_outputs" in required and n_outputs is None:
            raise ValueError("n_outputs is a required parameter but was not provided.")
        if "n_chans" in required and n_chans is None and chs_info is None:
            raise ValueError(
                "n_chans is required and could not be inferred. Either specify n_chans or chs_info."
            )
        if "chs_info" in required and chs_info is None:
            raise ValueError("chs_info is a required parameter but was not provided.")
        if "n_times" in required and (
            n_times is None and (sfreq is None or input_window_seconds is None)
        ):
            raise ValueError(
                "n_times is required and could not be inferred."
                "Either specify n_times or input_window_seconds and sfreq."
            )
        if "sfreq" in required and (
            sfreq is None and (n_times is None or input_window_seconds is None)
        ):
            raise ValueError(
                "sfreq is required and could not be inferred."
                "Either specify sfreq or input_window_seconds and n_times."
            )
        if "input_window_seconds" in required and (
            input_window_seconds is None and (n_times is None or sfreq is None)
        ):
            raise ValueError(
                "input_window_seconds is required and could not be inferred."
                "Either specify input_window_seconds or n_times and sfreq."
            )

        # Infer missing parameters if possible, and check consistency
        if chs_info is not None:
            if n_chans is None:
                data["n_chans"] = len(chs_info)
            elif n_chans != len(chs_info):
                raise ValueError(
                    f"Provided {n_chans=} does not match length of chs_info: {len(chs_info)}."
                )
        if (
            n_times is not None
            and sfreq is not None
            and input_window_seconds is not None
        ):
            if n_times != round(input_window_seconds * sfreq):
                raise ValueError(
                    f"Provided {n_times=} does not match {input_window_seconds=} * {sfreq=}."
                )
        elif n_times is None and sfreq is not None and input_window_seconds is not None:
            data["n_times"] = round(input_window_seconds * sfreq)
        elif sfreq is None and n_times is not None and input_window_seconds is not None:
            data["sfreq"] = n_times / input_window_seconds
        elif input_window_seconds is None and n_times is not None and sfreq is not None:
            data["input_window_seconds"] = n_times / sfreq
        return data

    def create_instance(self) -> EEGModuleMixin:
        model_cls = _get_model_class(self.model_name_)
        kwargs = self.model_dump(mode="python", exclude={"model_name_"})
        dep_aliases = getattr(model_cls, "_deprecated_init_kwargs", (None, {}))[1]
        for old, new in dep_aliases.items():
            if kwargs.get(old) is None:
                kwargs.pop(old, None)
            elif new not in self.model_fields_set:
                kwargs.pop(new, None)
        if kwargs.get("n_chans") is not None and kwargs.get("chs_info") is not None:
            kwargs.pop("n_chans")
        if (
            kwargs.get("n_times") is not None
            and kwargs.get("input_window_seconds") is not None
            and kwargs.get("sfreq") is not None
        ):
            kwargs.pop("n_times")
        return model_cls(**kwargs)


def make_model_config(
    model_class: type[EEGModuleMixin],
    required: list[SigArgName],
) -> type[BaseBraindecodeModelConfig]:
    """Create a pydantic model config for a given model class.

    Parameters
    ----------
    model_class : type[EEGModuleMixin]
        The model class for which to create the config.
    required : list of SigArgName
        The required signal arguments for the model.

    Returns
    -------
    type
        A pydantic BaseModel subclass representing the model config.
    """
    signature_params = signature(model_class.__init__, eval_str=True).parameters
    has_args = any(p.kind == p.VAR_POSITIONAL for p in signature_params.values())
    has_kwargs = any(p.kind == p.VAR_KEYWORD for p in signature_params.values())
    if has_args:
        raise ValueError("Model __init__ methods cannot have *args")

    extra = "allow" if has_kwargs else "forbid"
    fields = {}
    for name, p in signature_params.items():
        if name == "self" or p.kind == p.VAR_KEYWORD:
            continue

        annot = p.annotation
        if annot is p.empty:
            annot = Any
        # case with type[nn.Module] or callable
        else:
            annot = _replace_type_hints(annot)
        # Most models did not specify types for signal args, so we add them here
        if name in SIGNAL_ARGS_TYPES:
            annot = SIGNAL_ARGS_TYPES[name] | None

        fields[name] = (annot, p.default) if p.default is not p.empty else annot

    name = model_class.__name__
    model_config = pydantic.create_model(
        f"{name}Config",
        model_name_=(Literal[name], name),  # ty: ignore[invalid-type-form]
        _required_signal_args=(ClassVar[tuple[SigArgName, ...]], tuple(required)),
        __config__=pydantic.ConfigDict(
            arbitrary_types_allowed=True, extra=extra, validate_default=True
        ),
        __doc__=f"Pydantic config of model {model_class.__name__}\n\n{model_class.__doc__}",
        __base__=BaseBraindecodeModelConfig,
        __module__="braindecode.models.config",
        **fields,
    )
    return model_config


_CONFIG_SPECS: dict[str, tuple[str, list[SigArgName]]] = {
    f"{model_name}Config": (model_name, req)
    for model_name, req, _ in models_mandatory_parameters
}

__all__ = [
    "make_model_config",
    "models_configs",
    "BraindecodeModelConfig",
    *_CONFIG_SPECS,
]


def __getattr__(name: str) -> Any:
    if name in _CONFIG_SPECS:
        model_name, req = _CONFIG_SPECS[name]
        cfg = make_model_config(_get_model_class(model_name), req)
        globals()[name] = cfg
        return cfg
    if name == "models_configs":
        configs = [
            globals()[cfg_name] if cfg_name in globals() else __getattr__(cfg_name)
            for cfg_name in _CONFIG_SPECS
        ]
        globals()[name] = configs
        return configs
    if name == "BraindecodeModelConfig":
        all_configs = (
            globals()["models_configs"]
            if "models_configs" in globals()
            else __getattr__("models_configs")
        )
        union_cfg = Annotated[
            Union[tuple(all_configs)],  # ty: ignore[invalid-type-form]
            pydantic.Field(
                discriminator="model_name_",
                description="Braindecode model configuration",
            ),
        ]
        globals()[name] = union_cfg
        return union_cfg
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    models_configs: list[type[BaseBraindecodeModelConfig]]
    BraindecodeModelConfig: Any
