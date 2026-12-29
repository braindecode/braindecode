# Authors: Robin Schirrmeister <robintibor@gmail.com>
#          Hubert Banville <hubert.jbanville@gmail.com>
#          Julien Gadonneix <juliengado.2001@gmail.com>
#
# License: BSD (3-clause)
import inspect
import sys
import warnings
from collections.abc import Callable as CallableABC
from copy import deepcopy
from functools import lru_cache, wraps
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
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

if TYPE_CHECKING:
    import pandas as pd

    from ._summary import get_summary_table as get_summary_table

    _summary_table: pd.DataFrame
else:  # hidden from checkers so misspelled names stay errors

    def __getattr__(name):
        if name == "models_dict":
            if not _models_dict:
                _init_models_dict()
            return _models_dict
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


def pop_deprecated_init_kwargs(
    cls: type,
    kwargs: dict[str, Any],
    *,
    owner_name: str | None = None,
    explicit_keys: set[str] | None = None,
    hub_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec = getattr(cls, "_deprecated_init_kwargs", None)
    if not spec:
        return {}
    removed_in, aliases = spec
    owner = owner_name or cls.__name__
    active = explicit_keys if explicit_keys is not None else set(kwargs)
    moved: dict[str, Any] = {}
    for old, new in aliases.items():
        if old not in kwargs:
            continue
        val = kwargs.pop(old)
        active.discard(old)
        if val is None:
            if hub_cfg is not None:
                hub_cfg.pop(old, None)
            continue
        if new in active:
            raise TypeError(f"{owner} got both {old!r} (deprecated) and {new!r}.")
        warnings.warn(
            f"{owner}({old}=...) is deprecated and will be removed in "
            f"braindecode {removed_in}; pass {new}=... instead.",
            FutureWarning,
            stacklevel=3,
        )
        kwargs[new] = moved[new] = val
        active.add(new)
        if hub_cfg is not None and old in hub_cfg:
            hub_cfg[new] = hub_cfg.pop(old)
    return moved


def track_model_init_kwargs(cls) -> None:
    """Instrument a model class so constructor kwargs are checked and tracked."""
    init = cls.__init__
    if getattr(init, "_braindecode_tracks_init_kwargs", False):
        return

    init_signature = inspect.signature(init)
    accepts_channel_strategy = "channel_strategy" in init_signature.parameters or any(
        p.kind is p.VAR_KEYWORD for p in init_signature.parameters.values()
    )

    from braindecode.models._deprecations import _apply_deprecated_init_flags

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
        dep_aliases = getattr(cls, "_deprecated_init_kwargs", (None, {}))[1]
        hub_cfg = getattr(self, "_hub_mixin_config", None) if outermost else None
        bound.arguments.update(
            pop_deprecated_init_kwargs(
                cls,
                kwargs,
                owner_name=type(self).__name__,
                explicit_keys=explicit_keys,
                hub_cfg=hub_cfg if isinstance(hub_cfg, dict) else None,
            )
        )
        # Reached through super(): the subclass already captured its own kwargs,
        # and this parent sees only the ones the subclass forwards.
        if not outermost:
            return init(self, *args, **kwargs)

        captured_kwargs = {}
        for name, param in init_signature.parameters.items():
            if name == "self" or name in dep_aliases or name not in bound.arguments:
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
        _apply_deprecated_init_flags(self)

    setattr(wrapped, "_braindecode_tracks_init_kwargs", True)
    cls.__init__ = wrapped


def build_model_config(model: nn.Module) -> dict:
    """Build a JSON-serializable config dict from a model instance.

    Prefers ``_hub_mixin_config`` when available (it uses Hub coders to
    encode custom types like ``functools.partial``). Otherwise reuses the
    ``__init__`` keyword arguments captured at construction time.

    Parameters
    ----------
    model : EEGModuleMixin
        The model instance.

    Returns
    -------
    dict
        All ``__init__`` parameters, JSON-serializable.
    """
    hub_config = getattr(model, "_hub_mixin_config", None)
    if hub_config is not None:
        config = dict(hub_config)
    else:
        init_kwargs = getattr(model, "_braindecode_init_kwargs", None)
        if init_kwargs is None:
            raise RuntimeError(
                f"{type(model).__name__} was instantiated without captured init kwargs; "
                "cannot build a reliable config."
            )

        config = {}
        for name, val in deepcopy(init_kwargs).items():
            if name == "chs_info":
                continue
            val = _numpy_scalars_to_python(val)
            if isinstance(val, type):
                val = f"{val.__module__}.{val.__qualname__}"
            elif not _is_jsonable(val):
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

    # Plain getattr over every public name: a model that fails to import raises here.
    found = {}
    for name in sorted(models._LAZY):
        obj = getattr(models, name)
        is_model = inspect.isclass(obj) and issubclass(obj, EEGModuleMixin)
        if is_model and obj is not EEGModuleMixin:
            found[name] = obj
    # One update() publishes every entry at once, so no thread sees a partial dict.
    _models_dict.update(found)


def _get_model_class(model_name: str):
    """Return the model class registered under ``model_name``.

    Looks the name up in :data:`models_dict` (e.g. for skorch wrappers and
    pydantic configs).

    Parameters
    ----------
    model_name : str
        Name of the model class to retrieve.

    Returns
    -------
    type
        The model class registered under ``model_name``.

    Raises
    ------
    ValueError
        If ``model_name`` is not a registered model.
    """
    registry = sys.modules[__name__].models_dict  # also honours a patched models_dict
    if model_name in registry:
        return registry[model_name]
    raise ValueError(f"Unknown model name {model_name!r}.")


@lru_cache(maxsize=1)
def _fixture_montage_chs() -> tuple[tuple[str, tuple[float, ...]], ...]:
    """Read the distinct EEG positions of the 10-05 montage for model examples.

    Each entry pairs a channel name with a 12-value MNE location. The first
    three values are head coordinates in metres, and the remaining values
    are zero. The first name at each position takes precedence over its
    legacy aliases (T3, T4, T5 and T6).

    The montage is ``colin27_1005``, named ``standard_1005`` before MNE 1.13
    (see :func:`braindecode.util.resolve_montage_name`). It is loaded on the
    first call and cached, so that importing ``braindecode`` never reads the
    montage file nor risks a montage-name deprecation warning.

    Returns
    -------
    tuple of (str, tuple of float)
        ``(ch_name, loc)`` for the 339 distinct channels of the montage.
    """
    import mne

    from braindecode.util import resolve_montage_name

    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    info = mne.create_info(montage.ch_names, 1.0, "eeg")
    info.set_montage(montage)
    chs = []
    seen = set()
    for ch in info["chs"]:
        position = tuple(np.round(ch["loc"][:3], 6).tolist())
        if position in seen:  # legacy alias of a channel listed before
            continue
        seen.add(position)
        loc = np.zeros(12)
        loc[:3] = ch["loc"][:3]
        chs.append((ch["ch_name"], tuple(loc.tolist())))
    return tuple(chs)


def _draw_chs_info(n_chans: int, rng: np.random.Generator) -> list[dict]:
    """Sample EEG channel names and their head positions without replacement.

    Parameters
    ----------
    n_chans : int
        Number of distinct channels to draw.
    rng : numpy.random.Generator
        Source of the draw. Same state, same channels.

    Returns
    -------
    list of dict
        ``{"ch_name": str, "kind": "eeg", "loc": ndarray of 12 floats}``.

    Raises
    ------
    ValueError
        If the montage has fewer than ``n_chans`` channels.
    """
    montage_chs = _fixture_montage_chs()
    if n_chans > len(montage_chs):
        raise ValueError(
            f"Cannot draw {n_chans} distinct channels from a montage of "
            f"{len(montage_chs)} channels; pass chs_info explicitly."
        )
    return [
        {
            "ch_name": montage_chs[i][0],
            "kind": "eeg",
            "loc": np.array(montage_chs[i][1]),
        }
        for i in rng.choice(len(montage_chs), size=n_chans, replace=False)
    ]


def _canonical_example_channels(channels) -> list[dict]:
    """Give canonical model channels the 12-value location used in the public examples."""
    result = []
    for ch in channels:
        loc = np.zeros(12)
        loc[:3] = ch["loc"][:3]
        result.append(
            {"ch_name": ch["ch_name"], "kind": ch["kind"], "loc": loc.tolist()}
        )
    return result


def _get_labram_chs_info() -> list[dict]:
    # Import when the example is requested to avoid the model/base import cycle.
    from braindecode.models.labram import LABRAM_TARGET_CHS_INFO

    return _canonical_example_channels(LABRAM_TARGET_CHS_INFO)


def _get_bendr_chs_info() -> list[dict]:
    # Lazy import for the same model/base import cycle as LaBraM.
    from braindecode.models.bendr import BENDR_TARGET_CHS_INFO

    return _canonical_example_channels(BENDR_TARGET_CHS_INFO)


# FreeSurfer's left-hemisphere Desikan-Killiany cortical gyri occupy the
# contiguous id block 1000-1035 of its bundled colour table (the right
# hemisphere mirrors it 1000 ids higher). DKT drops five of these 36 ids:
# 1000 (``unknown``) and 1004 (``corpuscallosum``) are not cortical parcels,
# and 1001 (``bankssts``), 1032 (``frontalpole``), 1033 (``temporalpole``) are
# the three gyri whose boundaries the DKT protocol could not define reliably,
# so they were folded into their neighbours. These are FreeSurfer *ids*, not
# parcel names, so the exclusion needs no name vocabulary.
_DK_LH_CORTICAL_IDS = range(1000, 1036)
_DKT_EXCLUDED_IDS = frozenset({1000, 1001, 1004, 1032, 1033})

# Aseg subcortical structures get a ``Left-``/``Right-`` id pair for every
# lateralized entry; DKT keeps the structures whose left id falls in 10-18
# and that have a ``Right-`` counterpart elsewhere in the table. The 3rd/4th
# ventricles and the brain stem fall in that id range too but have no
# ``Right-`` counterpart, so this test excludes them by structure, not by
# typing their names.
_ASEG_LH_IDS = range(10, 19)

# MAPA's released region embedding orders the six kept aseg structures as
# Hippocampus, Amygdala, Caudate, Putamen, Pallidum, Thalamus-Proper. That is
# neither ascending-id order (Thalamus, Caudate, Putamen, Pallidum,
# Hippocampus, Amygdala) nor alphabetical order (Amygdala, Caudate,
# Hippocampus, Pallidum, Putamen, Thalamus-Proper): no table MNE ships
# encodes it. It is the one piece of metadata this helper cannot derive --
# confirmed only by the released checkpoint, via the state-dict transplant in
# ``test_mapa_released_checkpoint_reproduces_the_reference_features`` -- so it
# is kept as a permutation of *positions* in the alphabetically-sorted,
# MNE-derived set below, never as a list of structure names.
_ASEG_SLOT_PERMUTATION: tuple[int, ...] = (2, 0, 1, 4, 3, 5)


def dkt_region_slots() -> tuple[str, ...]:
    """FreeSurfer DKT region names in MAPA's released embedding slot order.

    The 62 hemisphere-qualified cortical parcels come first (left hemisphere,
    then right, each alphabetically sorted), then the 12 subcortical
    structures (left, then right, in the released, non-alphabetical order --
    see ``_ASEG_SLOT_PERMUTATION``). Every name comes straight out of
    :func:`mne.read_freesurfer_lut`, MNE's bundled FreeSurfer colour table
    (no download); braindecode contributes only the id-based selection rule
    and the slot order, never a hand-typed name list.

    Returns
    -------
    tuple of str
        The 74 region names, index ``i`` being embedding slot ``i``.
    """
    import mne

    lut, _ = mne.read_freesurfer_lut()
    cortical = sorted(
        name.removeprefix("ctx-lh-")
        for name, id_ in lut.items()
        if id_ in _DK_LH_CORTICAL_IDS and id_ not in _DKT_EXCLUDED_IDS
    )
    aseg_lh_alpha = sorted(
        name.removeprefix("Left-")
        for name, id_ in lut.items()
        if id_ in _ASEG_LH_IDS
        and name.startswith("Left-")
        and f"Right-{name.removeprefix('Left-')}" in lut
    )
    aseg = tuple(aseg_lh_alpha[i] for i in _ASEG_SLOT_PERMUTATION)
    return (
        tuple(f"ctx-lh-{parcel}" for parcel in cortical)
        + tuple(f"ctx-rh-{parcel}" for parcel in cortical)
        + tuple(f"Left-{structure}" for structure in aseg)
        + tuple(f"Right-{structure}" for structure in aseg)
    )


def _dance_signal_params() -> dict[str, Any]:
    """DANCE signal parameters, deferred as their channels come from a montage.

    19 distinct real channels, drawn with a fixed seed: the same channels on
    every call, whatever the order of the tests.
    """
    return {
        "n_chans": 19,
        # 1 s @ 200 Hz: CPU float16/bfloat16 dilated convolutions take a
        # scalar path, so 32 s windows took 25 min per dtype case.
        "n_times": 200,
        "sfreq": 200.0,
        "input_window_seconds": 1.0,
        "n_outputs": 4,
        "chs_info": _draw_chs_info(19, np.random.default_rng(19)),
        # 6 of 10 convolution blocks (dilation 97 is the first to skip taps
        # that only read padding), 1 of 6 Perceiver and 1 of 4 decoder blocks
        "conv_depth": 6,
        "perceiver_depth": 1,
        "decoder_depth": 1,
    }


def _fnirs_chs_info(n_pairs: int, interleaved: bool = False) -> list[dict]:
    """Stacked HbO then HbR channels of ``n_pairs`` source-detector pairs 3 cm
    apart on an 8 cm ring (metres), named as MNE names them (``"S1_D1 hbo"``),
    with the source and detector in ``loc[3:9]`` as MNE stores them;
    ``interleaved=True`` gives MNE's ``[HbO_1, HbR_1, ...]`` order."""
    chs = []
    for kind in ("hbo", "hbr"):
        for i in range(n_pairs):
            src = np.array([0.08 * np.cos(i), 0.08 * np.sin(i), 0.05])
            det = src + np.array([0.03, 0.0, 0.0])
            loc = np.concatenate([(src + det) / 2, src, det, np.zeros(3)])
            chs.append({"ch_name": f"S{i + 1}_D{i + 1} {kind}", "loc": loc})
    if interleaved:
        chs = [ch for pair in zip(chs[:n_pairs], chs[n_pairs:]) for ch in pair]
    return chs


_barista_rng = np.random.default_rng(12)

# Braindecode exports these ordered triples. Config generation reads the name
# and required signal arguments. The third field supplies example constructor
# arguments for models that use different settings from the default example
# (``default_signal_params`` in the test package); for the largest models it
# also shrinks the architecture to keep CI small, so it is not the released
# configuration (covered by ``test_pretrained_compat``).
models_mandatory_parameters: list[
    tuple[str, list[SigArgName], dict[str, Any] | Callable[[], dict[str, Any]] | None]
] = [
    ("ATCNet", ["n_chans", "n_outputs", "n_times"], None),
    # 2 of the 22 released blocks (118.6M -> 10.9M parameters), here and below:
    # fewer identical blocks, every tensor keeps its released shape.
    (
        "AXON",
        ["chs_info", "n_outputs"],
        {"sfreq": 200.0, "n_times": 1000, "depth": 2},
    ),
    (
        "Pratibha2",
        ["chs_info", "n_outputs"],
        {"sfreq": 200.0, "n_times": 1000, "depth": 2},  # 2 of 22 blocks
    ),
    (
        "BaRISTA",
        ["chs_info", "n_outputs", "n_times"],
        {
            # 3 s at the paper's 2048 Hz, i.e. 12 patches of 512 samples.
            "n_times": 6144,
            "sfreq": 2048.0,
            # Intracranial positions, in metres as MNE stores them, so that the
            # default coordinate-scale spatial encoding gets distinct bins.
            "chs_info": [
                {
                    "ch_name": f"E{i + 1}",
                    "kind": "seeg",
                    "loc": np.concatenate(
                        [0.06 * (2 * _barista_rng.random(3) - 1), np.zeros(9)]
                    ),
                }
                for i in range(8)
            ],
        },
    ),
    ("BDTCN", ["n_chans", "n_outputs"], None),
    ("Deep4Net", ["n_chans", "n_outputs", "n_times"], None),
    ("DeepSleepNet", ["n_chans", "n_outputs", "n_times"], None),
    ("EEGConformer", ["n_chans", "n_outputs", "n_times"], None),
    ("EEGCLIP", ["n_chans", "n_outputs", "n_times"], None),
    ("EEGInceptionERP", ["n_chans", "n_outputs", "n_times", "sfreq"], None),
    ("EEGInceptionMI", ["n_chans", "n_outputs", "n_times", "sfreq"], None),
    ("EEGITNet", ["n_chans", "n_outputs", "n_times"], None),
    ("EEGNet", ["n_chans", "n_outputs", "n_times"], None),
    ("EEGPT", ["n_chans", "n_outputs", "n_times", "chs_info"], None),
    ("ShallowFBCSPNet", ["n_chans", "n_outputs", "n_times"], None),
    (
        "SleepStagerBlanco2020",
        ["n_chans", "n_outputs", "n_times"],
        {"n_chans": 4},  # n_chans dividable by n_groups=2
    ),
    ("SleepStagerChambon2018", ["n_chans", "n_outputs", "n_times", "sfreq"], None),
    (
        "SleepFM",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {"n_chans": 3, "n_times": 640, "sfreq": 128.0},
    ),
    (
        "SleepFMStager",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {"n_chans": 3, "n_times": 640, "sfreq": 128.0},
    ),
    (
        "AttnSleep",
        ["n_outputs", "n_times", "sfreq"],
        {
            "sfreq": 100.0,
            "n_times": 3000,
            "chs_info": [{"ch_name": "C1", "kind": "eeg"}],
        },
    ),  # 1 channel
    ("TIDNet", ["n_chans", "n_outputs", "n_times"], None),
    ("USleep", ["n_chans", "n_outputs", "n_times", "sfreq"], {"sfreq": 128.0}),
    ("BIOT", ["n_chans", "n_outputs", "sfreq", "n_times"], None),
    # The default 1000 samples leave 1 STFT frame; the centre pooling needs 10.
    (
        "BrainBERT",
        ["n_chans", "n_outputs", "n_times"],
        {"n_times": 2048, "sfreq": 2048.0},  # the pretraining rate, 1 s windows
    ),
    ("PopulationTransformer", ["n_chans", "n_outputs", "n_times"], None),
    (
        "DuIN",
        ["n_chans", "n_outputs", "n_times"],
        {"n_times": 3000, "sfreq": 1000.0},  # the downstream 3 s windows at 1 kHz
    ),
    ("AttentionBaseNet", ["n_chans", "n_outputs", "n_times"], None),
    (
        "Labram",
        ["chs_info", "n_outputs", "n_times"],
        # Callable: Labram requires the exact 128-ch canonical order; deferred to
        # avoid a circular import (util.py is loaded by base.py before labram.py).
        lambda: {"chs_info": _get_labram_chs_info()},
    ),
    ("EEGSimpleConv", ["n_chans", "n_outputs", "sfreq"], None),
    ("SPARCNet", ["n_chans", "n_outputs", "n_times"], None),
    ("ContraWR", ["n_chans", "n_outputs", "sfreq", "n_times"], {"sfreq": 200.0}),
    ("EEGNeX", ["n_chans", "n_outputs", "n_times"], None),
    (
        "EEGX",
        ["n_outputs"],
        lambda: {
            "chs_info": [
                {"ch_name": name, "kind": "eeg"}
                for name in _get_model_class("EEGX").EPOC_CHANNELS
            ],
            "n_times": 256,
            "sfreq": 128.0,
        },
    ),
    ("EEGSym", ["chs_info", "n_chans", "n_outputs", "n_times", "sfreq"], None),
    ("TSception", ["n_chans", "n_outputs", "n_times", "sfreq"], {"sfreq": 200.0}),
    ("EEGTCNet", ["n_chans", "n_outputs", "n_times"], None),
    (
        "TCCNet",
        ["n_chans", "n_outputs"],
        # NinaPro DB1: 10 channels at 100 Hz. TCCNet takes whole gestures of
        # any length; 300 samples is only a test length.
        {"n_chans": 10, "n_times": 300, "sfreq": 100.0},
    ),
    (
        "CareSleepNet",
        ["n_chans", "n_outputs", "n_times"],
        # 20 sleep epochs of 300 samples (3 s at 100 Hz) keep the tests small;
        # the reference uses 30 s epochs, n_times=60000. 1 EEG + 2 EOG channels.
        {"n_times": 6000, "sfreq": 100.0},
    ),
    (
        "LSeqSleepNet",
        ["n_chans", "n_outputs", "n_times"],
        # One complete block for shared tests. The reference uses ten.
        {"n_chans": 1, "n_times": 60000, "sfreq": 100.0},
    ),
    (
        "SeqSleepNet",
        ["n_chans", "n_outputs", "n_times"],
        {"n_times": 6000, "sfreq": 100.0},
    ),
    (
        "SleepTransformer",
        ["n_chans", "n_outputs", "n_times"],
        {"n_chans": 1, "n_times": 6000, "sfreq": 100.0},
    ),
    (
        "CoReSleep",
        ["n_chans", "n_outputs", "n_times"],
        {"n_chans": 2, "n_times": 6000, "sfreq": 100.0},
    ),
    ("SyncNet", ["n_chans", "n_outputs", "n_times"], None),
    ("MSVTNet", ["n_chans", "n_outputs", "n_times"], None),
    ("NICE", ["n_chans", "n_outputs", "n_times"], None),
    ("ATMS", ["n_chans", "n_outputs", "n_times"], None),
    ("EEGMiner", ["n_chans", "n_outputs", "n_times", "sfreq"], {"sfreq": 200.0}),
    ("CTNet", ["n_chans", "n_outputs", "n_times"], None),
    ("MSCFormer", ["n_chans", "n_outputs", "n_times"], None),
    ("ResBiLSTM", ["n_chans", "n_outputs", "n_times"], None),
    ("TMSANet", ["n_chans", "n_outputs", "n_times"], None),
    ("TCFormer", ["n_chans", "n_outputs", "n_times"], None),
    ("SincShallowNet", ["n_chans", "n_outputs", "n_times", "sfreq"], {"sfreq": 250.0}),
    ("SCCNet", ["n_chans", "n_outputs", "n_times", "sfreq"], {"sfreq": 200.0}),
    ("SignalJEPA", ["chs_info"], None),
    ("SignalJEPA_Contextual", ["chs_info", "n_times", "n_outputs"], None),
    ("SignalJEPA_PostLocal", ["n_chans", "n_times", "n_outputs"], None),
    ("SignalJEPA_PreLocal", ["n_chans", "n_times", "n_outputs"], None),
    ("FBCNet", ["n_chans", "n_outputs", "n_times", "sfreq"], {"sfreq": 200.0}),
    ("FBMSNet", ["n_chans", "n_outputs", "n_times", "sfreq"], {"sfreq": 200.0}),
    (
        "MetaNeuromotorHand",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {
            "n_chans": 16,
            "n_times": 32000,
            "sfreq": 2000.0,
            "input_window_seconds": 16.0,
            "n_outputs": 100,
        },
    ),
    (
        "EMG2QwertyNet",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {
            "n_chans": 32,
            "n_times": 8000,
            "sfreq": 2000.0,
            "input_window_seconds": 4.0,
            "n_outputs": 99,
        },
    ),
    (
        "VEMG2Pose",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {
            "n_chans": 16,
            "n_times": 11790,
            "sfreq": 2000.0,
            "input_window_seconds": 5.895,
            "n_outputs": 20,
        },
    ),
    (
        "NeuroPose",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {
            "n_chans": 16,
            "n_times": 10000,
            "sfreq": 2000.0,
            "input_window_seconds": 5.0,
            "n_outputs": 20,
        },
    ),
    (
        "SensingDynamics",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {
            "n_chans": 16,
            "n_times": 480,
            "sfreq": 2000.0,
            "input_window_seconds": 480 / 2000.0,
            "n_outputs": 20,
        },
    ),
    (
        "TinyMyo",
        ["n_chans", "n_outputs", "n_times"],
        {
            # The pretraining windows: 1000 samples at 2000 Hz
            "n_chans": 8,
            "n_times": 1000,
            "sfreq": 2000.0,
            "input_window_seconds": 0.5,
            # 2 of the 8 released blocks; 2 heads also split the
            # embed_dim=128 of the embedding test into even widths
            "depth": 2,
            "num_heads": 2,
        },
    ),
    ("FBLightConvNet", ["n_chans", "n_outputs", "n_times", "sfreq"], {"sfreq": 200.0}),
    ("IFNet", ["n_chans", "n_outputs", "n_times", "sfreq"], {"sfreq": 200.0}),
    ("PBT", ["n_chans", "n_outputs", "n_times"], None),
    ("SSTDPN", ["n_chans", "n_outputs", "n_times", "sfreq"], None),
    ("BrainModule", ["n_chans", "n_outputs", "n_times", "sfreq"], None),
    ("Brant", ["n_chans", "n_outputs", "n_times", "sfreq"], None),
    # 3072 samples, the pretrained length: 12 s at 256 Hz or 3 s at 1024 Hz
    ("EpiNT", ["n_chans", "n_outputs", "n_times"], {"n_times": 3072, "sfreq": 256.0}),
    (
        "BENDR",
        ["n_chans", "n_outputs", "n_times"],
        # Callable: BENDR now requires chs_info to match BENDR_CHANNEL_ORDER
        # when supplied; deferred to avoid a circular import (util.py is loaded
        # by base.py before bendr.py).
        lambda: {
            "chs_info": _get_bendr_chs_info(),
            # 1M parameters instead of the released 157M (5.2 GB to script).
            "encoder_h": 64,
            "contextualizer_hidden": 128,
            "transformer_layers": 2,
        },
    ),
    ("LUNA", ["n_chans", "n_times", "n_outputs"], None),
    (
        "MAPA",
        ["chs_info", "n_outputs", "n_times"],
        {
            # 1 s at the paper's 2048 Hz, i.e. 32 frames of the 32 Hz clock.
            "n_times": 2048,
            "sfreq": 2048.0,
            # Clinical sEEG labels, which MAPA reads the array and the contact
            # number off: two arrays of unequal length.
            "chs_info": [
                {"ch_name": name, "kind": "seeg"}
                for name in ("LA1", "LA2", "LA5", "LB3", "LB7")
            ],
        },
    ),
    ("SAMBA", ["chs_info", "n_outputs"], {"n_times": 128, "sfreq": 128.0}),
    ("MEDFormer", ["n_chans", "n_outputs", "n_times"], None),
    ("MEGGPT", ["n_chans", "n_outputs"], None),
    ("MIRepNet", ["n_chans", "n_outputs"], None),
    (
        "TFMTokenizer",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {"sfreq": 200.0, "n_times": 1000},
    ),
    ("STEEGFormer", ["n_chans", "n_outputs", "n_times"], None),
    # 1 s of the 128 Hz low-frequency stream
    (
        "CORTEG",
        ["chs_info", "n_outputs", "n_times"],
        # 2 of 8 blocks; the high-gamma stream merges at the last one
        {"n_times": 128, "sfreq": 128.0, "depth": 2, "n_merge_blocks": 1},
    ),
    (
        "MVPFormer",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {"sfreq": 100.0, "n_times": 2000},
    ),
    (
        "REVE",
        ["n_times", "n_outputs", "n_chans", "chs_info"],
        {
            "sfreq": 200.0,
            "n_chans": 19,
            "n_times": 1_000,
            "depth": 2,  # 2 of 22 blocks
            "chs_info": [{"ch_name": f"E{i + 1}", "kind": "eeg"} for i in range(19)],
        },
    ),
    ("CBraMod", ["n_outputs"], {"n_chans": 3, "n_times": 1000}),
    (
        "CSBrain",
        ["n_outputs"],
        {"n_chans": 3, "n_times": 1000, "head_hidden_dim": 800},
    ),
    (
        "CodeBrain",
        ["n_chans", "n_outputs", "n_times"],
        # 5 patches; test_foundation_models runs the pretraining 19 x 6000 geometry
        {"n_chans": 19, "n_times": 1000},
    ),
    ("DGCNN", ["n_chans", "n_outputs", "n_times", "chs_info"], None),
    ("GCNsNet", ["n_chans", "n_outputs", "n_times"], None),
    ("BrainOmni", ["chs_info", "n_outputs", "n_times", "sfreq"], None),
    # 10 s at 200 Hz, the EEG windows of the release: 19 x 32 tokens
    (
        "BrainOF",
        ["n_chans", "n_outputs", "n_times"],
        {"n_chans": 19, "n_times": 2000, "sfreq": 200.0},
    ),
    # 0.5 s at 250 Hz, the pretraining window
    (
        "BBL",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {"n_times": 125, "sfreq": 250.0},
    ),
    ("BrainTokenizer", ["chs_info", "n_times", "sfreq"], None),
    ("LISA", ["chs_info", "n_outputs"], None),
    (
        "MEGXL",
        ["chs_info", "n_outputs", "n_times"],
        # 10 s at the released 50 Hz (42 tokens); 2 of the 8 released blocks.
        {"sfreq": 50.0, "n_times": 500, "n_layers": 2},
    ),
    (
        "DIVER1",
        ["chs_info", "n_outputs", "n_times"],
        {"sfreq": 500.0},
    ),
    ("EEGDINO", ["n_chans", "n_outputs", "n_times"], None),
    (
        "NeuroRVQ",
        ["n_chans", "n_outputs", "n_times", "sfreq"],
        {
            "n_chans": 3,
            "n_times": 600,
            "sfreq": 200.0,
            "chs_info": [
                {"ch_name": name, "kind": "eeg"} for name in ("F3", "F4", "Cz")
            ],
        },
    ),
    (
        "NeuroRVQTokenizer",
        ["n_chans", "n_outputs", "n_times", "sfreq", "chs_info"],
        {
            "n_chans": 3,
            "n_times": 200,
            "sfreq": 200.0,
            "encoder_depth": 2,  # 2 of the 12 released encoder blocks
            "decoder_depth": 2,  # 2 of the 3 released decoder blocks
            "chs_info": [
                {"ch_name": name, "kind": "eeg"} for name in ("F3", "F4", "Cz")
            ],
        },
    ),
    (
        "DANCE",
        ["n_outputs", "n_chans", "n_times", "sfreq", "chs_info"],
        _dance_signal_params,
    ),
    (
        "ZUNA",
        ["chs_info", "n_outputs", "n_times"],
        {
            "n_times": 256,  # 1 s: 8 patches per channel
            "sfreq": 256.0,
            "input_window_seconds": 1.0,
            # 0.4M parameters instead of the released 172M: scripting and
            # serializing the full model took 5.6 GB per test worker.
            "dim": 128,
            "n_layers": 2,
            "n_heads": 2,
        },
    ),
    (
        "SeizureTransformer",
        ["n_chans", "n_outputs", "n_times"],
        {
            "n_chans": 19,
            "n_times": 1024,  # 4 s @ 256 Hz
            "sfreq": 256.0,
            "n_layers": 2,  # 2 of 8 Transformer layers
        },
    ),
    (
        "DeepSOZ",
        ["n_chans", "n_outputs"],
        # 10 one-second tokens of the released model's 19 channels at 256 Hz
        {"n_chans": 19, "n_times": 2560, "sfreq": 256.0},
    ),
    (
        "UniversalBrainModel",
        ["n_chans", "n_outputs"],
        {"sfreq": 200.0, "n_layers": 1},
    ),
    ("Guetschel2026", ["chs_info", "n_outputs", "n_times"], {"sfreq": 200.0}),
    (
        "FNIRSNet",
        ["n_chans", "n_outputs", "n_times"],
        {"n_chans": 4, "n_times": 60, "sfreq": 5.0},
    ),
    (
        "FNIRSCNN1D",
        ["n_chans", "n_outputs"],
        {"n_chans": 4, "n_times": 60, "sfreq": 5.0},
    ),
    (
        "FNIRS4D",
        ["n_chans", "n_outputs", "n_times"],
        lambda: {"chs_info": _fnirs_chs_info(2), "n_times": 60, "sfreq": 5.0},
    ),
    (
        "FNIRST",
        ["n_chans", "n_outputs", "n_times"],
        # 5 pairs: the authors' spatial kernel spans 5 HbO/HbR pairs
        lambda: {"chs_info": _fnirs_chs_info(5), "n_times": 60, "sfreq": 5.0},
    ),
    (
        "FNIRSPreT",
        ["n_chans", "n_outputs", "n_times"],
        # 5 pairs: the authors' spatial kernel spans 5 HbO/HbR pairs
        lambda: {"chs_info": _fnirs_chs_info(5), "n_times": 60, "sfreq": 5.0},
    ),
    (
        "GeoNIRS",
        ["chs_info", "n_outputs", "n_times"],
        lambda: {"chs_info": _fnirs_chs_info(2), "n_times": 150, "sfreq": 5.0},
    ),
    (
        "MtReNIRS",
        ["chs_info", "n_outputs", "n_times"],
        lambda: {"chs_info": _fnirs_chs_info(2), "n_times": 100, "sfreq": 10.0},
    ),
    (
        "JungMAE",
        ["n_chans", "n_outputs", "n_times"],
        lambda: {"chs_info": _fnirs_chs_info(2), "n_times": 150, "sfreq": 5.0},
    ),
]


def _modalities(cell: str) -> set[str]:
    """The modalities of a ``summary.csv`` Modality cell, such as ``"EEG, iEEG"``."""
    return {m.strip() for m in cell.split(",")}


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
