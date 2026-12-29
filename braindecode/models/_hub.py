# Authors: Pierre Guetschel
#          Maciej Sliwowski
#
# License: BSD-3
"""Hugging Face Hub serialization, safetensors, and model-card mixin for Braindecode."""

from __future__ import annotations

import contextvars
import functools
import importlib.util
import json
import logging
import sys
import warnings
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Annotated, Any, Optional, Self, Union

import numpy as np
import torch
from torch.nn.parameter import UninitializedParameter

from braindecode.models.util import (
    _numpy_scalars_to_python,
    build_model_config,
    pop_deprecated_init_kwargs,
    resolve_config_type,
    resolve_type_kwargs,
)
from braindecode.version import __version__

if TYPE_CHECKING:
    import huggingface_hub


HAS_HF_HUB = (
    sys.modules["huggingface_hub"] is not None
    if "huggingface_hub" in sys.modules
    else importlib.util.find_spec("huggingface_hub") is not None
)
log = logging.getLogger(__name__)

# Set while from_pretrained runs: load_state_dict then records on the model
# which parameters came from the checkpoint (``_pretrained_provenance``).
_RECORD_LOADED_KEYS = contextvars.ContextVar("_RECORD_LOADED_KEYS", default=False)

# __init__ args that from_pretrained fills from config.json when not given.
_GEOMETRY_KWARGS = (
    "n_outputs",
    "n_chans",
    "chs_info",
    "n_times",
    "input_window_seconds",
    "sfreq",
)

_HF_INSTALL_HINT = (
    "requires the `huggingface_hub` package. "
    "Install with: pip install 'braindecode[hub]'"
)


def _init_hub_subclass(hf_hub, cls: type) -> None:
    """Initialize ``PyTorchModelHubMixin`` metadata on ``cls`` and its subclasses."""
    if "_hub_mixin_meta" in cls.__dict__ and "_hub_mixin_info" not in cls.__dict__:
        hf_hub.PyTorchModelHubMixin.__init_subclass__.__func__(
            cls, **dict(cls._hub_mixin_meta)
        )
        deprecated = cls.__dict__.get("_deprecated_init_kwargs")
        defaults = cls.__dict__.get("_hub_mixin_jsonable_default_values")
        if deprecated is not None and isinstance(defaults, dict):
            for old in deprecated[1]:
                defaults.pop(old, None)
    for sub in cls.__subclasses__():
        _init_hub_subclass(hf_hub, sub)


def _ensure_hub(cls: type, action: str):
    """Lazily attach ``PyTorchModelHubMixin`` on first Hub use."""
    if _BraindecodeHubMixin.__bases__ != (_BaseHubMixinStub,):
        hf_hub = sys.modules["huggingface_hub"]
        if "_hub_mixin_info" not in cls.__dict__:
            _init_hub_subclass(hf_hub, cls)
        return hf_hub
    base_flag = getattr(
        sys.modules.get("braindecode.models.base"), "HAS_HF_HUB", HAS_HF_HUB
    )
    if not (HAS_HF_HUB and base_flag):
        raise ImportError(f"{action} {_HF_INSTALL_HINT}")
    import huggingface_hub as hf_hub

    _BraindecodeHubMixin.__bases__ = (hf_hub.PyTorchModelHubMixin,)
    _init_hub_subclass(hf_hub, _BraindecodeHubMixin)
    return hf_hub


def _validate_weights_filename(filename):
    """Accept portable relative weight paths, including nested subfolders."""
    if (
        not isinstance(filename, str)
        or not filename
        or "\x00" in filename
        or "\\" in filename
        or PurePosixPath(filename).is_absolute()
        or PureWindowsPath(filename).drive
        or any(part in ("", ".", "..") for part in filename.split("/"))
    ):
        raise ValueError("filename must be a relative weight path without traversal")


def _load_card_data(pretrained_model_name_or_path, **kwargs):
    """Metadata of a checkpoint's model card (``README.md``), or None.

    The card is read only where it is already on disk, with no network request
    of its own: in the checkpoint folder, or in the local Hugging Face cache
    (``cache_dir`` and ``revision`` as given to ``from_pretrained``). For a Hub
    checkpoint, ``from_pretrained`` downloads ``README.md`` with the weights
    (``huggingface_hub.snapshot_download``), unless ``local_files_only`` or
    ``HF_HUB_OFFLINE`` is set. When the card is not there, the result is None and
    the weights load as usual.
    """
    import huggingface_hub as hf_hub

    local_dir = Path(pretrained_model_name_or_path)
    if local_dir.is_dir():
        card = local_dir / "README.md"
        if not card.is_file():
            return None
    else:
        cached = hf_hub.try_to_load_from_cache(
            str(pretrained_model_name_or_path),
            "README.md",
            cache_dir=kwargs.get("cache_dir"),
            revision=kwargs.get("revision"),
        )
        # A path when cached; None, or a marker for "known absent", otherwise.
        if not isinstance(cached, str):
            return None
        card = Path(cached)
    import yaml

    try:
        return hf_hub.ModelCard.load(card, ignore_metadata_errors=True).data
    except yaml.YAMLError:  # an unparsable YAML header must not block the weights
        return None


def _checkpoint_source(pretrained_model_name_or_path, **kwargs):
    """Repository (or folder) and revision a checkpoint was loaded from.

    The commit is read from the local Hub cache, without network access.
    """
    source = str(pretrained_model_name_or_path)
    if Path(source).is_dir():
        return {"repo_id": source, "local": True}
    import huggingface_hub as hf_hub

    info = {"repo_id": source, "revision": kwargs.get("revision")}
    for filename in (
        kwargs.get("filename") or "model.safetensors",
        "pytorch_model.bin",
        "config.json",
    ):
        cached = hf_hub.try_to_load_from_cache(
            source,
            filename,
            cache_dir=kwargs.get("cache_dir"),
            revision=kwargs.get("revision"),
        )
        if isinstance(cached, str):
            snapshot = Path(cached).parent
            if snapshot.parent.name == "snapshots":
                info["commit"] = snapshot.name
                break
    return info


def _local_weights_path(model_id, filename):
    """Reject local weight paths (including symlinks) outside the model folder."""
    root = Path(model_id).resolve()
    path = (root / filename).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Weights file must resolve inside the model directory")
    return path


def _pretrained_summary(model) -> dict[str, Any]:
    """Display data shared by the text and notebook representations."""
    provenance = model.__dict__.get("_pretrained_provenance", {})
    loaded = provenance.get("loaded", set())
    # Tied parameters may be saved under only one of their names.
    loaded_ids = {
        id(p) for n, p in model.named_parameters(remove_duplicate=False) if n in loaded
    }
    unbuilt = [
        n for n, p in model.named_parameters() if isinstance(p, UninitializedParameter)
    ]
    rows, seen = [], set()
    for name, module in model.named_modules():
        params = [
            (n, p)
            for n, p in module.named_parameters(recurse=False)
            if id(p) not in seen and not isinstance(p, UninitializedParameter)
        ]
        seen.update(id(p) for _, p in params)
        if params:
            total = sum(p.numel() for _, p in params)
            count = sum(p.numel() for _, p in params if id(p) in loaded_ids)
            rows.append(
                (name or type(model).__name__, type(module).__name__, total, count)
            )
    total = sum(row[2] for row in rows)
    count = sum(row[3] for row in rows)
    datasets = getattr(model.card_data, "datasets", None) or []
    if isinstance(datasets, str):
        datasets = [datasets]
    geometry = {}
    for attr in ("n_chans", "n_times", "sfreq", "n_outputs"):
        val = model._signal_param(attr)
        if val is not None:
            geometry[attr] = val
    if hasattr(model, "channel_layer"):
        channels = model.channel_layer.chs_info
        geometry["n_chans"] = (
            len(channels) if channels is not None else "set at forward"
        )
    return dict(
        source=provenance,
        datasets=datasets,
        rows=rows,
        unbuilt=unbuilt,
        geometry=geometry,
        total=total,
        loaded=count,
        percent=100.0 if count == total else min(99.9, 100 * count / max(total, 1)),
        new=[name for name, _, n, k in rows if k < n],
    )


def _to_ndarray(val: Any) -> Any:
    return (
        np.asarray(val) if val is not None and not isinstance(val, np.ndarray) else val
    )


@functools.lru_cache(maxsize=1)
def _chs_info_adapter():
    import pydantic

    loc_field = Optional[
        Annotated[
            np.ndarray,
            pydantic.BeforeValidator(_to_ndarray),
            pydantic.PlainSerializer(
                lambda v: v.tolist(), return_type=list[float], when_used="json"
            ),
        ]
    ]
    item_model = pydantic.create_model(
        "_ChsInfoItem",
        __config__=pydantic.ConfigDict(arbitrary_types_allowed=True, extra="ignore"),
        ch_name=(str, ""),
        ch_type=(Optional[str], None),
        kind=(Optional[Union[str, int]], None),
        coil_type=(Optional[Union[str, int]], None),
        unit=(Optional[Union[str, int]], None),
        coord_frame=(Optional[Union[str, int]], None),
        cal=(Optional[float], None),
        range=(Optional[float], None),
        loc=(loc_field, None),
    )
    return pydantic.TypeAdapter(list[item_model])


def _serialize_chs_info(chs_info):
    """Serialize MNE channel info (``info["chs"]``) to JSON-compatible dicts."""
    if chs_info is None:
        return None
    adapter = _chs_info_adapter()
    return adapter.dump_python(
        adapter.validate_python(chs_info), mode="json", exclude_none=True
    )


def _deserialize_chs_info(chs_info_dict):
    """Deserialize JSON channel dicts back to MNE-compatible format."""
    if chs_info_dict is None:
        return None
    adapter = _chs_info_adapter()
    return adapter.dump_python(
        adapter.validate_python(chs_info_dict), mode="python", exclude_none=True
    )


def _warn_if_unloaded(cls, model, provenance):
    params = list(model.named_parameters(remove_duplicate=False))
    loaded = provenance.get("loaded") or set()
    # Tied parameters may be saved under only one of their names.
    loaded_ids = {id(p) for n, p in params if n in loaded}
    # A new head is initialised here: only the rest must load.
    body = [n for n, _ in params if not n.startswith("final_layer.")]
    unloaded = [
        n
        for n, p in params
        if id(p) not in loaded_ids and not n.startswith("final_layer.")
    ]
    # Most of the body unloaded: the checkpoint is in another format.
    # A few fresh layers (Labram's fc_norm, CORTEG's channel_adapter)
    # are by design and stay silent.
    if 2 * len(unloaded) > len(body):
        more = ", ..." if len(unloaded) > 10 else ""
        warnings.warn(
            f"{len(unloaded)} of {len(params)} parameters of "
            f"{cls.__name__} were not loaded from "
            f"{provenance['repo_id']} (the checkpoint keys do not "
            f"match the model): {', '.join(unloaded[:10])}{more}",
            UserWarning,
            stacklevel=2,
        )


class _BaseHubMixinStub:
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__()

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Self:
        raise ImportError(f"{cls.__name__}.from_pretrained() {_HF_INSTALL_HINT}")

    def push_to_hub(self, *args: Any, **kwargs: Any) -> str:
        raise ImportError(f"{type(self).__name__}.push_to_hub() {_HF_INSTALL_HINT}")


_BaseHubMixin = _BaseHubMixinStub


class _BraindecodeHubMixin(_BaseHubMixinStub):
    """Lazy Hugging Face Hub serialization and safetensors mixin."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        cls._hub_mixin_meta = dict(kwargs)
        cls._hub_mixin_coders = dict(kwargs.get("coders") or {})
        bound = _BraindecodeHubMixin.__bases__ != (_BaseHubMixinStub,)
        super().__init_subclass__(**(kwargs if bound else {}))

    def save_pretrained(self, *args: Any, **kwargs: Any) -> Optional[str]:
        _ensure_hub(type(self), f"{type(self).__name__}.save_pretrained()")
        return super().save_pretrained(*args, **kwargs)

    def push_to_hub(self, *args: Any, **kwargs: Any) -> str:
        _ensure_hub(type(self), f"{type(self).__name__}.push_to_hub()")
        return super().push_to_hub(*args, **kwargs)

    def _save_pretrained(self, save_directory):
        """
        Save model configuration and weights to the Hub.

        This method is called by PyTorchModelHubMixin.push_to_hub() to save
        model-specific configuration alongside the model weights.

        Parameters
        ----------
        save_directory : str or Path
            Directory where the configuration should be saved.
        """
        base_flag = getattr(
            sys.modules.get("braindecode.models.base"), "HAS_HF_HUB", HAS_HF_HUB
        )
        if not (HAS_HF_HUB and base_flag):
            return

        cls = type(self)
        _ensure_hub(cls, f"{cls.__name__}._save_pretrained()")
        if (
            getattr(self, "_hub_mixin_config", None) is None
            and getattr(self, "_braindecode_init_kwargs", None) is not None
        ):
            self._hub_mixin_config = {
                **cls._hub_mixin_jsonable_default_values,
                **{
                    k: cls._encode_arg(v)
                    for k, v in self._braindecode_init_kwargs.items()
                    if self._is_jsonable(v)
                },
            }
        save_directory = Path(save_directory)

        config = build_model_config(self)
        config["braindecode_version"] = __version__

        # Save to config.json
        config_path = save_directory / "config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

        # Save model weights with standard Hub filename
        weights_path = save_directory / "pytorch_model.bin"
        torch.save(self.state_dict(), weights_path)

        # Also save in safetensors format using parent's implementation
        try:
            from safetensors.torch import _find_shared_tensors, _is_complete
        except ImportError as e:
            (save_directory / "model.safetensors").unlink(missing_ok=True)
            warnings.warn(
                f"Could not save model in safetensors format: {e}. "
                "Model weights saved in pytorch_model.bin instead.",
                stacklevel=2,
            )
            return

        state_dict = self.state_dict()
        incomplete = next(
            (
                shared
                for shared in _find_shared_tensors(state_dict)
                if not any(_is_complete(state_dict[name]) for name in shared)
            ),
            None,
        )
        if incomplete is not None:
            # Fall back to pytorch_model.bin, and drop the model.safetensors of a
            # previous save, which would be loaded in its place.
            (save_directory / "model.safetensors").unlink(missing_ok=True)
            warnings.warn(
                "Could not save model in safetensors format: "
                "found shared tensors with no complete storage amongst "
                f"{sorted(incomplete)}. "
                "Model weights saved in pytorch_model.bin instead.",
                stacklevel=2,
            )
            return

        super()._save_pretrained(save_directory)

    # The Hub config keeps only JSON values: NumPy scalars become Python ones.
    @classmethod
    def _is_jsonable(cls, value):
        _ensure_hub(cls, f"{cls.__name__}._is_jsonable()")
        return super()._is_jsonable(_numpy_scalars_to_python(value))

    @classmethod
    def _encode_arg(cls, arg):
        _ensure_hub(cls, f"{cls.__name__}._encode_arg()")
        return super()._encode_arg(_numpy_scalars_to_python(arg))

    @classmethod
    def _decode_arg(cls, expected_type, value):
        # Hub eagerly decodes plain/optional type fields before overrides.
        # Defer only our default decoder to the effective-kwargs resolver;
        # explicitly registered application coders retain Hub's behavior.
        if (
            expected_type in (type, Optional[type])
            and next(
                decoder
                for coder_type, (_, decoder) in cls._hub_mixin_coders.items()
                if issubclass(type, coder_type)
            )
            is resolve_config_type
        ):
            return value
        _ensure_hub(cls, f"{cls.__name__}._decode_arg()")
        return super()._decode_arg(expected_type, value)

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Self:
        _ensure_hub(cls, f"{cls.__name__}.from_pretrained()")
        if kwargs.get("filename") is not None:
            _validate_weights_filename(kwargs["filename"])
        pop_deprecated_init_kwargs(cls, kwargs)
        # The Hub mixin fills only the __init__ args whose keys are absent,
        # so drop explicit Nones (e.g. forwarded by a wrapper) to let the
        # saved values fill them. Then pin the derived geometry arg so it
        # cannot clash with the caller's one (e.g. caller chs_info vs saved
        # n_chans) in __init__'s checks.
        for key in _GEOMETRY_KWARGS:
            if key in kwargs and kwargs[key] is None:
                del kwargs[key]
        if "chs_info" in kwargs:
            kwargs.setdefault("n_chans", len(kwargs["chs_info"]))
        elif "n_chans" in kwargs:
            kwargs.setdefault("chs_info", None)
        if "input_window_seconds" in kwargs:
            # Keep a new duration from clashing with the saved n_times (or the
            # saved sfreq, when the caller gives n_times); _from_pretrained
            # completes the window from what the save holds.
            kwargs.setdefault("sfreq" if "n_times" in kwargs else "n_times", None)
        elif "n_times" in kwargs or "sfreq" in kwargs:
            kwargs.setdefault("input_window_seconds", None)
        token = _RECORD_LOADED_KEYS.set(True)
        try:
            model = super().from_pretrained(*args, **kwargs)
        finally:
            _RECORD_LOADED_KEYS.reset(token)
        if isinstance(model, torch.nn.Module):
            provenance = model.__dict__.setdefault("_pretrained_provenance", {})
            provenance.update(_checkpoint_source(*args, **kwargs))
            if not model.__dict__.get("_missing_encoder_keys"):
                _warn_if_unloaded(cls, model, provenance)
        card_data = _load_card_data(*args, **kwargs)
        if card_data is not None:
            model.card_data = card_data
            if card_data.datasets:
                log.info(
                    "%s weights were trained on (model card): %s",
                    cls.__name__,
                    card_data.datasets,
                )
        return model

    @classmethod
    def _load_supplementary_safetensors(
        cls,
        model,
        source,
        keys,
        *,
        revision=None,
        cache_dir=None,
        local_files_only=False,
        token=None,
    ):
        hf_hub = _ensure_hub(cls, f"{cls.__name__}.from_pretrained()")
        from safetensors.torch import load_file

        source = str(source)
        if Path(source).is_dir():
            path = _local_weights_path(source, "model.safetensors")
        else:
            path = hf_hub.hf_hub_download(
                source,
                "model.safetensors",
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=token,
            )
        state_dict = load_file(path)
        to_load = {k: state_dict[k] for k in keys if k in state_dict}
        rec_token = _RECORD_LOADED_KEYS.set(True)
        try:
            model.load_state_dict(to_load, strict=False)
        finally:
            _RECORD_LOADED_KEYS.reset(rec_token)
        provenance = model.__dict__.setdefault("_pretrained_provenance", {})
        supplementary = {
            **_checkpoint_source(source, revision=revision, cache_dir=cache_dir),
            "loaded": set(to_load),
        }
        snapshot = Path(path).parent
        if not supplementary.get("local") and snapshot.parent.name == "snapshots":
            supplementary["commit"] = snapshot.name
        provenance["supplementary"] = supplementary
        _warn_if_unloaded(cls, model, provenance)
        return model

    def generate_model_card(
        self, *args: Any, **kwargs: Any
    ) -> huggingface_hub.ModelCard:
        _ensure_hub(type(self), f"{type(self).__name__}.generate_model_card()")
        # ``model_card_kwargs`` only fill the card's Jinja template; also
        # write these two to its YAML header so the Hub indexes them.
        card = super().generate_model_card(*args, **kwargs)
        for key in ("datasets", "base_model"):
            if key in kwargs:
                setattr(card.data, key, kwargs[key])
        return card

    @classmethod
    def _load_as_safetensor(cls, model, model_file, map_location, strict):
        _ensure_hub(cls, f"{cls.__name__}.from_pretrained()")
        if not any(isinstance(p, UninitializedParameter) for p in model.parameters()):
            return super()._load_as_safetensor(model, model_file, map_location, strict)
        # safetensors' load_model reads the storage of every parameter, and a
        # lazy one (a LazyLinear head, GCNsNet's graph layers) has none until
        # its first forward; load_state_dict gives it the checkpoint's shape.
        from safetensors.torch import load_file

        state_dict = load_file(model_file, device=map_location)
        model.load_state_dict(state_dict, strict=False)
        if strict:
            if any(isinstance(p, UninitializedParameter) for p in model.parameters()):
                model.load_state_dict(state_dict, strict=True)
            else:
                return super()._load_as_safetensor(
                    model, model_file, map_location, strict
                )
        return model

    @classmethod
    def _from_pretrained(
        cls,
        *,
        model_id: str,
        revision: Optional[str],
        cache_dir: Optional[Union[str, Path]],
        force_download: bool,
        local_files_only: bool,
        token: Union[str, bool, None],
        map_location: str = "cpu",
        strict: bool = False,
        config: Optional[dict] = None,
        **model_kwargs,
    ):
        hf_hub = _ensure_hub(cls, f"{cls.__name__}.from_pretrained()")
        if (
            config is not None
            and "config" in cls._hub_mixin_init_parameters
            and "config" not in model_kwargs
        ):
            model_kwargs["config"] = config
        model_kwargs.pop("braindecode_version", None)
        adaptation = model_kwargs.pop("input_adaptation", None)
        filename = model_kwargs.pop("filename", None)
        if filename is not None:
            _validate_weights_filename(filename)
        # The Hub mixin passes only the keys of config.json (plus the
        # caller's), so a missing key means a pre-on_non_divisible save.
        if config is not None:
            cls._fill_legacy_defaults(config)
        cls._fill_legacy_defaults(model_kwargs)
        resolve_type_kwargs(cls, model_kwargs)

        # The Hub mixin read config.json (local or Hub) and passed it as
        # ``config``: it gives n_outputs (to detect a head swap) and the
        # saved time geometry.
        is_local = Path(model_id).is_dir()
        saved_config = config or {}
        adaptation = adaptation or saved_config.get("input_adaptation")

        # A save spells its window with any two of these three quantities.
        # When only one is known, complete the pair from the save, preferring
        # its sample count.
        time_keys = ("n_times", "sfreq", "input_window_seconds")
        if sum(model_kwargs.get(k) is not None for k in time_keys) == 1:
            samples, rate, duration = (saved_config.get(k) for k in time_keys)
            if duration:
                if samples is None and rate is not None:
                    samples = round(duration * rate)
                elif rate is None and samples is not None:
                    rate = samples / duration
            for key, value in zip(time_keys, (samples, rate, duration)):
                if model_kwargs.get(key) is None and value is not None:
                    model_kwargs[key] = value
                    break

        saved_n_outputs = saved_config.get("n_outputs")
        requested_n_outputs = model_kwargs.get("n_outputs")

        # If the user requests different n_outputs, load with the
        # saved value first (so weights match), then swap the head.
        if (
            saved_n_outputs is not None
            and requested_n_outputs is not None
            and requested_n_outputs != saved_n_outputs
        ):
            model_kwargs["n_outputs"] = saved_n_outputs

        # The parent loads only model.safetensors from a local directory; use
        # the pytorch_model.bin that save_pretrained writes when there is none.
        if filename is None and is_local:
            preferred = _local_weights_path(model_id, "model.safetensors")
            if (
                not preferred.exists()
                and (Path(model_id) / "pytorch_model.bin").is_file()
            ):
                filename = "pytorch_model.bin"

        # Bring the model card next to the weights. A repo without README.md
        # matches no file: nothing is downloaded and nothing is raised. The card
        # is metadata only, so a failed download (network down, rate limit)
        # warns and the weights load anyway; a missing repo or revision is
        # raised again by the weight download right below.
        if (
            not is_local
            and not local_files_only
            and not hf_hub.constants.HF_HUB_OFFLINE
        ):
            try:
                hf_hub.snapshot_download(
                    model_id,
                    allow_patterns=["README.md"],
                    revision=revision,
                    cache_dir=cache_dir,
                    token=token,
                    force_download=force_download,
                )
            except OSError as exc:
                warnings.warn(
                    f"Could not download the model card of {model_id} "
                    f"({exc}); loading the weights without it, so "
                    "model.card_data stays None.",
                    UserWarning,
                    stacklevel=2,
                )

        if filename is None:
            model = super()._from_pretrained(  # type: ignore
                model_id=model_id,
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
                map_location=map_location,
                strict=strict,
                **model_kwargs,
            )
        else:
            # Hub <1.0 forwards these download options to _from_pretrained.
            # They are not constructor kwargs; only pass them to versions
            # of hf_hub_download that supplied them in the first place.
            download_kwargs = {
                key: model_kwargs.pop(key)
                for key in ("proxies", "resume_download")
                if key in model_kwargs
            }
            if is_local:
                model_file = str(_local_weights_path(model_id, filename))
            else:
                model_file = hf_hub.hf_hub_download(
                    repo_id=model_id,
                    filename=filename,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    token=token,
                    local_files_only=local_files_only,
                    **download_kwargs,
                )
            # save_pretrained falls back to a pickle when safetensors fails.
            is_pickle = is_local and filename == "pytorch_model.bin"
            load = cls._load_as_pickle if is_pickle else cls._load_as_safetensor
            model = load(cls(**model_kwargs), model_file, map_location, strict)

        if (
            saved_n_outputs is not None
            and requested_n_outputs is not None
            and requested_n_outputs != saved_n_outputs
        ):
            try:
                model.reset_head(requested_n_outputs)
            except NotImplementedError:
                raise ValueError(
                    f"{type(model).__name__} does not support changing "
                    f"n_outputs after loading. Saved model has "
                    f"n_outputs={saved_n_outputs}, but "
                    f"n_outputs={requested_n_outputs} was requested."
                ) from None

        return model.adapt_input(**adaptation) if adaptation else model
