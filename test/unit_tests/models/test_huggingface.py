# Authors: Kuntal Kokate
#          Bruno Aristimunha
#
# License: BSD-3

"""
Tests for Hugging Face Hub integration with braindecode models.

These tests verify that models can be pushed to and loaded from the
Hugging Face Hub when the optional huggingface_hub dependency is installed.
"""

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from braindecode.models import EEGNet
from braindecode.models._hub import _deserialize_chs_info, _serialize_chs_info

# importing some fixtures/utilities to help with testing
from braindecode.models.util import models_dict, models_mandatory_parameters
from test.unit_tests.models._fixtures import non_classification_models

from .contracts.test_integration import get_sp

all_models_dict = dict(models_dict)

# Dense pose regressors return tensors and support the same local Hub
# round-trip as classifiers. Other non-classification models remain skipped
# until their task-specific output/state contracts are covered here.
_HF_DENSE_POSE_MODELS = {"NeuroPose", "SensingDynamics", "VEMG2Pose"}
_HF_UNSUPPORTED_NON_CLASSIFICATION_MODELS = set(non_classification_models).difference(
    _HF_DENSE_POSE_MODELS | {"DeepSOZ"}  # DeepSOZ: per-second logits, also a tensor
)

@pytest.fixture(scope="module", params=models_mandatory_parameters, ids=lambda p: p[0])
def sample_model(request):
    """Instantiated model."""
    name, req, sig_params = request.param
    sp = get_sp(sig_params, req)
    model = all_models_dict[name](**sp)

    model.eval()
    return model, name, sp


@pytest.fixture
def sample_chs_info():
    """Create sample channel information."""
    return [
        {
            'ch_name': f'EEG {i:03d}',
            'coil_type': 0,
            'kind': 2,
            'unit': 107,
            'cal': 1.0,
            'range': 1.0,
            'loc': np.random.randn(12),
        }
        for i in range(22)
    ]


def test_serialize_none_returns_none():
    result = _serialize_chs_info(None)
    assert result is None


def test_deserialize_none_returns_none():
    result = _deserialize_chs_info(None)
    assert result is None


def test_serialize_chs_info(sample_chs_info):
    serialized = _serialize_chs_info(sample_chs_info)

    assert serialized is not None
    assert len(serialized) == len(sample_chs_info)
    assert isinstance(serialized, list)

    first_ch = serialized[0]
    assert 'ch_name' in first_ch
    assert 'coil_type' in first_ch
    assert 'kind' in first_ch
    assert 'unit' in first_ch
    assert 'cal' in first_ch
    assert 'range' in first_ch
    assert 'loc' in first_ch
    assert isinstance(first_ch['loc'], list)


def test_deserialize_chs_info(sample_chs_info):
    serialized = _serialize_chs_info(sample_chs_info)
    deserialized = _deserialize_chs_info(serialized)

    assert deserialized is not None
    assert len(deserialized) == len(sample_chs_info)
    assert isinstance(deserialized[0]['loc'], np.ndarray)


def test_roundtrip_serialization(sample_chs_info):
    serialized = _serialize_chs_info(sample_chs_info)
    deserialized = _deserialize_chs_info(serialized)

    for orig, deser in zip(sample_chs_info, deserialized):
        assert orig['ch_name'] == deser['ch_name']
        assert orig['coil_type'] == deser['coil_type']
        assert orig['kind'] == deser['kind']
        assert orig['unit'] == deser['unit']
        assert np.allclose(orig['loc'], deser['loc'])


def test_json_serialization(tmp_path, sample_chs_info):
    serialized = _serialize_chs_info(sample_chs_info)

    temp_path = tmp_path / 'chs_info.json'
    with open(temp_path, 'w') as tmp_file:
        json.dump({'chs_info': serialized}, tmp_file)

    with open(temp_path, 'r') as file:
        loaded = json.load(file)

    assert 'chs_info' in loaded
    assert len(loaded['chs_info']) == len(sample_chs_info)


def test_save_pretrained_creates_config(tmp_path, sample_model):
    sample_model, name, _ = sample_model
    if name in _HF_UNSUPPORTED_NON_CLASSIFICATION_MODELS:
        pytest.skip(f"Skipping config test for non-classification model: {name}")

    if any(isinstance(p, nn.UninitializedParameter) for p in sample_model.parameters()):
        pytest.skip(f"Skipping config test for model with uninitialized parameters: {name}")

    sample_model._save_pretrained(tmp_path)

    config_path = tmp_path / 'config.json'
    assert config_path.exists()

    with open(config_path, 'r') as config_file:
        config = json.load(config_file)

    # Use getattr with exception handling to safely get model properties
    # Some models may raise ValueError when properties are not properly initialized
    def safe_get_property(obj, prop_name):
        try:
            return getattr(obj, prop_name)
        except (ValueError, AttributeError):
            return None

    n_times = safe_get_property(sample_model, 'n_times')
    n_chans = safe_get_property(sample_model, 'n_chans')
    n_outputs = safe_get_property(sample_model, 'n_outputs')

    if n_chans is not None and name != "SignalJEPA_Contextual":
        if name == "Labram":
            assert config['n_chans'] in (n_chans, None)
        elif config.get('n_chans') is None and config.get('chs_info') is not None:
            # Models built from chs_info may store it instead of n_chans
            # (n_chans may be absent OR present-but-null in the saved config)
            assert len(config['chs_info']) == n_chans
        else:
            assert config['n_chans'] == n_chans
    if n_times is not None:
        assert config['n_times'] == n_times
    if n_outputs is not None:
        if name == "Labram":
            assert config['n_outputs'] in (n_outputs, None)
        else:
            assert config['n_outputs'] == n_outputs




def test_config_contains_all_parameters(tmp_path, sample_model):
    sample_model, _, _ = sample_model

    if any(isinstance(p, nn.UninitializedParameter) for p in sample_model.parameters()):
        pytest.skip("Skipping config parameter test for model with uninitialized parameters.")

    sample_model._save_pretrained(tmp_path)

    config_path = tmp_path / 'config.json'
    with open(config_path, 'r') as config_file:
        config = json.load(config_file)

    # The config must contain braindecode_version and at least one key that
    # identifies the channel space.  Since all __init__ parameters are saved,
    # model-specific keys (including EEG-specific ones) will also be present
    # whenever the constructor accepts them.
    assert 'braindecode_version' in config, "Config must contain 'braindecode_version'"
    assert 'n_chans' in config or 'chs_info' in config, (
        "Config must contain either 'n_chans' or 'chs_info'"
    )


def test_local_push_and_pull_roundtrip(tmp_path, sample_model):
    """Roundtrip through local Hub save/load mimics push/pull."""
    model, name, sp = sample_model
    if name in _HF_UNSUPPORTED_NON_CLASSIFICATION_MODELS:
        pytest.skip(f"Skipping Hugging Face Hub test for non-classification model: {name}")
    assert hasattr(model, 'from_pretrained')
    assert callable(getattr(model, 'from_pretrained'))
    model.eval()

    n_times = sp.get('n_times', 1000)
    n_chans = sp.get('n_chans')
    if n_chans is None and sp.get('chs_info') is not None:
        n_chans = len(sp['chs_info'])
    if n_chans is None:
        n_chans = 22
    torch.manual_seed(42)

    sample_input = torch.randn(2, n_chans, n_times)

    if any(isinstance(p, nn.UninitializedParameter) for p in model.parameters()):
        # Lazy parameters (GCNsNet's) are built by the first forward, as in
        # training. Use a new model so that the shared fixture stays lazy.
        model = all_models_dict[name](**sp).eval()
        model(sample_input)

    repo_dir = tmp_path / f'hf_local_repo_{name}'
    repo_dir.mkdir()
    model._save_pretrained(repo_dir)

    # Load the model from the saved config using the class method
    model_class = all_models_dict[name]
    restored = model_class.from_pretrained(repo_dir)
    restored.eval()

    out_original = model(sample_input)

    out_restored = restored(sample_input)
    torch.testing.assert_close(out_restored, out_original)


def test_lazy_checkpoint_with_shared_weights_loads_strictly(tmp_path):
    from safetensors.torch import save_model

    from braindecode.models import CBraMod

    class SharedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(2, 2)
            self.shared = self.first
            self.lazy = nn.LazyLinear(2)

    original = SharedModel()
    original.lazy(torch.ones(1, 2))
    path = str(tmp_path / "model.safetensors")
    save_model(original, path)
    restored = CBraMod._load_as_safetensor(SharedModel(), path, "cpu", True)
    torch.testing.assert_close(restored.lazy.weight, original.lazy.weight)
    torch.testing.assert_close(restored.shared.weight, original.shared.weight)


def test_from_pretrained_builds_a_new_head_at_the_first_forward(tmp_path):
    # A headless checkpoint saved without its input geometry, as
    # braindecode/cbramod-pretrained: the new head is a LazyLinear (#1227).
    from safetensors.torch import load_file

    from braindecode.models import CBraMod

    small = dict(
        patch_size=16, embed_dim=16, n_heads=2, n_layer=1, dim_feedforward=16,
        channels_kernel_stride_padding_norm=(
            (4, 9, 4, 4, (2, 4)), (4, 3, 1, 1, (2, 4)), (4, 3, 1, 1, (2, 4))
        ),
    )
    CBraMod(n_outputs=None, **small).save_pretrained(tmp_path)
    model = CBraMod.from_pretrained(tmp_path, n_outputs=3)
    state = model.state_dict()
    for key, value in load_file(tmp_path / "model.safetensors").items():
        assert torch.equal(state[key], value), key
    assert model(torch.randn(2, 4, 64)).shape == (2, 3)


def test_serialize_chs_info_with_string_kind():
    """Test serialization when kind field is a string."""
    chs_info = [
        {
            'ch_name': 'EEG 001',
            'kind': 'eeg',  # String instead of int
            'coil_type': 0,
            'unit': 107,
            'cal': 1.0,
            'range': 1.0,
            'loc': np.array([0.0] * 12),
        }
    ]
    serialized = _serialize_chs_info(chs_info)
    assert serialized[0]['kind'] == 'eeg'


def test_serialize_chs_info_without_optional_fields():
    """Test serialization when optional fields are missing."""
    chs_info = [
        {
            'ch_name': 'EEG 001',
            # Missing coil_type, unit, cal, range, loc, kind
        }
    ]
    serialized = _serialize_chs_info(chs_info)
    assert serialized[0]['ch_name'] == 'EEG 001'
    # Optional fields should not be in the serialized output
    assert 'coil_type' not in serialized[0] or serialized[0].get('coil_type') is None


def test_init_with_serialized_chs_info():
    """Test model initialization with serialized channel info from Hub."""
    serialized_chs_info = [
        {
            'ch_name': 'EEG 001',
            'kind': 2,
            'coil_type': 0,
            'unit': 107,
            'cal': 1.0,
            'range': 1.0,
            'loc': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # List, not ndarray
        }
    ]
    # Model should deserialize this automatically in __init__
    model = EEGNet(n_chans=1, n_outputs=2, n_times=100, chs_info=serialized_chs_info)
    # Check that chs_info was deserialized (loc should be ndarray now)
    assert isinstance(model.chs_info[0]['loc'], np.ndarray)


def test_init_with_already_deserialized_chs_info():
    """Test model initialization with already-deserialized channel info."""
    deserialized_chs_info = [
        {
            'ch_name': 'EEG 001',
            'kind': 2,
            'coil_type': 0,
            'unit': 107,
            'cal': 1.0,
            'range': 1.0,
            'loc': np.array([0.0] * 12),  # Already ndarray
        }
    ]
    # Model should handle this without error
    model = EEGNet(n_chans=1, n_outputs=2, n_times=100, chs_info=deserialized_chs_info)
    assert isinstance(model.chs_info[0]['loc'], np.ndarray)


@pytest.mark.parametrize("filename", ["", "../outside.safetensors", "/outside.safetensors", "C:/outside.safetensors", "C:outside.safetensors", "..\\outside.safetensors", "a/../outside.safetensors", "a//b", "a/./b", "a/", "bad\x00name", 42])
def test_custom_weights_reject_invalid_paths(tmp_path, monkeypatch, filename):
    from huggingface_hub import PyTorchModelHubMixin

    def unexpected(*args, **kwargs):
        pytest.fail("invalid filename reached the weights loader")

    monkeypatch.setattr(PyTorchModelHubMixin, "_from_pretrained", unexpected)
    with pytest.raises(ValueError, match="filename must be"):
        EEGNet.from_pretrained(tmp_path, filename=filename, local_files_only=True)


@pytest.mark.parametrize("filename", [None, "custom.safetensors", "nested/custom.safetensors"])
def test_local_weights_reject_external_symlinks(tmp_path, filename):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"not weights")
    target = repo / (filename or "model.safetensors")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(outside)
    with pytest.raises(ValueError, match="inside the model directory"):
        EEGNet.from_pretrained(repo, filename=filename, local_files_only=True)


@pytest.mark.parametrize("filename", ["custom.safetensors", "nested/custom.safetensors"])
def test_custom_weights_roundtrip_and_global_isolation(tmp_path, monkeypatch, filename):
    import huggingface_hub
    from huggingface_hub import PyTorchModelHubMixin

    from .test_base import DummyModuleConfigRoundTrip

    model = DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2).eval()
    model.save_pretrained(tmp_path)
    custom = tmp_path / filename
    custom.parent.mkdir(parents=True, exist_ok=True)
    custom.write_bytes((tmp_path / "model.safetensors").read_bytes())
    original_name = huggingface_hub.constants.SAFETENSORS_SINGLE_FILE
    original_loader = PyTorchModelHubMixin._load_as_safetensor
    seen = []

    def load(cls, instance, model_file, map_location, strict):
        # Observe the value *during* loading, not only after it is restored.
        assert huggingface_hub.constants.SAFETENSORS_SINGLE_FILE == original_name
        seen.append(str(model_file))
        return original_loader(instance, model_file, map_location, strict)

    monkeypatch.setattr(DummyModuleConfigRoundTrip, "_load_as_safetensor", classmethod(load))
    restored = DummyModuleConfigRoundTrip.from_pretrained(tmp_path, filename=filename, strict=True).eval()
    default = DummyModuleConfigRoundTrip.from_pretrained(tmp_path, strict=True).eval()
    x = torch.randn(2, 2, 8)
    torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
    torch.testing.assert_close(default(x), model(x), rtol=0, atol=0)
    assert seen == [str(custom.resolve()), str(tmp_path / "model.safetensors")]
    assert huggingface_hub.constants.SAFETENSORS_SINGLE_FILE == original_name


@pytest.mark.parametrize("download_options", [{}, {"proxies": {"https": "http://proxy.invalid"}, "resume_download": True}])
def test_custom_weights_download_arguments_and_failure_isolation(tmp_path, monkeypatch, download_options):
    import huggingface_hub

    original_name = huggingface_hub.constants.SAFETENSORS_SINGLE_FILE
    calls = []

    def download(**kwargs):
        assert huggingface_hub.constants.SAFETENSORS_SINGLE_FILE == original_name
        calls.append(kwargs)
        if kwargs["filename"] == "config.json":
            raise FileNotFoundError
        raise RuntimeError("local download stub")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    with pytest.raises(RuntimeError, match="local download stub"):
        EEGNet._from_pretrained(
            model_id="test/model", filename="nested/custom.safetensors",
            revision="fixed-revision", cache_dir=tmp_path, force_download=True,
            local_files_only=True, token=False, **download_options,
        )
    assert calls[-1] == dict(repo_id="test/model", filename="nested/custom.safetensors", revision="fixed-revision", cache_dir=tmp_path, force_download=True, local_files_only=True, token=False, **download_options)
    assert huggingface_hub.constants.SAFETENSORS_SINGLE_FILE == original_name


@pytest.mark.parametrize("second_filename", ["second.safetensors", None])
def test_concurrent_custom_weights_keep_independent_filenames(tmp_path, monkeypatch, second_filename):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import huggingface_hub

    from .test_base import DummyModuleConfigRoundTrip

    original = huggingface_hub.constants.SAFETENSORS_SINGLE_FILE
    barrier = Barrier(2)

    def load(cls, model, model_file, map_location, strict):
        barrier.wait(timeout=10)
        assert huggingface_hub.constants.SAFETENSORS_SINGLE_FILE == original
        return model_file

    monkeypatch.setattr(DummyModuleConfigRoundTrip, "_load_as_safetensor", classmethod(load))

    def load_one(filename):
        return DummyModuleConfigRoundTrip.from_pretrained(
            tmp_path, filename=filename, local_files_only=True,
            n_chans=2, n_times=8, n_outputs=2,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(load_one, ["first.safetensors", second_filename]))
    assert paths == [str(tmp_path / name) for name in ("first.safetensors", second_filename or "model.safetensors")]
    assert huggingface_hub.constants.SAFETENSORS_SINGLE_FILE == original


@pytest.mark.parametrize("filename", ["../outside.safetensors", "/outside.safetensors", "C:/outside.safetensors"])
def test_custom_weights_reject_filename_from_saved_config(tmp_path, monkeypatch, filename):
    """Validate config-supplied filenames without requiring caller overrides."""
    from huggingface_hub import PyTorchModelHubMixin

    config = dict(n_chans=2, n_times=256, n_outputs=2, filename=filename)
    (tmp_path / "config.json").write_text(json.dumps(config))

    def unexpected(*args, **kwargs):
        pytest.fail("config filename reached the weights loader")

    monkeypatch.setattr(PyTorchModelHubMixin, "_from_pretrained", unexpected)
    monkeypatch.setattr(EEGNet, "_load_as_safetensor", unexpected)
    with pytest.raises(ValueError, match="filename must be"):
        EEGNet.from_pretrained(tmp_path, local_files_only=True)


@pytest.mark.parametrize("filename", [None, "nested/custom.safetensors"])
def test_local_weights_selected_symlinks_and_native_modes(tmp_path, filename):
    from huggingface_hub import PyTorchModelHubMixin

    from .test_base import DummyModuleConfigRoundTrip

    model = DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2)
    model.save_pretrained(tmp_path)
    # save_pretrained writes only model.safetensors unless safetensors fails.
    legacy = tmp_path / "pytorch_model.bin"
    assert not legacy.exists()
    # An unused legacy artifact, even a dangling external link, is not selected.
    legacy.symlink_to(tmp_path.parent / "unused.bin")
    target = tmp_path / "weights.safetensors"
    (tmp_path / "model.safetensors").rename(target)
    selected = tmp_path / (filename or "model.safetensors")
    selected.parent.mkdir(parents=True, exist_ok=True)
    selected.symlink_to(target)
    restored = DummyModuleConfigRoundTrip.from_pretrained(
        tmp_path, filename=filename, local_files_only=True, strict=True
    )
    expected = PyTorchModelHubMixin._load_as_safetensor(
        DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2),
        str(target), "cpu", True,
    )
    # Do not normalize modes: older and newer Hub loaders differ intentionally.
    assert {n: m.training for n, m in restored.named_modules()} == {
        n: m.training for n, m in expected.named_modules()
    }
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)


def test_local_binary_fallback_replaces_previous_weights(tmp_path):
    model = EEGNet(n_chans=2, n_outputs=2, n_times=128).eval()
    model.save_pretrained(tmp_path)
    with torch.no_grad():
        next(model.parameters()).add_(0.5)
    # Overlapping views: safetensors refuses to save them, so the next save
    # falls back to pytorch_model.bin.
    storage = torch.zeros(3)
    model.register_buffer("view_a", storage[:2])
    model.register_buffer("view_b", storage[1:])
    with pytest.warns(UserWarning, match="pytorch_model.bin"):
        model.save_pretrained(tmp_path)
    x = torch.randn(2, 2, 128)
    for name in (None, "pytorch_model.bin"):
        restored = EEGNet.from_pretrained(
            tmp_path, filename=name, local_files_only=True
        )
        torch.testing.assert_close(restored(x), model(x))


@pytest.mark.parametrize(
    "geometry, override, expected",
    [
        ({"n_times": 256}, {"n_times": 384}, (384, 128)),
        ({"sfreq": 128}, {"sfreq": 64}, (256, 64)),
    ],
)
def test_override_preserves_the_inferred_saved_geometry(
    tmp_path, geometry, override, expected
):
    model = EEGNet(
        n_chans=2, n_outputs=2, final_conv_length=1, input_window_seconds=2, **geometry
    )
    model.save_pretrained(tmp_path)
    restored = EEGNet.from_pretrained(
        tmp_path, local_files_only=True, strict=True, **override
    )
    assert (restored.n_times, restored.sfreq) == expected


@pytest.mark.parametrize("filename", [None, "missing.safetensors"])
def test_custom_weights_missing_does_not_use_default_pickle_fallback(tmp_path, monkeypatch, filename):
    import huggingface_hub
    from huggingface_hub import hub_mixin
    from huggingface_hub.errors import EntryNotFoundError

    from .test_base import DummyModuleConfigRoundTrip

    calls = []
    loaded = []

    def download(**kwargs):
        name = kwargs["filename"]
        calls.append(name)
        if name == "config.json":
            raise FileNotFoundError
        if name.endswith(".safetensors"):
            raise EntryNotFoundError("missing weights")
        assert name == "pytorch_model.bin"
        return str(tmp_path / name)

    def load(cls, model, model_file, map_location, strict):
        loaded.append((model_file, map_location, strict))
        return model

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(hub_mixin, "hf_hub_download", download)
    monkeypatch.setattr(DummyModuleConfigRoundTrip, "_load_as_pickle", classmethod(load))
    kwargs = dict(
        model_id="test/model", filename=filename, revision="fixed-revision",
        cache_dir=tmp_path, force_download=False, local_files_only=True,
        token=False, n_chans=2, n_times=8, n_outputs=2, strict=True,
    )
    # Public Hub loading supplies these required arguments on older versions.
    parent_parameters = inspect.signature(hub_mixin.PyTorchModelHubMixin._from_pretrained).parameters
    kwargs.update({
        name: None for name in ("proxies", "resume_download")
        if name in parent_parameters
    })
    if filename is not None:
        with pytest.raises(EntryNotFoundError, match="missing weights"):
            DummyModuleConfigRoundTrip._from_pretrained(**kwargs)
        assert calls == [filename]
        assert loaded == []
    else:
        DummyModuleConfigRoundTrip._from_pretrained(**kwargs)
        assert calls == ["model.safetensors", "pytorch_model.bin"]
        assert loaded == [(str(tmp_path / "pytorch_model.bin"), "cpu", True)]


def test_custom_weights_legacy_options_do_not_reach_constructor(tmp_path, monkeypatch):
    import huggingface_hub

    from .test_base import DummyModuleConfigRoundTrip

    model = DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2)
    model.save_pretrained(tmp_path)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        name = "model.safetensors" if kwargs["filename"] == "custom.safetensors" else kwargs["filename"]
        return str(tmp_path / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    restored = DummyModuleConfigRoundTrip._from_pretrained(
        model_id="test/model", filename="custom.safetensors", revision=None,
        cache_dir=None, force_download=False, local_files_only=True, token=None,
        n_chans=2, n_times=8, n_outputs=2, proxies={"https": "http://proxy.invalid"},
        resume_download=True, map_location="cpu", strict=True,
    )
    assert calls[-1]["proxies"] == {"https": "http://proxy.invalid"}
    assert calls[-1]["resume_download"] is True
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)


def test_save_pretrained_falls_back_to_bin_for_partial_shared_tensors(tmp_path):
    model = EEGNet(n_chans=2, n_outputs=2, n_times=128)
    storage = torch.zeros(4)
    model.register_buffer("head_half", storage[:2])  # neither view covers
    model.register_buffer("tail_half", storage[2:])  # the whole storage
    (tmp_path / "model.safetensors").write_bytes(b"stale")
    with pytest.warns(UserWarning, match="no complete storage"):
        model.save_pretrained(tmp_path)
    assert (tmp_path / "pytorch_model.bin").is_file()
    assert not (tmp_path / "model.safetensors").exists()


def test_model_card_datasets_roundtrip(tmp_path):
    from .test_base import DummyModuleConfigRoundTrip

    model = DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2)
    card = {"datasets": ["TUEG", "Siena"], "base_model": "org/parent"}
    model.save_pretrained(tmp_path / "a", model_card_kwargs=card)
    model.save_pretrained(tmp_path / "b")  # card kwargs must not leak

    restored = DummyModuleConfigRoundTrip.from_pretrained(tmp_path / "a")
    assert restored.card_data.datasets == ["TUEG", "Siena"]
    assert restored.card_data.base_model == "org/parent"
    assert "braindecode" in restored.card_data.tags
    assert DummyModuleConfigRoundTrip.from_pretrained(tmp_path / "b").card_data.datasets is None

    (tmp_path / "a" / "README.md").write_text("---\nlicense: [mit\n---\n# card\n")
    assert DummyModuleConfigRoundTrip.from_pretrained(tmp_path / "a").card_data is None

    (tmp_path / "a" / "README.md").unlink()  # no card: still loads
    assert DummyModuleConfigRoundTrip.from_pretrained(tmp_path / "a").card_data is None


def test_model_card_read_from_hub_cache_without_network(tmp_path, monkeypatch):
    import huggingface_hub

    from braindecode.models.base import _load_card_data

    readme = tmp_path / "README.md"
    readme.write_text("---\ndatasets:\n- PREST\n- SHHS\n---\ncard\n")
    calls = []

    def cached(*args, **kwargs):
        calls.append((args, kwargs))
        return str(readme)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", cached)
    data = _load_card_data("org/repo", revision="v1", local_files_only=True, n_outputs=3)
    assert data.datasets == ["PREST", "SHHS"]
    assert calls == [(("org/repo", "README.md"), {"cache_dir": None, "revision": "v1"})]

    monkeypatch.undo()  # real hub, nothing cached, no network: None, no error
    assert _load_card_data("braindecode/no-such-repo", cache_dir=tmp_path / "c", local_files_only=True) is None


def _fake_hub(tmp_path, monkeypatch, *, card):
    """Hub whose config.json and weights come from a saved model, with a mocked API.

    ``card`` is the text of the repo's README.md, or None for a repo without one.
    Returns ``(events, hf_downloads, cache_dir)``: the ordered requests, the options of
    each file download of ``snapshot_download``, and the cache folder.
    """
    import huggingface_hub
    from huggingface_hub import _snapshot_download, hub_mixin
    from huggingface_hub.hf_api import RepoFile

    from .test_base import DummyModuleConfigRoundTrip

    saved = tmp_path / "saved"
    DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2).save_pretrained(saved)
    events, hf_downloads = [], []
    cache_dir, commit = tmp_path / "cache", "a" * 40
    files = ["config.json", "model.safetensors"] + (["README.md"] if card else [])

    def mixin_download(**kw):  # config.json and the weights, through the Hub mixin
        events.append(kw["filename"])
        return str(saved / kw["filename"])

    def repo_info(self, repo_id, repo_type=None, revision=None, **kw):
        events.append("repo_info")
        hf_downloads.append({"repo_info_revision": revision, "token": self.token})
        return type("Info", (), {"sha": commit})()

    def list_repo_tree(self, *args, **kw):
        events.append("list_repo_tree")
        return [RepoFile(path=f, size=1, oid="x") for f in files]

    def snapshot_file(repo_id, **kw):  # the file downloads inside snapshot_download
        events.append(kw["filename"])
        hf_downloads.append(
            {k: kw[k] for k in ("filename", "revision", "cache_dir", "token", "force_download")}
        )
        folder = Path(kw["cache_dir"]) / "models--org--repo" / "snapshots" / commit
        folder.mkdir(parents=True, exist_ok=True)
        (folder / kw["filename"]).write_text(card)
        return str(folder / kw["filename"])

    monkeypatch.setattr(hub_mixin, "hf_hub_download", mixin_download)
    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", list_repo_tree)
    monkeypatch.setattr(_snapshot_download, "hf_hub_download", snapshot_file)
    # A call that ignores ``cache_dir`` would write here, not into the test's cache.
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "default"))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    return events, hf_downloads, cache_dir


def test_from_pretrained_downloads_model_card_with_weights(tmp_path, monkeypatch):
    from .test_base import DummyModuleConfigRoundTrip

    card = "---\ndatasets:\n- PREST\n- SHHS\n---\ncard\n"
    events, hf_downloads, cache_dir = _fake_hub(tmp_path, monkeypatch, card=card)

    model = DummyModuleConfigRoundTrip.from_pretrained(
        "org/repo", cache_dir=cache_dir, revision="v1", token="tok", force_download=True
    )

    assert model.card_data.datasets == ["PREST", "SHHS"]
    # The README is requested after config.json and before the weights, so a network
    # failure stops loading at the first requests, not after the weights came down.
    assert events == ["config.json", "repo_info", "list_repo_tree", "README.md", "model.safetensors"]
    # The card download uses the options of the weight download.
    assert hf_downloads == [
        {"repo_info_revision": "v1", "token": "tok"},
        {
            "filename": "README.md",
            "revision": "a" * 40,  # the commit that "v1" resolved to
            "cache_dir": str(cache_dir.resolve()),
            "token": "tok",
            "force_download": True,
        },
    ]


def test_from_pretrained_repo_without_model_card(tmp_path, monkeypatch):
    from .test_base import DummyModuleConfigRoundTrip

    events, hf_downloads, cache_dir = _fake_hub(tmp_path, monkeypatch, card=None)

    model = DummyModuleConfigRoundTrip.from_pretrained("org/repo", cache_dir=cache_dir)

    assert isinstance(model, DummyModuleConfigRoundTrip)
    assert model.card_data is None
    # No file matched ``README.md``: the listing was read, nothing else was requested.
    assert events == ["config.json", "repo_info", "list_repo_tree", "model.safetensors"]
    assert hf_downloads == [{"repo_info_revision": "main", "token": None}]  # the default branch


@pytest.mark.parametrize("offline", ["local_files_only", "HF_HUB_OFFLINE"])
def test_from_pretrained_offline_does_not_request_model_card(tmp_path, monkeypatch, offline):
    import huggingface_hub
    from huggingface_hub import hub_mixin

    from .test_base import DummyModuleConfigRoundTrip

    saved = tmp_path / "saved"
    DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2).save_pretrained(saved)
    queries = []

    def network_down(*args, **kwargs):
        queries.append(args)
        raise OSError("network down")

    # config.json and the weights come from ``saved`` through the Hub mixin; the card
    # code of base.py reaches the Hub only through these names of huggingface_hub.
    monkeypatch.setattr(hub_mixin, "hf_hub_download", lambda **kw: str(saved / kw["filename"]))
    for name in ("snapshot_download", "file_exists", "hf_hub_download"):
        monkeypatch.setattr(huggingface_hub, name, network_down)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", offline == "HF_HUB_OFFLINE")

    model = DummyModuleConfigRoundTrip.from_pretrained(
        "org/repo", cache_dir=tmp_path / "cache", local_files_only=offline == "local_files_only"
    )

    assert isinstance(model, DummyModuleConfigRoundTrip)
    assert model.card_data is None  # no card in the cache
    assert queries == []  # and nothing asked the Hub for it


def test_from_pretrained_card_download_failure_does_not_block_weights(tmp_path, monkeypatch):
    import huggingface_hub

    from .test_base import DummyModuleConfigRoundTrip

    events, _, cache_dir = _fake_hub(tmp_path, monkeypatch, card="---\ndatasets:\n- PREST\n---\ncard\n")

    def network_down(*args, **kwargs):
        raise ConnectionError("network down")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", network_down)

    with pytest.warns(UserWarning, match="model card"):
        model = DummyModuleConfigRoundTrip.from_pretrained("org/repo", cache_dir=cache_dir)

    assert isinstance(model, DummyModuleConfigRoundTrip)
    assert model.card_data is None
    assert events == ["config.json", "model.safetensors"]  # the weights still loaded


def test_pretrained_provenance_in_repr(tmp_path):
    import copy

    from braindecode.models import BIOT

    kwargs = dict(n_chans=4, n_times=400, sfreq=200, embed_dim=16, num_heads=2, n_layers=1)
    model = BIOT(n_outputs=2, **kwargs)
    datasets = ["BNCI2014_001", "ds002718", "braindecode/chbmit"]
    model.save_pretrained(tmp_path, model_card_kwargs={"datasets": datasets})

    built = BIOT(n_outputs=2, **kwargs)
    assert str(built) == str(built.get_torchinfo_statistics())
    assert "pretrained" not in built._repr_html_()

    same = BIOT.from_pretrained(tmp_path)
    assert same._pretrained_provenance["local"]
    params = set(dict(same.named_parameters()))
    assert params <= same._pretrained_provenance["loaded"]
    text = str(same)
    assert "Trained on (model card): BNCI2014_001, ds002718, braindecode/chbmit" in text
    assert "(100.0% of materialised parameters)" in text and "new:" not in text
    page = same._repr_html_()
    assert "https://openneuro.org/datasets/ds002718" in page
    assert "https://huggingface.co/datasets/braindecode/chbmit" in page
    assert "100.0%" in page and "fully checkpoint-loaded tensors" in page

    # A new head is initialised here, not loaded.
    head = BIOT.from_pretrained(tmp_path, n_outputs=3)
    head_params = {f"final_layer.{n}" for n, _ in head.final_layer.named_parameters()}
    loaded = head._pretrained_provenance["loaded"]
    assert head_params and not head_params & loaded
    assert set(dict(head.named_parameters())) - head_params <= loaded
    assert "new: final_layer" in str(head)
    assert "bd-adapt" in head._repr_html_() and "Train before use" in head._repr_html_()

    restored = copy.deepcopy(head)
    assert restored._pretrained_provenance["loaded"] == loaded
    assert restored._repr_html_() == head._repr_html_()


def test_pretrained_provenance_reads_hub_cache_commit(tmp_path, monkeypatch):
    import huggingface_hub

    from braindecode.models.base import _checkpoint_source

    commit = "0123456789abcdef0123456789abcdef01234567"
    cached = tmp_path / "snapshots" / "hf-cache" / "models--org--repo" / "snapshots" / commit / "config.json"
    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda *a, **k: str(cached)
    )
    info = _checkpoint_source("org/repo", revision="main")
    assert info == {"repo_id": "org/repo", "revision": "main", "commit": commit}


def test_repr_html_with_lazy_parameters():
    model = EEGNet(n_chans=4, n_times=128, n_outputs=2)
    model.extra = nn.LazyLinear(3)  # not built until the first forward
    page = model._repr_html_()
    assert "LazyLinear" in page and "EEGNet" in page


def test_from_pretrained_reports_loaded_parameters(tmp_path):
    import warnings

    from safetensors.torch import load_file, save_file

    model = EEGNet(n_chans=4, n_times=128, n_outputs=2)
    model.save_pretrained(tmp_path / "same")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        same = EEGNet.from_pretrained(tmp_path / "same")
    assert not [w for w in caught if "not loaded from" in str(w.message)]
    assert set(dict(same.named_parameters())) <= same._pretrained_provenance["loaded"]

    # Same weights under other key names (e.g. an upstream checkpoint mirrored
    # as is): nothing loads, and from_pretrained says so.
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text((tmp_path / "same" / "config.json").read_text())
    weights = load_file(tmp_path / "same" / "model.safetensors")
    save_file({f"model.{k}": v for k, v in weights.items()}, other / "model.safetensors")
    with pytest.warns(UserWarning, match="parameters of EEGNet were not loaded from"):
        renamed = EEGNet.from_pretrained(other)
    assert not renamed._pretrained_provenance["loaded"]


@pytest.mark.parametrize(
    "dropped, warns",
    [
        (("bnorm", "conv_spatial", "conv_separable"), True),  # 9 of 10 body tensors
        (("final_layer",), False),  # a new head
        (("conv_temporal",), False),  # one fresh layer, as Labram's fc_norm
    ],
)
def test_from_pretrained_warns_for_unloaded_parameters_outside_the_head(
    tmp_path, dropped, warns
):
    import warnings

    from safetensors.torch import load_file, save_file

    EEGNet(n_chans=4, n_times=128, n_outputs=2).save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    weights = load_file(path)
    save_file({k: v for k, v in weights.items() if not k.startswith(dropped)}, path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        EEGNet.from_pretrained(tmp_path)
    messages = [str(w.message) for w in caught if "not loaded from" in str(w.message)]
    assert bool(messages) == warns
    assert not warns or "bnorm_temporal.weight" in messages[0]


def test_model_card_scalar_and_escaped_html(tmp_path):
    from huggingface_hub import ModelCardData

    model = EEGNet(n_chans=4, n_times=128, n_outputs=2)
    model.save_pretrained(tmp_path)
    model = EEGNet.from_pretrained(tmp_path)
    model.card_data = ModelCardData(datasets="TUEG")
    assert "Trained on (model card): TUEG" in str(model)
    assert "T, U, E, G" not in str(model)
    page = model._repr_html_()
    assert page.count('class="bd-chip"') == 1
    model.card_data = ModelCardData(datasets=["nm000253", "on004362", "<script>bad</script>"])
    page = model._repr_html_()
    assert 'href="https://nemar.org/dataset/on004362"' in page
    assert "<script>bad</script>" not in page
    assert "&lt;script&gt;" in page


def test_model_html_uses_input_montage():
    from braindecode.models._hub import _pretrained_summary

    model = EEGNet(n_chans=4, n_times=128, n_outputs=2)
    model.channel_layer = nn.Identity()
    model.channel_layer.chs_info = [{"ch_name": "Cz"}, {"ch_name": "Pz"}]
    assert _pretrained_summary(model)["geometry"]["n_chans"] == 2
    model.channel_layer.chs_info = None
    assert _pretrained_summary(model)["geometry"]["n_chans"] == "set at forward"


@pytest.mark.parametrize("head_hidden_dim", [0, 8])
def test_provenance_duin_mismatched_window_keeps_head_local(tmp_path, head_hidden_dim):
    from braindecode.models import DuIN

    kwargs = dict(
        n_chans=2, n_outputs=2, sfreq=1000, patch_size=20,
        n_neural=2, n_filters=(8, 4), kernel_sizes=(5, 3), strides=(5, 1),
        n_layers=1, n_heads=2, head_dim=8, ffn_dim=16,
        head_hidden_dim=head_hidden_dim,
    )
    saved = DuIN(n_times=60, **kwargs)
    saved.save_pretrained(tmp_path)
    with pytest.warns(UserWarning, match="head keeps its initialization"):
        loaded = DuIN.from_pretrained(tmp_path, n_times=80, local_files_only=True)
    heads = {
        k for k in loaded.state_dict()
        if k.startswith(("head_hidden.", "final_layer."))
    }
    provenance = loaded._pretrained_provenance
    assert heads and not heads & provenance["loaded"]
    assert set(dict(loaded.named_parameters())) - heads <= provenance["loaded"]
    # Numerical behavior remains the subclass's normal state-dict adaptation.
    torch.manual_seed(42)
    expected = DuIN(n_times=80, **kwargs)
    with pytest.warns(UserWarning, match="head keeps its initialization"):
        expected.load_state_dict(saved.state_dict())
    torch.manual_seed(42)
    with pytest.warns(UserWarning, match="head keeps its initialization"):
        replay = DuIN.from_pretrained(tmp_path, n_times=80, local_files_only=True)
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(replay.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("source_slots,target_slots", [(16, 30), (30, 16)])
def test_provenance_labram_resized_embedding_is_conservatively_mixed(
    tmp_path, source_slots, target_slots,
):
    from braindecode.models import Labram

    kwargs = dict(
        n_chans=2, n_outputs=2, patch_size=8, embed_dim=8,
        conv_out_channels=8, n_layers=1, num_heads=2,
    )
    saved = Labram(n_times=source_slots * 8, **kwargs)
    saved.save_pretrained(tmp_path)
    torch.manual_seed(42)
    expected = Labram(n_times=target_slots * 8, **kwargs)
    local = expected.temporal_embedding.detach().clone()
    expected.load_state_dict(saved.state_dict())
    torch.manual_seed(42)
    loaded = Labram.from_pretrained(
        tmp_path, n_times=target_slots * 8, local_files_only=True,
    )
    provenance = loaded._pretrained_provenance
    assert "temporal_embedding" not in provenance["loaded"]
    assert provenance["mixed"] == {"temporal_embedding"}
    assert set(dict(loaded.named_parameters())) - {"temporal_embedding"} <= provenance["loaded"]
    copied = min(source_slots, target_slots)
    torch.testing.assert_close(
        loaded.temporal_embedding[:, :copied], saved.temporal_embedding[:, :copied],
    )
    torch.testing.assert_close(loaded.temporal_embedding[:, copied:], local[:, copied:])
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)


def test_provenance_reset_invalidates_checkpoint_history_not_freezing(tmp_path):
    from .test_base import DummyModuleConfigRoundTrip

    saved = DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2)
    saved.save_pretrained(tmp_path)
    loaded = DummyModuleConfigRoundTrip.from_pretrained(tmp_path, local_files_only=True)
    original = loaded._pretrained_provenance["loaded"].copy()
    assert set(dict(loaded.named_parameters())) <= original
    loaded.requires_grad_(False)
    assert loaded._pretrained_provenance["loaded"] == original
    loaded.requires_grad_(True)
    assert loaded._pretrained_provenance["loaded"] == original
    loaded.reset_parameters()
    assert not loaded._pretrained_provenance["loaded"]
    torch.manual_seed(42)
    expected = DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2)
    expected.load_state_dict(saved.state_dict())
    expected.reset_parameters()
    torch.manual_seed(42)
    replay = DummyModuleConfigRoundTrip.from_pretrained(tmp_path, local_files_only=True)
    replay.reset_parameters()
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(replay.state_dict()[key], value, rtol=0, atol=0)


def test_provenance_sleepfm_supplement_records_encoder_and_source(tmp_path):
    from safetensors.torch import save_file

    from braindecode.models import SleepFM, SleepFMStager

    kwargs = dict(
        n_chans=2, n_times=128, n_outputs=2, sfreq=128, patch_size=64,
        embed_dim=8, drop_prob=0.0,
    )
    stager = SleepFMStager(
        **kwargs, channel_modalities=["A", "B"], max_seq_length=2,
        encoder_num_heads=2, encoder_num_layers=1, encoder_pooling_heads=2,
        encoder_chunk_patches=2, staging_num_heads=2, staging_num_layers=1,
        staging_pooling_heads=2,
    )
    encoder = SleepFM(
        **kwargs, max_seq_length=128, num_heads=2, n_layers=1, pooling_heads=2,
    )
    stager.save_pretrained(tmp_path / "stager")
    encoder.save_pretrained(tmp_path / "encoder")
    head = ("patch_embedding.", "staging_head.", "final_layer.")
    head_only = {k: v for k, v in stager.state_dict().items() if k.startswith(head)}
    save_file(head_only, tmp_path / "stager" / "model.safetensors")
    loaded = SleepFMStager.from_pretrained(
        tmp_path / "stager", encoder_model_name_or_path=tmp_path / "encoder",
        local_files_only=True,
    )
    assert loaded.training is False
    provenance = loaded._pretrained_provenance
    assert set(dict(loaded.named_parameters())) <= provenance["loaded"]
    assert provenance["repo_id"] == str(tmp_path / "stager")
    supplement = provenance["supplementary"]
    assert supplement["repo_id"] == str(tmp_path / "encoder")
    assert supplement["local"] is True
    assert supplement["loaded"] == set(loaded.state_dict()) - set(head_only)
    expected = encoder.state_dict() | head_only
    for key, value in loaded.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    loaded.reset_parameters()
    assert not provenance["loaded"]
    assert not supplement["loaded"]


def test_sleepfm_stager_from_pretrained_eval_and_supplementary_warnings(
    tmp_path, monkeypatch
):
    import warnings

    import huggingface_hub
    from safetensors.torch import save_file

    from braindecode.models import SleepFM, SleepFMStager

    kwargs = dict(
        n_chans=2, n_times=128, n_outputs=2, sfreq=128, patch_size=64,
        embed_dim=8, drop_prob=0.0,
    )
    stager = SleepFMStager(
        **kwargs, channel_modalities=["A", "B"], max_seq_length=2,
        encoder_num_heads=2, encoder_num_layers=6, encoder_pooling_heads=2,
        encoder_chunk_patches=2, staging_num_heads=2, staging_num_layers=1,
        staging_pooling_heads=2,
    )
    encoder = SleepFM(
        **kwargs, max_seq_length=128, num_heads=2, n_layers=6, pooling_heads=2,
    )
    stager.save_pretrained(tmp_path / "full")
    full = SleepFMStager.from_pretrained(tmp_path / "full", local_files_only=True)
    assert full.training is False

    stager.save_pretrained(tmp_path / "stager")
    head = ("patch_embedding.", "staging_head.", "final_layer.")
    head_only = {k: v for k, v in stager.state_dict().items() if k.startswith(head)}
    save_file(head_only, tmp_path / "stager" / "model.safetensors")

    commit = "4261d6581f000000000000000000000000000000"
    snap = tmp_path / "hub" / "models--braindecode--SleepFM" / "snapshots" / commit
    snap.mkdir(parents=True)
    save_file(encoder.state_dict(), snap / "model.safetensors")
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: str(snap / "model.safetensors")
    )
    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda *a, **k: str(snap / "model.safetensors")
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = SleepFMStager.from_pretrained(
            tmp_path / "stager", encoder_revision="main", local_files_only=True
        )
    assert loaded.training is False
    assert not [w for w in caught if "not loaded from" in str(w.message)]
    supplement = loaded._pretrained_provenance["supplementary"]
    assert supplement["repo_id"] == "braindecode/SleepFM"
    assert supplement["revision"] == "main"
    assert supplement["commit"] == commit
    assert f"supplementary: braindecode/SleepFM @ {commit[:7]}" in str(loaded)

    empty_enc = tmp_path / "empty_enc"
    empty_enc.mkdir()
    save_file({"unrelated": torch.zeros(1)}, empty_enc / "model.safetensors")
    with pytest.warns(UserWarning, match="parameters of SleepFMStager were not loaded from"):
        SleepFMStager.from_pretrained(
            tmp_path / "stager", encoder_model_name_or_path=empty_enc, local_files_only=True
        )


def test_provenance_manual_reload_invalidates_source(tmp_path):
    model = EEGNet(n_chans=4, n_times=128, n_outputs=2)
    model.save_pretrained(tmp_path)
    loaded = EEGNet.from_pretrained(tmp_path)
    loaded.load_state_dict(model.state_dict())
    assert "_pretrained_provenance" not in loaded.__dict__
    assert "Pretrained weights:" not in str(loaded)
    assert "Origin unrecorded" in loaded._repr_html_()
    assert "Randomly initialised" not in loaded._repr_html_()


def test_provenance_html_discloses_unbuilt_and_adapted_parameters(tmp_path):
    model = EEGNet(n_chans=4, n_times=128, n_outputs=2)
    model.save_pretrained(tmp_path)
    loaded = EEGNet.from_pretrained(tmp_path)
    loaded.extra = nn.LazyLinear(3)
    page = loaded._repr_html_()
    assert "total unknown" in page and "extra.weight" in page
    assert "100.0%" not in page
    del loaded.extra
    loaded._pretrained_provenance["mixed"] = {"adapted_embedding"}
    loaded._pretrained_provenance["supplementary"] = {"repo_id": "org/encoder", "revision": "123456789"}
    page = loaded._repr_html_()
    assert "lower bound" in page and "adapted tensors excluded" in page.lower()
    assert "parameters in fully loaded tensors; adapted tensors excluded" in str(loaded)
    assert "supplementary: org/encoder @ 1234567" in str(loaded)


def test_provenance_failed_reload_also_invalidates_source(tmp_path):
    model = EEGNet(n_chans=4, n_times=128, n_outputs=2)
    model.save_pretrained(tmp_path)
    loaded = EEGNet.from_pretrained(tmp_path)
    partial = model.state_dict()
    partial.pop(next(iter(partial)))
    with pytest.raises(RuntimeError, match="Missing key"):
        loaded.load_state_dict(partial)
    assert "_pretrained_provenance" not in loaded.__dict__


def test_model_html_has_logo_and_zenodo_citation(tmp_path):
    model = EEGNet(n_chans=4, n_times=128, n_outputs=2)
    page = model._repr_html_()
    assert "braindecode.org/stable/_static/braindecode_long.svg" in page
    assert 'alt="Braindecode"' in page
    assert "Cite Braindecode." in page and "Origin unrecorded" in page
    assert 'href="https://doi.org/10.5281/zenodo.8214376"' in page
    model.save_pretrained(tmp_path)
    assert "Cite Braindecode (Zenodo): https://doi.org/10.5281/zenodo.8214376" in str(
        EEGNet.from_pretrained(tmp_path)
    )


def test_checkpoint_source_without_config(monkeypatch, tmp_path):
    import huggingface_hub

    from braindecode.models.base import _checkpoint_source

    def cached(repo, filename, **kwargs):
        return str(tmp_path / "snapshots" / "abc12345" / filename) if filename == "model.safetensors" else None
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", cached)
    assert _checkpoint_source("org/repo")["commit"] == "abc12345"


def test_labram_reset_classifier_invalidates_head_origin(tmp_path):
    from braindecode.models import Labram
    model = Labram(n_chans=2, n_times=128, n_outputs=2, patch_size=8, embed_dim=8,
                   conv_out_channels=8, n_layers=1, num_heads=2)
    model.save_pretrained(tmp_path)
    loaded = Labram.from_pretrained(tmp_path)
    loaded.reset_classifier(3)
    assert not {"final_layer.weight", "final_layer.bias"} & loaded._pretrained_provenance["loaded"]


def test_model_html_citation_exports_and_dataset_readers(tmp_path):
    import re
    from urllib.parse import unquote

    from huggingface_hub import ModelCardData

    model = EEGNet(n_chans=4, n_times=128, n_outputs=2)
    model.save_pretrained(tmp_path)
    model = EEGNet.from_pretrained(tmp_path)
    model.card_data = ModelCardData(datasets=["nm000139", "on004362", "TUEG", "PREST"])
    page = model._repr_html_()
    exports = re.findall(r'href="data:text/plain;charset=utf-8,([^"]+)" download="([^"]+)"', page)
    assert len(exports) == 2
    texts = {name: unquote(content) for content, name in exports}
    bibtex = texts["braindecode.bib"]
    apa = texts["braindecode-APA.txt"]
    assert "@misc{braindecode," in bibtex and "Guetschel, Pierre" in bibtex
    assert "doi = {10.5281/zenodo.8214376}" in bibtex.lower()
    assert "version =" not in bibtex.lower()
    assert "Guetschel, P." in apa and "[Computer software]. Zenodo." in apa
    assert apa.lower().endswith("https://doi.org/10.5281/zenodo.8214376")
    assert "(version " not in apa.lower()
    assert 'download="braindecode.bib"' in page
    assert 'aria-label="Braindecode APA citation"' in page
    assert "braindecode.datasets.BNCI2014_001.html" in page
    assert "braindecode.datasets.TUH.html" in page
    assert "https://nemar.org/dataset/nm000139" in page
    assert "https://eegdash.org/dataset_summary.html?q=ds004362" in page
    assert "See the checkpoint card for access terms" in page


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"id": "", "stage": "pretraining"}, "id must be"),
        ({"id": " nm000338", "stage": "pretraining"}, "id must be"),
        ({"id": "nm000338\ninjected", "stage": "pretraining"}, "id must be"),
        ({"id": "nm000338\rinjected", "stage": "pretraining"}, "id must be"),
        ({"id": 123, "stage": "pretraining"}, "id must be"),
        ({"id": "private:", "stage": "pretraining"}, "private dataset id"),
        ({"id": "private: hosp", "stage": "pretraining"}, "private dataset id"),
        ({"id": "nm000338", "stage": ""}, "stage must be one of"),
        ({"id": "nm000338", "stage": "unknown"}, "stage must be one of"),
        ({"id": "nm000338", "stage": 1}, "stage must be one of"),
        ({"id": "nm000338", "stage": "pretraining", "split_role": "holdout"}, "split_role must be"),
        ({"id": "nm000338", "stage": "pretraining", "split_role": 0}, "split_role must be"),
        ({"id": "nm000338", "stage": "pretraining", "subjects": ""}, "subjects must be"),
        ({"id": "nm000338", "stage": "pretraining", "subjects": " 1-40 "}, "subjects must be"),
        ({"id": "nm000338", "stage": "pretraining", "subjects": "1-40\n| fake |"}, "subjects must be"),
        ({"id": "nm000338", "stage": "pretraining", "subjects": ["sub-01\r2"]}, "subjects entries"),
        ({"id": "nm000338", "stage": "pretraining", "subjects": []}, "subjects must be"),
        ({"id": "nm000338", "stage": "pretraining", "subjects": ["sub-01", ""]}, "subjects entries"),
        ({"id": "nm000338", "stage": "pretraining", "subjects": [1, 2]}, "subjects entries"),
        ({"id": "nm000338", "stage": "pretraining", "subjects": 42}, "subjects must be"),
        ({"id": "nm000338", "stage": "pretraining", "sessions": "ses-01\nses-02"}, "sessions must be"),
        ({"id": "nm000338", "stage": "pretraining", "sessions": b"ses-01"}, "sessions must be"),
        ({"id": "nm000338", "stage": "pretraining", "sessions": ()}, "sessions must be"),
    ],
)
def test_training_data_entry_validation(kwargs, match):
    from braindecode.models import TrainingDataEntry

    with pytest.raises(ValueError, match=match):
        TrainingDataEntry(**kwargs)


def test_training_data_entry_normalization_and_dict_roundtrip():
    from braindecode.models import TrainingDataEntry

    entry = TrainingDataEntry(
        id="nm000338",
        stage="pretraining",
        subjects=["sub-01", "sub-02"],
        sessions=("ses-01", "ses-02"),
        split_role="train",
    )
    assert entry.subjects == ("sub-01", "sub-02")
    assert entry.sessions == ("ses-01", "ses-02")
    assert not entry.is_private
    as_dict = entry.to_dict()
    assert type(as_dict["subjects"]) is list
    assert type(as_dict["sessions"]) is list
    assert as_dict == {
        "id": "nm000338",
        "stage": "pretraining",
        "subjects": ["sub-01", "sub-02"],
        "sessions": ["ses-01", "ses-02"],
        "split_role": "train",
    }
    assert TrainingDataEntry.from_dict(as_dict) == entry

    private = TrainingDataEntry(id="private:hospital-a", stage="tokenizer")
    assert private.is_private
    assert private.to_dict() == {"id": "private:hospital-a", "stage": "tokenizer"}

    with pytest.raises(ValueError, match="must be a mapping"):
        TrainingDataEntry.from_dict("nm000338")
    with pytest.raises(ValueError, match="unknown field"):
        TrainingDataEntry.from_dict({"id": "nm000338", "stage": "pretraining", "split": "train"})
    with pytest.raises(ValueError, match="missing required field 'stage'"):
        TrainingDataEntry.from_dict({"id": "nm000338"})
    with pytest.raises(ValueError, match="missing required field 'id'"):
        TrainingDataEntry.from_dict({"stage": "pretraining"})


def test_training_data_block_validation_and_from_card_data():
    from huggingface_hub import ModelCardData

    from braindecode.models import TrainingDataBlock, TrainingDataEntry

    entry = TrainingDataEntry(id="nm000338", stage="pretraining")
    block = TrainingDataBlock(entries=[entry], complete=False)
    assert block.entries == (entry,)
    assert block.to_card_dict() == {
        "training_data_complete": False,
        "training_data": [{"id": "nm000338", "stage": "pretraining"}],
    }
    assert TrainingDataBlock(entries=(entry,)).to_card_dict() == {
        "training_data": [{"id": "nm000338", "stage": "pretraining"}],
    }

    assert TrainingDataBlock.from_card_data(None) is None
    assert TrainingDataBlock.from_card_data(ModelCardData(datasets=["TUEG"])) is None
    assert TrainingDataBlock.from_card_data({}) is None

    with pytest.raises(ValueError, match="non-empty sequence"):
        TrainingDataBlock(entries=())
    with pytest.raises(ValueError, match="non-empty sequence"):
        TrainingDataBlock(entries="nm000338")
    with pytest.raises(ValueError, match="TrainingDataEntry"):
        TrainingDataBlock(entries=[{"id": "nm000338", "stage": "pretraining"}])
    with pytest.raises(ValueError, match="complete must be a bool"):
        TrainingDataBlock(entries=(entry,), complete=1)
    with pytest.raises(ValueError, match="complete must be a bool"):
        TrainingDataBlock(entries=(entry,), complete="true")
    with pytest.raises(ValueError, match="training_data_complete requires"):
        TrainingDataBlock.from_card_data({"training_data_complete": False})
    with pytest.raises(ValueError, match="must be a sequence"):
        TrainingDataBlock.from_card_data({"training_data": "nm000338"})
    with pytest.raises(ValueError, match="ModelCardData or mapping"):
        TrainingDataBlock.from_card_data(42)


def test_validate_training_data_conformance():
    from huggingface_hub import ModelCardData

    from braindecode.models import validate_training_data

    # Absent block: allowed by default (e.g. cards without weights), rejected when required.
    assert validate_training_data(None) is None
    assert validate_training_data(ModelCardData(datasets=["TUEG"])) is None
    with pytest.raises(ValueError, match="missing required 'training_data' block"):
        validate_training_data(None, require_block=True)
    with pytest.raises(ValueError, match="missing required 'training_data' block"):
        validate_training_data(ModelCardData(datasets=["TUEG"]), require_block=True)
    with pytest.raises(ValueError, match="require_block must be a bool"):
        validate_training_data({}, require_block=1)

    # Multi-split on one dataset + excluded-only dataset + private corpus.
    card = ModelCardData(
        datasets=["nm000338", "nm000323"],
        training_data_complete=False,
        training_data=[
            {"id": "nm000338", "stage": "pretraining", "subjects": "1-40", "split_role": "train"},
            {"id": "nm000338", "stage": "pretraining", "subjects": "41-47", "split_role": "validation"},
            {"id": "nm000338", "stage": "pretraining", "subjects": "48-54", "split_role": "excluded"},
            {"id": "nm000323", "stage": "finetuning", "sessions": "train", "split_role": "train"},
            {"id": "BNCI2014_001", "stage": "pretraining", "split_role": "excluded"},
            {"id": "private:hospital-a", "stage": "pretraining"},
        ],
    )
    block = validate_training_data(card, require_block=True)
    assert block is not None and block.complete is False and len(block.entries) == 6

    # Private-only corpus with no datasets: field (e.g. brant-pretrained).
    private_only = {
        "training_data_complete": True,
        "training_data": [{"id": "private:clinical-ieeg", "stage": "pretraining"}],
    }
    assert validate_training_data(private_only, require_block=True).entries[0].is_private

    # Scalar string datasets: is accepted.
    scalar_card = {
        "datasets": "nm000338",
        "training_data": [{"id": "nm000338", "stage": "training"}],
    }
    assert validate_training_data(scalar_card, require_block=True).entries[0].id == "nm000338"

    # Drift / disagreement cases must each fail with ValueError.
    with pytest.raises(ValueError, match="Private corpora must not appear"):
        validate_training_data(
            {
                "datasets": ["private:hosp"],
                "training_data": [{"id": "private:hosp", "stage": "pretraining"}],
            }
        )
    with pytest.raises(ValueError, match="Excluded datasets must not appear"):
        validate_training_data(
            {
                "datasets": ["nm000338", "BNCI2014_001"],
                "training_data": [
                    {"id": "nm000338", "stage": "pretraining"},
                    {"id": "BNCI2014_001", "stage": "pretraining", "split_role": "excluded"},
                ],
            }
        )
    with pytest.raises(ValueError, match="missing from card_data.datasets"):
        validate_training_data(
            {
                "datasets": ["nm000338"],
                "training_data": [
                    {"id": "nm000338", "stage": "pretraining"},
                    {"id": "nm000323", "stage": "pretraining"},
                ],
            }
        )
    with pytest.raises(ValueError, match="missing from training_data"):
        validate_training_data(
            {
                "datasets": ["nm000338", "nm000323"],
                "training_data_complete": False,
                "training_data": [{"id": "nm000338", "stage": "pretraining"}],
            }
        )
    for bad_datasets in ("", " nm000338", "nm000338\nfoo", [""], 42):
        with pytest.raises(ValueError, match="card_data.datasets"):
            validate_training_data(
                {
                    "datasets": bad_datasets,
                    "training_data": [{"id": "nm000338", "stage": "pretraining"}],
                }
            )


def test_training_data_hub_roundtrip_markdown_and_display(tmp_path, monkeypatch):
    from braindecode.models import (
        TrainingDataBlock,
        TrainingDataEntry,
        validate_training_data,
    )

    from .test_base import DummyModuleConfigRoundTrip

    model = DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2)
    assert model.training_data is None

    block = TrainingDataBlock(
        entries=(
            TrainingDataEntry(
                id="nm000338",
                stage="pretraining",
                subjects="1-40",
                split_role="train",
            ),
            TrainingDataEntry(
                id="nm000338",
                stage="pretraining",
                subjects=["41", "42"],
                sessions="ses-01",
                split_role="validation",
            ),
            TrainingDataEntry(
                id="BNCI2014_001",
                stage="pretraining",
                split_role="excluded",
            ),
            TrainingDataEntry(id="private:hosp-a", stage="pretraining"),
        ),
        complete=False,
    )

    # Omitted datasets: is auto-derived from non-private, non-excluded entries.
    repo_a = tmp_path / "derived"
    model.save_pretrained(repo_a, model_card_kwargs={"training_data": block})
    readme = (repo_a / "README.md").read_text(encoding="utf-8")
    assert "<!-- braindecode:training-data -->" in readme
    assert "## Training data" in readme
    assert "| `nm000338` | pretraining | train | subjects: 1-40 |" in readme
    assert "| `nm000338` | pretraining | validation | subjects: 41, 42; sessions: ses-01 |" in readme
    assert "**Incomplete list.**" in readme

    restored = DummyModuleConfigRoundTrip.from_pretrained(repo_a)
    assert restored.card_data.datasets == ["nm000338"]
    assert restored.training_data == block
    assert validate_training_data(restored.card_data, require_block=True) == block
    assert "Training data block: 4 entries (incomplete)" in str(restored)
    page = restored._repr_html_()
    assert "Structured training data · 4 entries (incomplete)" in page
    assert "Incomplete list:" in page
    assert "private:hosp-a" in page

    # Raw dict list + training_data_complete=True, private-only leaves datasets unset.
    repo_b = tmp_path / "private_only"
    model.save_pretrained(
        repo_b,
        model_card_kwargs={
            "training_data": [{"id": "private:internal", "stage": "pretraining"}],
            "training_data_complete": True,
        },
    )
    readme_b = (repo_b / "README.md").read_text(encoding="utf-8")
    assert "**Incomplete list.**" not in readme_b
    restored_b = DummyModuleConfigRoundTrip.from_pretrained(repo_b)
    assert restored_b.card_data.datasets is None
    assert restored_b.training_data == TrainingDataBlock(
        entries=(TrainingDataEntry(id="private:internal", stage="pretraining"),),
        complete=True,
    )
    assert "Trained on (model card): private or excluded only (see block below)" in str(
        restored_b
    )
    assert "Training data block: 1 entry (complete)" in str(restored_b)
    assert "Only private or excluded entries listed below." in restored_b._repr_html_()

    # Block with complete=None renders without a bogus (complete)/(incomplete) suffix.
    none_complete = TrainingDataBlock(
        entries=(TrainingDataEntry(id="nm000338", stage="pretraining"),),
        complete=None,
    )
    repo_none = tmp_path / "none_complete"
    model.save_pretrained(
        repo_none,
        model_card_kwargs={"training_data": none_complete, "datasets": None},
    )
    restored_none = DummyModuleConfigRoundTrip.from_pretrained(repo_none)
    assert restored_none.card_data.datasets == ["nm000338"]
    assert restored_none.training_data == none_complete
    text_none = str(restored_none)
    assert "Training data block: 1 entry\n" in text_none
    page_none = restored_none._repr_html_()
    assert "Structured training data · 1 entry</summary>" in page_none
    assert "Incomplete list:" not in page_none

    # Legacy card without training_data still gives model.training_data is None.
    repo_legacy = tmp_path / "legacy"
    model.save_pretrained(repo_legacy, model_card_kwargs={"datasets": ["TUEG"]})
    restored_legacy = DummyModuleConfigRoundTrip.from_pretrained(repo_legacy)
    assert restored_legacy.card_data.datasets == ["TUEG"]
    assert restored_legacy.training_data is None
    assert "Training data block:" not in str(restored_legacy)
    assert "Structured training data" not in restored_legacy._repr_html_()

    # Pipe and backtick characters are escaped/fenced in markdown cells, and HTML is autoescaped.
    escaped_block = TrainingDataBlock(
        entries=(
            TrainingDataEntry(
                id="private:a|b",
                stage="pretraining",
                subjects="<script>1|2`3</script>",
                sessions=("ses|1", "ses`2"),
            ),
            TrainingDataEntry(
                id="private:a`b",
                stage="pretraining",
            ),
            TrainingDataEntry(
                id="private:`edge`",
                stage="pretraining",
            ),
        ),
        complete=True,
    )
    md = escaped_block.to_markdown()
    assert r"| `private:a\|b` | pretraining | — | subjects: <script>1\|2\`3</script>; sessions: ses\|1, ses\`2 |" in md
    assert "| ``private:a`b`` | pretraining | — | — |" in md
    assert "| `` private:`edge` `` | pretraining | — | — |" in md
    assert restored_b.card_data is not None
    restored_b.card_data["training_data"] = escaped_block.to_card_dict()[
        "training_data"
    ]
    escaped_page = restored_b._repr_html_()
    assert "<script>1|2`3</script>" not in escaped_page
    assert "&lt;script&gt;1|2`3&lt;/script&gt;" in escaped_page

    # Public lazy exports resolve to the exact objects in braindecode.models._hub.
    from braindecode.models import _hub

    assert TrainingDataEntry is _hub.TrainingDataEntry
    assert TrainingDataBlock is _hub.TrainingDataBlock
    assert validate_training_data is _hub.validate_training_data
    assert "training_data" in EEGNet.__jit_ignored_attributes__
    assert "training_data" in EEGNet.__jit_unused_properties__

    # TrainingDataBlock(complete=None) can be supplemented by training_data_complete.
    for flag in (True, False):
        card_flag = model.generate_model_card(
            training_data=none_complete, training_data_complete=flag
        )
        assert card_flag.data["training_data_complete"] is flag

    # Existing marked section (including with a blank line after the marker) is
    # replaced idempotently without duplicating sections or trailing newlines.
    template = (
        "---\n{{ card_data }}\n---\n\n# Custom\n\n"
        "<!-- braindecode:training-data -->\n\n## Training data\n\nold table\n\n"
        "## Evaluation\n\nkept section\n\n"
    )
    monkeypatch.setattr(
        model._hub_mixin_info, "model_card_template", template
    )
    replaced_card = model.generate_model_card(
        training_data=none_complete,
        training_data_complete=True,
    )
    assert replaced_card.text.count("<!-- braindecode:training-data -->") == 1
    assert replaced_card.text.count("## Training data") == 1
    assert "old table" not in replaced_card.text
    assert "| `nm000338` | pretraining | — | — |" in replaced_card.text
    assert replaced_card.text.endswith("## Evaluation\n\nkept section\n")
    assert not replaced_card.text.endswith("\n\n")
    monkeypatch.setattr(
        model._hub_mixin_info,
        "model_card_template",
        f"---\n{{{{ card_data }}}}\n---\n{replaced_card.text}",
    )
    re_replaced = model.generate_model_card(
        training_data=none_complete,
        training_data_complete=True,
    )
    assert re_replaced.text == replaced_card.text

    # generate_model_card rejects drift, non-bool completeness (before conflict), and empty blocks.
    with pytest.raises(ValueError, match="missing from card_data.datasets"):
        model.generate_model_card(datasets=[], training_data=block)
    with pytest.raises(ValueError, match="conflicts with"):
        model.generate_model_card(training_data=block, training_data_complete=True)
    for existing_flag in (True, False):
        with pytest.raises(ValueError, match="complete must be a bool"):
            model.generate_model_card(
                training_data=TrainingDataBlock(
                    entries=none_complete.entries, complete=existing_flag
                ),
                training_data_complete=0,
            )
    with pytest.raises(ValueError, match="training_data_complete requires"):
        model.generate_model_card(training_data_complete=True)
    with pytest.raises(ValueError, match="non-empty sequence"):
        model.generate_model_card(training_data=[])


@pytest.mark.parametrize(
    "bad_frontmatter",
    [
        "datasets:\n- TUEG\ntraining_data: TUEG\n",
        "datasets:\n- TUEG\ntraining_data: []\n",
        "datasets:\n- TUEG\ntraining_data_complete: true\n",
        "datasets:\n- TUEG\ntraining_data:\n- id: TUEG\n  stage: future_stage\n",
        "datasets:\n- TUEG\ntraining_data:\n- id: TUEG\n  stage: pretraining\n  extra_key: 1\n",
        "datasets:\n- TUEG\ntraining_data:\n- id: TUEG\n  stage: pretraining\n  1: foo\n  extra: bar\n",
        "datasets:\n- TUEG\ntraining_data:\n- id: TUEG\n  stage: pretraining\n  subjects: [1, 2]\n",
    ],
)
def test_malformed_training_data_card_does_not_crash_display(tmp_path, bad_frontmatter):
    from .test_base import DummyModuleConfigRoundTrip

    model = DummyModuleConfigRoundTrip(n_chans=2, n_times=8, n_outputs=2)
    model.save_pretrained(tmp_path)
    (tmp_path / "README.md").write_text(
        f"---\n{bad_frontmatter}---\n# Foreign card\n", encoding="utf-8"
    )
    restored = DummyModuleConfigRoundTrip.from_pretrained(tmp_path)
    assert restored.card_data.datasets == ["TUEG"]
    # Explicit accessor still strictly validates and raises ValueError.
    with pytest.raises(ValueError):
        _ = restored.training_data
    # Display paths degrade gracefully to training_data=None without crashing.
    text = str(restored)
    assert "Trained on (model card): TUEG" in text
    assert "Training data block:" not in text
    page = restored._repr_html_()
    assert "TUEG" in page
    assert "Structured training data" not in page


def test_training_data_property_does_not_break_torchscript():
    model = EEGNet(n_chans=4, n_times=128, n_outputs=2).eval()
    scripted = torch.jit.script(model)
    x = torch.randn(2, 4, 128)
    torch.testing.assert_close(scripted(x), model(x))
