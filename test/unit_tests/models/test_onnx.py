"""Public ONNX export and runtime parity checks."""

import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partialmethod
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from braindecode import models
from braindecode.models._summary import _resolve_kwargs
from braindecode.models.util import models_dict, models_mandatory_parameters
from test.unit_tests.models._fixtures import (
    _architecture_kwargs,
    _build_case,
    _get_signal_params,
    _tensor_leaves,
)
from test.unit_tests.models._onnx import (
    NEEDS_FIT,
    assert_outputs,
    check_onnx,
    load_onnx,
    prepare_onnx_case,
    requires_onnx_export,
)


@pytest.fixture
def model():
    model = models.EEGNet(
        n_chans=3, n_times=1000, n_outputs=2, final_layer_with_constraint=True
    )
    model.train()
    model.final_layer.eval()
    return model


@requires_onnx_export
def test_export_onnx_inferred_input(model, tmp_path):
    import onnx

    path = tmp_path / "model.onnx"
    rng = torch.get_rng_state()
    program = models.export_onnx(model, path, input_names=["eeg"])
    assert isinstance(program, torch.onnx.ONNXProgram)
    (signal,) = onnx.load(path).graph.input
    assert signal.name == "eeg"
    assert [d.dim_value for d in signal.type.tensor_type.shape.dim] == [1, 3, 1000]
    assert model.training and not model.final_layer.training
    assert torch.equal(torch.get_rng_state(), rng)
    assert list(tmp_path.iterdir()) == [path]


@pytest.fixture
def previous_graph(tmp_path):
    """A failed export must leave the original file and no temporary weights."""
    path = tmp_path / "model.onnx"
    path.write_bytes(b"previous")
    yield path
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def _fail_capture(model, args, **kwargs):
    model(*args)
    torch.rand(1)
    args[0].zero_()
    raise RuntimeError("injected capture failure")


def _fail_after_save(program, save, destination, **kwargs):
    save(program, destination, **kwargs)
    raise RuntimeError("injected save failure")


def _save_external(program, save, destination, **kwargs):
    kwargs["external_data"] = True
    save(program, destination, **kwargs)


def _patch_save(monkeypatch, replacement=_fail_after_save):
    program = torch.onnx.ONNXProgram
    monkeypatch.setattr(program, "save", partialmethod(replacement, program.save))


def _fail_publication(source, graph, destination):
    if destination == graph:
        raise RuntimeError("injected publication failure")
    return Path.replace(source, destination)


def test_export_onnx_failure_restores_state(model, previous_graph, monkeypatch):
    x = torch.randn(2, 3, 1000)
    original = x.clone()
    modes = [module.training for module in model.modules()]
    rng = torch.get_rng_state()
    before = deepcopy(model.state_dict())

    monkeypatch.setattr(torch.onnx, "export", _fail_capture)
    with pytest.raises(RuntimeError, match="injected capture failure"):
        models.export_onnx(model, previous_graph, x)
    assert [module.training for module in model.modules()] == modes
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(x, original)
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)


@pytest.mark.parametrize("failure", ["save", "replace", "missing_program"])
@requires_onnx_export
def test_export_onnx_save_failure_preserves_previous_file(
    model, previous_graph, monkeypatch, failure
):
    if failure == "save":
        _patch_save(monkeypatch)
    elif failure == "replace":
        monkeypatch.setattr(
            type(previous_graph),
            "replace",
            partialmethod(_fail_publication, previous_graph),
        )
    else:
        monkeypatch.setattr(torch.onnx, "export", Mock(return_value=None))
    with pytest.raises(RuntimeError, match="injected|did not return an ONNX program"):
        models.export_onnx(model, previous_graph, external_data=True)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"f": "other.onnx"}, "use path"),
        ({"dynamo": False}, "dynamo=True"),
        ({"export_params": False}, "keep_initializers_as_inputs"),
    ],
)
def test_export_onnx_invalid_options(model, previous_graph, kwargs, message):
    with pytest.raises(ValueError, match=message):
        models.export_onnx(model, previous_graph, **kwargs)


@pytest.mark.parametrize("model_cls", [models.TCN, models.BDTCN])
def test_export_onnx_needs_example(model_cls, tmp_path):
    with pytest.raises(ValueError, match="example_input"):
        models.export_onnx(model_cls(n_chans=3, n_outputs=2), tmp_path / "model.onnx")


@pytest.mark.parametrize("package", ["onnx", "onnxscript"])
def test_export_onnx_missing_packages(model, tmp_path, monkeypatch, package):
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ImportError, match="pip install onnx onnxscript"):
        models.export_onnx(model, tmp_path / "model.onnx")


@pytest.mark.parametrize(
    "bad", ["dropped", "swapped", "dtype", "shape", "nonfinite", "integer"]
)
def test_onnx_comparison(bad):
    features = np.array([[1.0, 2.0]], dtype=np.float32)
    indices = np.array([[20_000, 20_001]], dtype=np.int64)
    expected = {
        "features": torch.tensor([[1.0, 2.0]]),
        "indices": (torch.tensor([[20_000, 20_001]]),),
    }
    assert_outputs([features, indices], expected)
    incorrect = {
        "dropped": [features],
        "swapped": [indices, features],
        "dtype": [features.astype(np.float64), indices],
        "shape": [features.reshape(2), indices],
        "nonfinite": [np.full_like(features, np.inf), indices],
        "integer": [features, indices + 1],
    }
    if bad == "nonfinite":
        expected["features"] = torch.full((1, 2), torch.inf)
    with pytest.raises(AssertionError):
        assert_outputs(incorrect[bad], expected)


@requires_onnx_export
def test_export_onnx_roundtrip(model, tmp_path):
    check_onnx(model.eval(), torch.randn(2, 3, 1000), tmp_path)


def _onnx_model_case(name):
    torch.manual_seed(42)
    _, required, signal = next(p for p in models_mandatory_parameters if p[0] == name)
    small_brain = dict(
        sfreq=256.0,
        n_times=256,
        n_neuro=3,
        n_filters=8,
        emb_dim=16,
        codebook_dim=16,
        codebook_size=32,
        num_quantizers=2,
    )
    overrides = {
        "GCNsNet": dict(n_times=32),
        "BrainTokenizer": small_brain,
        "BrainOmni": small_brain | dict(lm_dim=16, num_heads=4, depth=2),
        "NeuroRVQTokenizer": dict(
            encoder_depth=1,
            decoder_depth=1,
            out_chans=4,
            n_code=16,
            code_dim=16,
            num_quantizers=2,
            statistic_code_usage=True,
        ),
        "TFMTokenizer": dict(
            n_times=500,
            embed_dim=16,
            codebook_size=32,
            freq_encoder_depth=1,
            temporal_encoder_depth=1,
            decoder_depth=1,
        ),
    }
    assert signal is None or isinstance(signal, dict)
    return _build_case(name, required, (signal or {}) | overrides[name])


@pytest.mark.parametrize("name", NEEDS_FIT)
@pytest.mark.parametrize("infer_input", [False, True], ids=["example", "inferred"])
def test_onnx_cold_state(name, infer_input, tmp_path):
    model, x = _onnx_model_case(name)
    is_lazy = torch.nn.parameter.is_lazy
    path = tmp_path / "model.onnx"
    lazy = [key for key, p in model.named_parameters() if is_lazy(p)]
    before = {key: t.clone() for key, t in model.state_dict().items() if not is_lazy(t)}
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="fit_graph|initialize|checkpoint"):
        models.export_onnx(model, path, None if infer_input else x)
    assert not path.exists()
    assert torch.equal(torch.get_rng_state(), rng)
    assert [key for key, p in model.named_parameters() if is_lazy(p)] == lazy
    state = model.state_dict()
    assert set(state) == set(before) | set(lazy)
    for key, tensor in before.items():
        assert torch.equal(state[key], tensor)


@pytest.mark.parametrize("name", (*NEEDS_FIT, "TFMTokenizer"))
@pytest.mark.parametrize("fail_save", [False, True], ids=["saved", "failed"])
@requires_onnx_export
def test_onnx_fitted_state(name, fail_save, tmp_path, monkeypatch):
    model, x = _onnx_model_case(name)
    prepare_onnx_case(model, torch.randn(128, *x.shape[1:]))
    before = deepcopy(model.state_dict())
    rng = torch.get_rng_state()
    path = tmp_path / "model.onnx"
    if fail_save:
        _patch_save(monkeypatch)
        with pytest.raises(RuntimeError, match="injected save failure"):
            models.export_onnx(model, path, x)
    else:
        program = models.export_onnx(model, path, x)
    assert path.exists() != fail_save
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)
    assert torch.equal(torch.get_rng_state(), rng)

    if name == "NeuroRVQTokenizer" and not fail_save:
        captured = program.exported_program.module()
        captured_before = deepcopy(captured.state_dict())
        with torch.no_grad():
            captured(x)
        torch.testing.assert_close(
            captured.state_dict(), captured_before, atol=0, rtol=0
        )
        with torch.no_grad():
            target, reconstruction = model(x)
        assert target.shape == reconstruction.shape
        check_onnx(model, x, tmp_path)


class _ExportOutputs(torch.nn.Module):
    """Select tokens or an ordered tuple of feature tensors for export."""

    def __init__(self, model, keys=()):
        super().__init__()
        self.model = model
        self.keys = keys

    def forward(self, x):
        if not self.keys:
            return self.model.tokenize(x)
        out = self.model(x, return_features=True)
        return tuple(out[key] for key in self.keys if out.get(key) is not None)


@pytest.mark.parametrize(
    "name", ["BrainTokenizer", "NeuroRVQTokenizer", "TFMTokenizer"]
)
@requires_onnx_export
def test_onnx_tokenize(name, tmp_path):
    model, x = _onnx_model_case(name)
    with torch.no_grad():
        if name != "TFMTokenizer":
            model.tokenize(torch.randn(128, *x.shape[1:]))
        wrapper = _ExportOutputs(model).eval()
        assert any(t.dtype == torch.long for t in _tensor_leaves(wrapper(x)))
    check_onnx(wrapper, x, tmp_path)


@requires_onnx_export
def test_onnx_gcnsnet_needs_materialized_parameters(tmp_path):
    model, x = _onnx_model_case("GCNsNet")
    model.fit_graph(torch.randn_like(x))
    is_lazy = torch.nn.parameter.is_lazy
    lazy = [name for name, p in model.named_parameters() if is_lazy(p)]
    assert lazy
    rng = torch.get_rng_state()
    path = tmp_path / "model.onnx"
    with pytest.raises(ValueError, match="uninitialized.*forward"):
        models.export_onnx(model, path, x)
    assert not path.exists()
    assert [name for name, p in model.named_parameters() if is_lazy(p)] == lazy
    assert torch.equal(torch.get_rng_state(), rng)
    with torch.no_grad():
        model(x)
    check_onnx(model, x, tmp_path)


@pytest.fixture
def eegnet_onnx_case():
    return _build_case("EEGNet", ["n_outputs", "n_times", "chs_info", "sfreq"], None)


@requires_onnx_export
def test_onnx_dynamic_batch(eegnet_onnx_case, tmp_path):
    model, x = eegnet_onnx_case
    check_onnx(
        model,
        x,
        tmp_path,
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        probes=[torch.randn(n, *x.shape[1:]) for n in (3, 1)],
    )


@requires_onnx_export
def test_onnx_adapt_input(eegnet_onnx_case, tmp_path):
    model, x = eegnet_onnx_case
    model.adapt_input(chs_info=model.chs_info[::-1], sfreq=500)
    with pytest.raises(ValueError, match="example_input"):
        models.export_onnx(model, tmp_path / "model.onnx")
    check_onnx(model, torch.randn(*x.shape[:-1], 2 * x.shape[-1]), tmp_path)


@pytest.mark.parametrize("name,count", [("EEGNet", 2), ("Labram", 4)])
@requires_onnx_export
def test_onnx_features(name, count, eegnet_onnx_case, tmp_path):
    from braindecode.models.util import _get_labram_chs_info

    model, x = eegnet_onnx_case
    if name == "Labram":
        model, x = _build_case(
            name,
            ["n_outputs"],
            {"chs_info": _get_labram_chs_info(), "n_times": 200, "num_layers": 1},
        )
    wrapper = _ExportOutputs(
        model, ("features", "embedding", "cls_token", "tokens")
    ).eval()
    with torch.no_grad():
        assert len(wrapper(x)) == count
    check_onnx(wrapper, x, tmp_path)


@requires_onnx_export
def test_onnx_dtype_device(tmp_path):
    import onnx

    model = models.EEGNet(n_chans=3, n_times=1000, n_outputs=2).double().cpu()
    original_device = next(model.parameters()).device
    path = tmp_path / "model.onnx"
    models.export_onnx(model, path)
    (signal,) = onnx.load(path).graph.input
    assert signal.type.tensor_type.elem_type == onnx.TensorProto.DOUBLE
    assert next(model.parameters()).device == original_device


@pytest.mark.parametrize("device", ["cuda", "mps", "xpu", "hpu"])
@requires_onnx_export
def test_onnx_accelerator(device, eegnet_onnx_case, tmp_path):
    backend = getattr(torch, device, None)
    if backend is None or not backend.is_available():
        pytest.skip(f"{device} is unavailable")
    model, x = eegnet_onnx_case
    check_onnx(model.to(device), x.to(device), tmp_path)
    assert next(model.parameters()).device.type == device


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,required,signal",
    [
        pytest.param(name, required, signal, id=name)
        for name, required, signal in models_mandatory_parameters
        if _architecture_kwargs(name)
    ],
)
@requires_onnx_export
def test_onnx_full_size(name, required, signal, tmp_path):
    kwargs, _, (channels, samples) = _resolve_kwargs(name, required, signal)
    if name == "MEGXL":
        # Keep the registry window to fit all eight layers in memory.
        kwargs = _get_signal_params(signal, required)
        kwargs.pop("num_layers")
        channels, samples = len(kwargs["chs_info"]), kwargs["n_times"]
    assert _architecture_kwargs(name).keys().isdisjoint(kwargs)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = models_dict[name](**kwargs).eval()
        x = torch.randn(2, channels, samples)
        prepare_onnx_case(model, torch.randn_like(x))
        check_onnx(model, x, tmp_path, external_data=True)


@requires_onnx_export
def test_onnx_external_data(tmp_path):
    import onnx

    model = models.EEGNet(n_chans=3, n_times=1000, n_outputs=2).eval()
    path = tmp_path / "model.onnx"
    program = models.export_onnx(model, path, external_data=True)
    x = torch.randn(1, 3, 1000)
    with torch.no_grad():
        expected = model(x)
    del model, program

    graph = onnx.load(path, load_external_data=False).graph
    assert any(t.external_data for t in graph.initializer)
    session = load_onnx(path)
    assert_outputs(
        session.run(None, {session.get_inputs()[0].name: x.numpy()}), expected
    )


@requires_onnx_export
@pytest.mark.parametrize("failure", ["sidecar", "protobuf"])
def test_onnx_oversized_single_file(model, previous_graph, monkeypatch, failure):
    limit = ValueError(
        "The proto size is larger than the 2 GB limit. Use save_as_external_data."
    )
    if failure == "protobuf":
        monkeypatch.setattr(torch.onnx.ONNXProgram, "save", Mock(side_effect=limit))
    else:
        _patch_save(monkeypatch, _save_external)
    with pytest.raises(ValueError, match="external_data") as exc:
        models.export_onnx(model, previous_graph)
    if failure == "protobuf":
        assert exc.value is limit
    else:
        assert "external_data=True" in str(exc.value)


@requires_onnx_export
def test_onnx_syncnet_negative_beta(tmp_path):
    model = models.SyncNet(
        n_chans=3, n_times=1000, n_outputs=2, beta_init_values=(-0.001, -0.001)
    )
    x = torch.randn(2, 3, 1000)
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="beta.*eval"):
        models.export_onnx(model, tmp_path / "model.onnx", x)
    assert model.training
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)

    with torch.no_grad():
        model.eval()(x)
    check_onnx(model, x, tmp_path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("external_data", [False, True])
@requires_onnx_export
def test_onnx_private_replacement(model, tmp_path, external_data):
    path = tmp_path / "model.onnx"
    path.touch(mode=0o600)
    models.export_onnx(model, path, external_data=external_data)
    files = list(tmp_path.iterdir())
    assert len(files) == (2 if external_data else 1)
    for file in files:
        assert stat.S_IMODE(file.stat().st_mode) == 0o600


@requires_onnx_export
def test_onnx_explicit_weight_inputs(tmp_path):
    linear = torch.nn.Linear(3, 2)
    x = torch.randn(2, 3)
    path = tmp_path / "linear.onnx"
    models.export_onnx(
        linear,
        path,
        x,
        export_params=False,
        keep_initializers_as_inputs=True,
        input_names=["x"],
    )
    session = load_onnx(path)
    feed = {k: v.numpy() for k, v in linear.state_dict().items()}
    assert_outputs(session.run(None, {"x": x.numpy(), **feed}), linear(x))


def test_onnx_capture_does_not_leak_to_training(monkeypatch):
    # Simulate the process-global flag while a separate thread runs an export.
    monkeypatch.setattr(torch.onnx, "is_in_onnx_export", Mock(return_value=True))
    model, x = _onnx_model_case("NeuroRVQTokenizer")
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(model.tokenize, x).result()
    state = model.state_dict()
    codebooks = [
        key.removesuffix(".initted") for key in state if key.endswith(".initted")
    ]
    assert codebooks
    for prefix in codebooks:
        assert state[prefix + ".initted"].item() == 1
        assert state[prefix + ".weight"].count_nonzero() > 0
