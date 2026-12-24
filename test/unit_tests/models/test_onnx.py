"""Public ONNX export and runtime parity checks."""

import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial, partialmethod
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.onnx import export as torch_export

from braindecode import models
from braindecode.models import util
from braindecode.models._summary import _resolve_kwargs
from test.unit_tests.models import _onnx
from test.unit_tests.models._fixtures import (
    _architecture_kwargs,
    _build_case,
    _get_signal_params,
    _tensor_leaves,
)
from test.unit_tests.models._onnx import requires_onnx_export


@pytest.fixture
def model():
    net = models.EEGNet(
        n_chans=3, n_times=1000, n_outputs=2, final_layer_with_constraint=True
    )
    net.train()
    net.final_layer.eval()
    return net


def _state(model):
    # Lazy parameters have no storage to clone before their first forward.
    return {
        k: None if torch.nn.parameter.is_lazy(v) else v.clone()
        for k, v in model.state_dict().items()
    }


@contextmanager
def _unchanged(model):
    before = _state(model)
    modes = [m.training for m in model.modules()]
    rng = torch.get_rng_state()
    yield
    assert torch.equal(torch.get_rng_state(), rng)
    assert [m.training for m in model.modules()] == modes
    torch.testing.assert_close(_state(model), before, atol=0, rtol=0)


@requires_onnx_export
def test_export_onnx_inferred_input(model, tmp_path):
    import onnx

    model.double().cpu()
    path = tmp_path / "model.onnx"
    with _unchanged(model):
        program = models.export_onnx(model, path, input_names=["eeg"])
    assert isinstance(program, torch.onnx.ONNXProgram)
    (signal,) = onnx.load(path).graph.input
    assert signal.name == "eeg"
    assert signal.type.tensor_type.elem_type == onnx.TensorProto.DOUBLE
    assert [d.dim_value for d in signal.type.tensor_type.shape.dim] == [1, 3, 1000]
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


def _fail_after_save(*args, **kwargs):
    torch_export(*args, **kwargs)
    raise RuntimeError("injected save failure")


def _force_external(*args, **kwargs):
    kwargs["external_data"] = True
    return torch_export(*args, **kwargs)


def _fail_publication(source, graph, destination):
    if destination == graph:
        raise RuntimeError("injected publication failure")
    return Path.replace(source, destination)


def test_export_onnx_failure_restores_state(model, previous_graph, monkeypatch):
    x = torch.randn(2, 3, 1000)
    original = x.clone()
    monkeypatch.setattr(torch.onnx, "export", _fail_capture)
    with _unchanged(model), pytest.raises(RuntimeError, match="injected capture"):
        models.export_onnx(model, previous_graph, x)
    assert torch.equal(x, original)


@requires_onnx_export
def test_onnx_publication_failure(model, previous_graph):
    fail = partialmethod(_fail_publication, previous_graph)
    with (
        patch.object(type(previous_graph), "replace", fail),
        pytest.raises(RuntimeError, match="injected publication"),
    ):
        models.export_onnx(model, previous_graph, external_data=True)


@requires_onnx_export
@pytest.mark.parametrize(
    "failure, external, error, message",
    [
        (_fail_after_save, True, RuntimeError, "injected save"),
        (_force_external, False, ValueError, "external_data=True"),
        (None, True, RuntimeError, "did not return an ONNX program"),
    ],
)
def test_onnx_save_failure(model, previous_graph, failure, external, error, message):
    with (
        patch.object(torch.onnx, "export", side_effect=failure, return_value=None),
        pytest.raises(error, match=message),
    ):
        models.export_onnx(model, previous_graph, external_data=external)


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


def test_onnx_comparison():
    features = np.array([[1, 2]], dtype=np.float32)
    indices = np.array([[20_000, 20_001]], dtype=np.int64)
    expected = {
        "features": torch.from_numpy(features),
        "indices": (torch.from_numpy(indices),),
    }
    _onnx.assert_outputs([features, indices], expected)
    for invalid in (
        [features],
        [indices, features],
        [features.astype(float), indices],
        [features.ravel(), indices],
        [features, indices + 1],
    ):
        with pytest.raises(AssertionError):
            _onnx.assert_outputs(invalid, expected)
    with pytest.raises(AssertionError):
        _onnx.assert_outputs(
            [np.array([np.inf])], torch.tensor([torch.inf], dtype=torch.float64)
        )


@requires_onnx_export
def test_export_onnx_roundtrip(model, tmp_path):
    _onnx.check_onnx(model.eval(), torch.randn(2, 3, 1000), tmp_path)


def _onnx_model_case(name):
    from test.unit_tests.models import test_brainomni, test_models

    torch.manual_seed(42)
    builders = {
        "GCNsNet": partial(models.GCNsNet, n_chans=3, n_times=32, n_outputs=2),
        "BrainOmni": test_brainomni._small_brainomni,
        "BrainTokenizer": test_brainomni._small_tokenizer,
        "NeuroRVQTokenizer": partial(
            test_models._small_neurorvq_tokenizer, statistic_code_usage=True
        ),
        "TFMTokenizer": partial(
            test_models._small_tfm_tokenizer, n_chans=3, n_times=500
        ),
    }
    model = builders[name]().eval()
    return model, torch.randn(2, model.n_chans, model.n_times)


@pytest.mark.parametrize("name", _onnx.NEEDS_FIT)
def test_onnx_cold_state(name, tmp_path):
    model, x = _onnx_model_case(name)
    path = tmp_path / "model.onnx"
    for example in (x, None):
        with (
            _unchanged(model),
            pytest.raises(ValueError, match="fit_graph|initialize|checkpoint"),
        ):
            models.export_onnx(model, path, example)
        assert not path.exists()


@pytest.mark.parametrize("name", (*_onnx.NEEDS_FIT, "TFMTokenizer"))
@requires_onnx_export
@torch.no_grad()
def test_onnx_fitted_state(name, tmp_path):
    model, x = _onnx_model_case(name)
    _onnx.prepare_onnx_case(model, torch.randn(128, *x.shape[1:]))
    path = tmp_path / "model.onnx"
    with (
        patch.object(torch.onnx, "export", _fail_after_save),
        _unchanged(model),
        pytest.raises(RuntimeError, match="injected save"),
    ):
        models.export_onnx(model, path, x)

    assert not path.exists()
    with _unchanged(model):
        program = models.export_onnx(model, path, x)
    assert path.is_file()
    if name == "NeuroRVQTokenizer":
        captured = program.exported_program.module()
        with _unchanged(captured):
            captured(x)
        target, reconstruction = model(x)
        assert target.shape == reconstruction.shape
        _onnx.check_predictions(path, model, x)


class _ExportOutputs(torch.nn.Module):
    """Select tokens or ordered feature tensors for export."""

    def __init__(self, model, *, tokenize=False):
        super().__init__()
        self.model = model
        self.tokenize = tokenize

    def forward(self, x):
        if self.tokenize:
            return self.model.tokenize(x)
        out = self.model(x, return_features=True)
        keys = ("features", "embedding", "cls_token", "tokens")
        return tuple(out[key] for key in keys if out.get(key) is not None)


@requires_onnx_export
@pytest.mark.parametrize(
    "name", ["BrainTokenizer", "NeuroRVQTokenizer", "TFMTokenizer"]
)
@torch.no_grad()
def test_onnx_tokenize(name, tmp_path):
    model, x = _onnx_model_case(name)
    if name in _onnx.NEEDS_FIT:
        model.tokenize(torch.randn(128, *x.shape[1:]))
    wrapper = _ExportOutputs(model, tokenize=True).eval()
    assert any(t.dtype == torch.long for t in _tensor_leaves(wrapper(x)))
    _onnx.check_onnx(wrapper, x, tmp_path)


@requires_onnx_export
def test_onnx_gcnsnet_needs_materialized_parameters(tmp_path):
    model, x = _onnx_model_case("GCNsNet")
    model.fit_graph(torch.randn_like(x))
    assert any(torch.nn.parameter.is_lazy(p) for p in model.parameters())
    path = tmp_path / "model.onnx"
    with _unchanged(model), pytest.raises(ValueError, match="uninitialized.*forward"):
        models.export_onnx(model, path, x)
    assert not path.exists()

    with torch.no_grad():
        model(x)
    _onnx.check_onnx(model, x, tmp_path)


@pytest.fixture
def eegnet():
    return _build_case("EEGNet", ["n_outputs", "n_times", "chs_info", "sfreq"], None)


@requires_onnx_export
def test_onnx_dynamic_batch(eegnet, tmp_path):
    model, x = eegnet
    _onnx.check_onnx(
        model,
        x,
        tmp_path,
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        probes=[torch.randn(n, *x.shape[1:]) for n in (3, 1)],
    )


@requires_onnx_export
def test_onnx_adapt_input(eegnet, tmp_path):
    model, x = eegnet
    model.adapt_input(chs_info=model.chs_info[::-1], sfreq=500)
    with pytest.raises(ValueError, match="example_input"):
        models.export_onnx(model, tmp_path / "model.onnx")
    _onnx.check_onnx(model, torch.randn(*x.shape[:-1], 2 * x.shape[-1]), tmp_path)


@pytest.mark.parametrize("name,count", [("EEGNet", 2), ("Labram", 4)])
@requires_onnx_export
@torch.no_grad()
def test_onnx_features(name, count, tmp_path):
    kwargs = (
        {"chs_info": util._get_labram_chs_info(), "n_times": 200, "num_layers": 1}
        if name == "Labram"
        else None
    )
    model, x = _build_case(name, ["n_outputs", "n_times", "chs_info"], kwargs)
    wrapper = _ExportOutputs(model).eval()
    assert len(wrapper(x)) == count
    _onnx.check_onnx(wrapper, x, tmp_path)


@pytest.mark.parametrize("device", ["cuda", "mps", "xpu", "hpu"])
@requires_onnx_export
def test_onnx_accelerator(device, eegnet, tmp_path):
    backend = getattr(torch, device, None)
    if backend is None or not backend.is_available():
        pytest.skip(f"{device} is unavailable")
    model, x = eegnet
    _onnx.check_onnx(model.to(device), x.to(device), tmp_path)
    assert next(model.parameters()).device.type == device


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,required,signal",
    [
        pytest.param(name, required, signal, id=name)
        for name, required, signal in util.models_mandatory_parameters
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
        model = util.models_dict[name](**kwargs).eval()
        x = torch.randn(2, channels, samples)
        _onnx.prepare_onnx_case(model, torch.randn_like(x))
        _onnx.check_onnx(model, x, tmp_path, external_data=True)


@requires_onnx_export
@pytest.mark.parametrize("external_data", [False, True])
@torch.no_grad()
def test_onnx_replacement(tmp_path, external_data):
    import onnx

    model = models.EEGNet(n_chans=3, n_times=1000, n_outputs=2).eval()
    path = tmp_path / "model.onnx"
    path.touch(mode=0o600)
    models.export_onnx(model, path, external_data=external_data)
    x = torch.randn(*model.input_shape)
    expected = model(x)
    del model

    files = list(tmp_path.iterdir())
    assert len(files) == (2 if external_data else 1)
    if os.name == "posix":
        assert all(stat.S_IMODE(file.stat().st_mode) == 0o600 for file in files)
    graph = onnx.load(path, load_external_data=False).graph
    assert any(t.external_data for t in graph.initializer) == external_data
    session = _onnx.load_onnx(path)
    _onnx.assert_outputs(
        session.run(None, {session.get_inputs()[0].name: x.numpy()}), expected
    )


def test_onnx_protobuf_limit(model, previous_graph):
    limit = ValueError(
        "The proto size is larger than the 2 GB limit. Use save_as_external_data."
    )
    with (
        patch.object(torch.onnx, "export", side_effect=limit),
        pytest.raises(ValueError) as exc,
    ):
        models.export_onnx(model, previous_graph)
    assert exc.value is limit


@requires_onnx_export
def test_onnx_syncnet_negative_beta(tmp_path):
    model = models.SyncNet(
        n_chans=3, n_times=1000, n_outputs=2, beta_init_values=(-0.001, -0.001)
    )
    x = torch.randn(2, 3, 1000)
    with _unchanged(model), pytest.raises(ValueError, match="beta.*eval"):
        models.export_onnx(model, tmp_path / "model.onnx", x)

    with torch.no_grad():
        model.eval()(x)
    _onnx.check_onnx(model, x, tmp_path)


@requires_onnx_export
def test_onnx_explicit_weight_inputs(tmp_path):
    linear = torch.nn.Linear(3, 2)
    x = torch.randn(2, 3)
    path = tmp_path / "linear.onnx"
    opts = dict(export_params=False, keep_initializers_as_inputs=True)
    models.export_onnx(linear, path, x, input_names=["x"], **opts)
    session = _onnx.load_onnx(path)
    feed = {k: v.numpy() for k, v in linear.state_dict().items()}
    _onnx.assert_outputs(session.run(None, {"x": x.numpy(), **feed}), linear(x))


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
