"""Public ONNX export and runtime parity checks."""

import sys
from copy import deepcopy

import numpy as np
import pytest
import torch

from braindecode import models


@pytest.fixture
def model():
    model = models.EEGNet(
        n_chans=3, n_times=1000, n_outputs=2, final_layer_with_constraint=True
    )
    model.train()
    model.final_layer.eval()
    return model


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


def test_export_onnx_failure_restores_state(model, tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"previous")
    x = torch.randn(2, 3, 1000)
    original = x.clone()
    modes = [module.training for module in model.modules()]
    rng = torch.get_rng_state()
    before = deepcopy(model.state_dict())

    def fail(model, args, **kwargs):
        model(*args)
        torch.rand(1)
        args[0].zero_()
        raise RuntimeError("injected capture failure")

    monkeypatch.setattr(torch.onnx, "export", fail)
    with pytest.raises(RuntimeError, match="injected capture failure"):
        models.export_onnx(model, path, x)

    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]
    assert [module.training for module in model.modules()] == modes
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(x, original)
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)


@pytest.mark.parametrize("failure", ["save", "replace"])
def test_export_onnx_save_failure_preserves_previous_file(
    model, tmp_path, monkeypatch, failure
):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"previous")
    if failure == "save":
        save = torch.onnx.ONNXProgram.save

        def fail_save(program, destination, **kwargs):
            save(program, destination, **kwargs)
            raise RuntimeError("injected save failure")

        monkeypatch.setattr(torch.onnx.ONNXProgram, "save", fail_save)
    else:
        replace = type(path).replace

        def fail_publication(source, destination):
            if destination == path:
                raise RuntimeError("injected publication failure")
            return replace(source, destination)

        monkeypatch.setattr(type(path), "replace", fail_publication)
    with pytest.raises(RuntimeError, match="injected"):
        models.export_onnx(model, path, external_data=True)

    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_export_onnx_rejects_exporter_destination(model, tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="use path"):
        models.export_onnx(model, path, f=path)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_export_onnx_needs_example(tmp_path):
    with pytest.raises(ValueError, match="example_input"):
        models.export_onnx(models.TCN(n_chans=3, n_outputs=2), tmp_path / "model.onnx")


@pytest.mark.parametrize("package", ["onnx", "onnxscript"])
def test_export_onnx_missing_packages(model, tmp_path, monkeypatch, package):
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ImportError, match="pip install onnx onnxscript"):
        models.export_onnx(model, tmp_path / "model.onnx")


@pytest.mark.parametrize(
    "bad", ["dropped", "swapped", "dtype", "shape", "nonfinite", "integer"]
)
def test_onnx_comparison(bad):
    from test.unit_tests.models._onnx import assert_outputs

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


def test_export_onnx_roundtrip(model, tmp_path):
    from test.unit_tests.models._onnx import check_onnx

    check_onnx(model.eval(), torch.randn(2, 3, 1000), tmp_path)
