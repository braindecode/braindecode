"""Compare saved inference graphs with all eager tensor outputs."""

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from braindecode.models import export_onnx
from test.unit_tests.models._fixtures import _tensor_leaves

requires_onnx_export = pytest.mark.skipif(
    torch.__version__ < "2.9",
    reason="Older Dynamo exporters do not signal ONNX capture to the model.",
)


def require_onnx_loop():
    if torch.__version__ < "2.11":
        pytest.skip("The matrix logarithm requires an exporter with ONNX Loop support.")


NEEDS_FIT = ("GCNsNet", "BrainOmni", "BrainTokenizer", "NeuroRVQTokenizer")


@torch.no_grad()
def prepare_onnx_case(model: nn.Module, x: Tensor) -> None:
    """Initialize the fresh test model on a separate calibration batch."""
    name = type(model).__name__
    if name == "GCNsNet":
        model.fit_graph(x)
    if name in NEEDS_FIT:
        model(x)


def load_onnx(path: Path):
    """Validate the saved graph and run it on the CPU with one thread."""
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def assert_outputs(actual: Sequence[np.ndarray], expected: Any) -> None:
    leaves = list(_tensor_leaves(expected))
    assert len(actual) == len(leaves)
    for result, tensor in zip(actual, leaves, strict=True):
        reference = tensor.detach().cpu().numpy()
        assert result.dtype == reference.dtype
        assert result.shape == reference.shape
        if np.issubdtype(reference.dtype, np.inexact):
            assert np.isfinite(result).all() and np.isfinite(reference).all()
            np.testing.assert_allclose(result, reference, atol=1e-4, rtol=1e-4)
        else:
            np.testing.assert_array_equal(result, reference)


@torch.no_grad()
def check_onnx(
    model: nn.Module,
    x: Tensor,
    tmp_path: Path,
    *,
    probes: Sequence[Tensor] | None = None,
    **kwargs: Any,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        path = Path(directory) / "model.onnx"
        export_onnx(model, path, x, **kwargs)
        check_predictions(path, model, x, probes)


@torch.no_grad()
def check_predictions(path, model, x, probes=None):
    """Compare a saved graph against eager inference on fresh windows."""
    session = load_onnx(path)
    (signal,) = session.get_inputs()
    assert session.get_outputs()
    model.eval()
    if probes is None:
        probes = [torch.randn_like(x), torch.randn_like(x)]
    assert len(probes) > 0
    for probe in probes:
        actual = session.run(None, {signal.name: probe.detach().cpu().numpy()})
        assert_outputs(actual, model(probe))
