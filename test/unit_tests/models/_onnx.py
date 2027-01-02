"""Check saved inference graphs on fresh windows."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from braindecode.models import export_onnx
from test.unit_tests.models._fixtures import _tensor_leaves

requires_onnx_export = pytest.mark.skipif(
    torch.__version__ < "2.9", reason="Requires Dynamo ONNX capture"
)
NEEDS_FIT = ("GCNsNet", "BrainOmni", "BrainTokenizer", "NeuroRVQTokenizer")


def require_onnx_loop():
    if torch.__version__ < "2.11":
        pytest.skip("The matrix logarithm requires ONNX Loop support.")


@torch.no_grad()
def prepare_onnx_case(model, x):
    if type(model).__name__ == "ConvCA" and not model.use_sines:
        # Full-size ConvCA needs a training fold separate from the export probe.
        labels = torch.arange(model.n_outputs, device=x.device).repeat(2)
        trials = torch.randn(len(labels), *x.shape[1:], device=x.device, dtype=x.dtype)
        model.fit_templates(trials, labels)
    if type(model).__name__ == "GCNsNet":
        model.fit_graph(x)
    if type(model).__name__ in NEEDS_FIT:
        model(x)


def load_onnx(path):
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def assert_outputs(actual, expected):
    leaves = list(_tensor_leaves(expected))
    assert len(actual) == len(leaves) > 0
    for array, ref in zip(actual, leaves, strict=True):
        got = torch.from_numpy(array)
        assert got.isfinite().all() and ref.isfinite().all()
        tol = 1e-4 if ref.is_floating_point() or ref.is_complex() else 0
        torch.testing.assert_close(got, ref.cpu(), atol=tol, rtol=tol)


@torch.no_grad()
def check_predictions(path, model, x, probes=None):
    session = load_onnx(path)
    (signal,) = session.get_inputs()
    model.eval()
    if probes is None:
        probes = [torch.randn_like(x), torch.randn_like(x)]
    assert probes
    for probe in probes:
        actual = session.run(None, {signal.name: probe.detach().cpu().numpy()})
        assert_outputs(actual, model(probe))


def check_onnx(model, x, *, probes=None, **kwargs):
    # Release large weights immediately, including when a comparison fails.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.onnx"
        export_onnx(model, path, x, **kwargs)
        check_predictions(path, model, x, probes)
