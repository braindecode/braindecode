"""Compare saved inference graphs with all eager tensor outputs."""

from collections.abc import Sequence
from copy import deepcopy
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
requires_onnx_loop = pytest.mark.skipif(
    torch.__version__ < "2.11",
    reason="The matrix logarithm requires an exporter with ONNX Loop support.",
)


@torch.no_grad()
def prepare_onnx_case(model: nn.Module, x: Tensor) -> nn.Module:
    """Calibrate only the models with data-dependent state on an isolated copy."""
    name = type(model).__name__
    if name in {"GCNsNet", "BrainOmni", "BrainTokenizer", "NeuroRVQTokenizer"}:
        model = deepcopy(model)
        if name == "GCNsNet":
            model.fit_graph(x)
        model(x)
    return model


def assert_outputs(actual: Sequence[np.ndarray], expected: Any) -> list[float]:
    errors = []
    leaves = list(_tensor_leaves(expected))
    assert len(actual) == len(leaves)
    for result, tensor in zip(actual, leaves, strict=True):
        reference = tensor.detach().cpu().numpy()
        assert result.dtype == reference.dtype
        assert result.shape == reference.shape
        if np.issubdtype(reference.dtype, np.inexact):
            assert np.isfinite(result).all() and np.isfinite(reference).all()
            np.testing.assert_allclose(result, reference, atol=1e-4, rtol=1e-4)
            errors.append(float(np.max(np.abs(result - reference), initial=0)))
        else:
            np.testing.assert_array_equal(result, reference)
            errors.append(0.0)
    return errors


def check_onnx(
    model: nn.Module,
    x: Tensor,
    tmp_path: Path,
    *,
    probes: Sequence[Tensor] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort
    import onnxscript

    if probes is None:
        probes = [torch.randn_like(x), torch.randn_like(x)]
    assert len(probes) > 0
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    errors = []
    modes = {module: module.training for module in model.modules()}
    with TemporaryDirectory(dir=tmp_path) as directory:
        path = Path(directory) / "model.onnx"
        export_onnx(model, path, x, **kwargs)
        onnx.checker.check_model(str(path))
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        try:
            (signal,) = session.get_inputs()
            assert session.get_outputs()
            model.eval()
            with torch.no_grad():
                for probe in probes:
                    actual = session.run(
                        None, {signal.name: probe.detach().cpu().numpy()}
                    )
                    errors.append(assert_outputs(actual, model(probe)))
            return {
                "input_shape": tuple(x.shape),
                "output_shapes": [out.shape for out in actual],
                "max_abs_errors": errors,
                "versions": (
                    torch.__version__,
                    onnx.__version__,
                    onnxscript.__version__,
                    ort.__version__,
                ),
            }
        finally:
            del session
            for module, training in modes.items():
                module.training = training
