"""Compare saved inference graphs with all eager tensor outputs."""

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from braindecode.models import export_onnx
from test.unit_tests.models._fixtures import _tensor_leaves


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


def check_onnx(
    model: nn.Module,
    x: Tensor,
    tmp_path: Path,
    *,
    probes: Sequence[Tensor] | None = None,
    **kwargs: Any,
) -> None:
    import onnx
    import onnxruntime as ort

    if probes is None:
        probes = [torch.randn_like(x), torch.randn_like(x)]
    assert len(probes) > 0
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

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
                    assert_outputs(actual, model(probe))
        finally:
            del session
            for module, training in modes.items():
                module.training = training
