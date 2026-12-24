"""Export inference graphs with PyTorch's optional ONNX exporter."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import torch
from torch import Tensor, nn


def export_onnx(
    model: nn.Module,
    path: str | Path,
    example_input: Tensor | None = None,
    **kwargs: Any,
) -> torch.onnx.ONNXProgram:
    """Export a model in evaluation mode and save its ONNX graph.

    Parameters
    ----------
    model : torch.nn.Module
        Model to export in its current device and dtype.
    path : str | pathlib.Path
        ONNX file to write. The destination directory must exist.
    example_input : torch.Tensor, optional
        Signal on the model's device. If omitted, the model must expose its
        input shape and have a floating point parameter or buffer. Adapted
        models require an explicit example.
    **kwargs : dict
        Options forwarded to :func:`torch.onnx.export` with Dynamo and opset 18
        by default. Set ``external_data=True`` to save weights in a sibling
        data file. Keep that file with the graph when moving it.

    Returns
    -------
    torch.onnx.ONNXProgram
        The exported program.

    Notes
    -----
    Install the exporter dependencies with ``pip install onnx onnxscript``.
    """
    if "f" in kwargs:
        raise ValueError("For the export destination, use path instead of f.")
    if not kwargs.pop("dynamo", True):
        raise ValueError("export_onnx requires the Dynamo exporter (dynamo=True).")

    if example_input is None:
        try:
            shape = getattr(model, "input_shape", None)
        except ValueError:
            shape = None
        ref = next((p for p in model.parameters() if p.is_floating_point()), None)
        if ref is None:
            ref = next((b for b in model.buffers() if b.is_floating_point()), None)
        if shape is None or ref is None or getattr(model, "_adapt_config", None):
            raise ValueError(
                "Provide example_input when the signal cannot be inferred."
            )
        example_input = torch.zeros(shape, device=ref.device, dtype=ref.dtype)

    kwargs.setdefault("opset_version", 18)
    external_data = kwargs.pop("external_data", False)
    path = Path(path)
    modes = {module: module.training for module in model.modules()}
    device = example_input.device
    rng = (
        torch.random.fork_rng(devices=[])
        if device.type == "cpu"
        else torch.random.fork_rng(devices=[device], device_type=device.type)
    )
    with rng, torch.no_grad():
        try:
            import_module("onnx")
            import_module("onnxscript")
        except ImportError as exc:
            raise ImportError(
                "ONNX export requires `pip install onnx onnxscript`."
            ) from exc

        try:
            model.eval()
            example = (
                example_input.detach()
                .clone()
                .requires_grad_(example_input.requires_grad)
            )
            program = torch.onnx.export(model, (example,), dynamo=True, **kwargs)
        finally:
            for module, training in modes.items():
                module.training = training

        if program is None:
            raise RuntimeError("PyTorch did not return an ONNX program.")

        with TemporaryDirectory(dir=path.parent) as staging_dir:
            staged = Path(staging_dir) / f"onnx-{uuid4().hex}.onnx"
            program.save(
                staged,
                include_initializers=kwargs.get("export_params", True),
                keep_initializers_as_inputs=kwargs.get(
                    "keep_initializers_as_inputs", False
                ),
                external_data=external_data,
            )
            published = []
            try:
                # Publish weights first so readers of either graph can resolve their weights.
                for sidecar in staged.parent.iterdir():
                    if sidecar != staged:
                        published.append(sidecar.replace(path.with_name(sidecar.name)))
                staged.replace(path)
            except BaseException:
                for sidecar in published:
                    sidecar.unlink(missing_ok=True)
                raise

    return program
