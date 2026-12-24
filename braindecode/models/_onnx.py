"""Export inference graphs with PyTorch's optional ONNX exporter."""

from __future__ import annotations

import os
from importlib import import_module
from itertools import chain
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
        data file. Keep that file with the graph when moving it. To supply
        weights at inference time, set both ``export_params=False`` and
        ``keep_initializers_as_inputs=True``.

    Returns
    -------
    torch.onnx.ONNXProgram
        The exported program.

    Notes
    -----
    Install the exporter dependencies with ``pip install onnx onnxscript``.
    Fit data-dependent graphs and initialize codebooks before exporting.
    """
    if "f" in kwargs:
        raise ValueError("For the export destination, use path instead of f.")
    if not kwargs.pop("dynamo", True):
        raise ValueError("export_onnx requires the Dynamo exporter (dynamo=True).")

    include_weights = kwargs.get("export_params", True)
    weights_as_inputs = kwargs.get("keep_initializers_as_inputs", False)
    if not include_weights and not weights_as_inputs:
        raise ValueError(
            "export_params=False requires keep_initializers_as_inputs=True."
        )

    for module in model.modules():
        check_ready = getattr(module, "_check_onnx_export", None)
        if check_ready is not None:
            check_ready()

    for name, parameter in model.named_parameters():
        if nn.parameter.is_lazy(parameter):
            raise ValueError(
                f"Parameter {name!r} is uninitialized. Run a forward pass on the "
                "original model before training or load trained weights before export."
            )

    if example_input is None:
        try:
            shape = getattr(model, "input_shape", None)
        except ValueError:
            shape = None
        ref = next(
            (
                t
                for t in chain(model.parameters(), model.buffers())
                if t.dtype.is_floating_point
            ),
            None,
        )
        if shape is None or ref is None or getattr(model, "_adapt_config", None):
            raise ValueError(
                "Provide example_input when the signal cannot be inferred."
            )
        example_input = torch.zeros(shape, device=ref.device, dtype=ref.dtype)

    kwargs.setdefault("opset_version", 18)
    external_data = kwargs.pop("external_data", False)
    path = Path(path)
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

        modes = {module: module.training for module in model.modules()}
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

        _save_onnx_program(
            program,
            path,
            external_data=external_data,
            include_initializers=include_weights,
            keep_initializers_as_inputs=weights_as_inputs,
        )
    return program


def _save_onnx_program(
    program: torch.onnx.ONNXProgram,
    path: Path,
    *,
    external_data: bool,
    include_initializers: bool,
    keep_initializers_as_inputs: bool,
) -> None:
    """Publish weights before the graph without widening access to an existing file."""
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        staged = Path(staging_dir) / f"onnx-{uuid4().hex}.onnx"
        too_large = "Model exceeds the single-file limit. Use external_data=True."
        try:
            program.save(
                staged,
                include_initializers=include_initializers,
                keep_initializers_as_inputs=keep_initializers_as_inputs,
                external_data=external_data,
            )
        except ValueError as exc:
            if not external_data and "proto size is larger than the 2 GB limit" in str(
                exc
            ):
                raise ValueError(too_large) from exc
            raise
        if os.name == "posix":
            try:
                mode = path.stat().st_mode
            except FileNotFoundError:
                pass
            else:
                for file in staged.parent.iterdir():
                    file.chmod(file.stat().st_mode & mode & 0o666)
        published = []
        try:
            # Publish weights first so readers of either graph can resolve their weights.
            for sidecar in staged.parent.iterdir():
                if sidecar != staged:
                    if not external_data:
                        raise ValueError(too_large)
                    published.append(sidecar.replace(path.with_name(sidecar.name)))
            staged.replace(path)
        except BaseException:
            for sidecar in published:
                sidecar.unlink(missing_ok=True)
            raise
