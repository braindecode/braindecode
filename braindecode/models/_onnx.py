"""Export inference graphs with PyTorch's optional ONNX exporter."""

from __future__ import annotations

import os
from contextlib import ExitStack
from importlib.util import find_spec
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
    """Save an evaluation graph with PyTorch's Dynamo exporter (opset 18).

    Install with ``pip install onnx onnxscript``. Fit graphs and codebooks first.

    Parameters
    ----------
    model : torch.nn.Module
        Model to export on its current device.
    path : str | pathlib.Path
        Destination in an existing directory.
    example_input : torch.Tensor, optional
        Defaults to zeros with the model's input shape, device and floating
        dtype. Required after adaptation or if the shape or dtype is unknown.
    **kwargs : dict
        Options for :func:`torch.onnx.export`. Above 2 GB, use
        ``external_data=True`` and keep the weights beside the graph. For runtime
        weights, set ``export_params=False, keep_initializers_as_inputs=True``.

    Returns
    -------
    torch.onnx.ONNXProgram
        The exported program.
    """
    if "f" in kwargs:
        raise ValueError("For the export destination, use path instead of f.")
    if not kwargs.pop("dynamo", True):
        raise ValueError("export_onnx requires the Dynamo exporter (dynamo=True).")

    inputs = kwargs.get("keep_initializers_as_inputs", False)
    if not kwargs.get("export_params", True) and not inputs:
        raise ValueError(
            "export_params=False requires keep_initializers_as_inputs=True."
        )

    for module in model.modules():
        if check := getattr(module, "_check_onnx_export", None):
            check()

    for name, parameter in model.named_parameters():
        if nn.parameter.is_lazy(parameter):
            raise ValueError(
                f"{name} is uninitialized. Run a forward pass or load trained weights."
            )

    if example_input is None:
        signal = getattr(model, "_signal_param", None)
        unknown = signal and None in (signal("n_chans"), signal("n_times"))
        shape = None if unknown else getattr(model, "input_shape", None)
        tensors = chain(model.parameters(), model.buffers())
        ref = next((t for t in tensors if t.is_floating_point()), None)
        if shape is None or ref is None or getattr(model, "_adapt_config", None):
            raise ValueError("Cannot infer the signal. Provide example_input.")
        example_input = ref.new_zeros(shape)

    if find_spec("onnx") is None or find_spec("onnxscript") is None:
        raise ImportError("ONNX export requires `pip install onnx onnxscript`.")

    kwargs.setdefault("opset_version", 18)
    external = kwargs.setdefault("external_data", False)
    path = Path(path)
    device = example_input.device
    devices = [device] if device.type != "cpu" else []
    with (
        torch.random.fork_rng(devices=devices, device_type=device.type),
        torch.no_grad(),
        TemporaryDirectory(dir=path.parent) as directory,
    ):
        # A unique graph name also gives each export its own external weights.
        staged = Path(directory) / f"onnx-{uuid4().hex}.onnx"
        with ExitStack() as restore:
            for module in model.modules():
                restore.callback(setattr, module, "training", module.training)
            example = example_input.clone().requires_grad_(example_input.requires_grad)
            program = torch.onnx.export(
                model.eval(), (example,), f=staged, dynamo=True, **kwargs
            )

        if program is None:
            raise RuntimeError("PyTorch did not return an ONNX program.")
        files = set(staged.parent.iterdir())
        if not external and len(files) > 1:
            raise ValueError("Graph exceeds 2 GB. Use external_data=True.")
        if os.name == "posix" and path.exists():
            mode = path.stat().st_mode & 0o666
            for file in files:
                file.chmod(file.stat().st_mode & mode)

        # Readers of the new graph must see its weights. Roll them back on failure.
        with ExitStack() as rollback:
            for file in files - {staged}:
                sidecar = file.replace(path.with_name(file.name))
                rollback.callback(sidecar.unlink, missing_ok=True)
            staged.replace(path)
            rollback.pop_all()
    return program
