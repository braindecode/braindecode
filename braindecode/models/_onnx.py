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
        by default. For graphs over 2 GB, use ``external_data=True`` to save
        weights in a sibling file. Keep it with the graph when moving it.
        To supply weights at inference time, set both ``export_params=False`` and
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

    if not kwargs.get("export_params", True) and not kwargs.get(
        "keep_initializers_as_inputs", False
    ):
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
        signal = getattr(model, "_signal_param", None)
        unknown = signal is not None and any(
            signal(k) is None for k in ("n_chans", "n_times")
        )
        shape = None if unknown else getattr(model, "input_shape", None)
        tensors = chain(model.parameters(), model.buffers())
        ref = next((t for t in tensors if t.is_floating_point()), None)
        if shape is None or ref is None or getattr(model, "_adapt_config", None):
            raise ValueError(
                "Provide example_input when the signal cannot be inferred."
            )
        example_input = torch.zeros(shape, device=ref.device, dtype=ref.dtype)

    if find_spec("onnx") is None or find_spec("onnxscript") is None:
        raise ImportError("ONNX export requires `pip install onnx onnxscript`.")

    kwargs.setdefault("opset_version", 18)
    external_data = kwargs.setdefault("external_data", False)
    path = Path(path)
    device = example_input.device
    devices = [] if device.type == "cpu" else [device]
    with (
        torch.random.fork_rng(devices=devices, device_type=device.type),
        torch.no_grad(),
        TemporaryDirectory(dir=path.parent) as directory,
    ):
        # A unique graph name also gives each export its own external weights.
        staged = Path(directory) / f"onnx-{uuid4().hex}.onnx"
        modes = {module: module.training for module in model.modules()}
        try:
            model.eval()
            example = example_input.clone().requires_grad_(example_input.requires_grad)
            program = torch.onnx.export(
                model, (example,), f=staged, dynamo=True, **kwargs
            )
        finally:
            for module, training in modes.items():
                module.training = training

        if program is None:
            raise RuntimeError("PyTorch did not return an ONNX program.")
        files = list(staged.parent.iterdir())
        if not external_data and len(files) > 1:
            raise ValueError(
                "Model exceeds the single-file limit. Use external_data=True."
            )
        if os.name == "posix" and path.exists():
            mode = path.stat().st_mode & 0o666
            for file in files:
                file.chmod(file.stat().st_mode & mode)

        # Readers of the new graph must see its weights. Roll them back on failure.
        with ExitStack() as rollback:
            for file in files:
                if file != staged:
                    sidecar = file.replace(path.with_name(file.name))
                    rollback.callback(sidecar.unlink, missing_ok=True)
            staged.replace(path)
            rollback.pop_all()
    return program
