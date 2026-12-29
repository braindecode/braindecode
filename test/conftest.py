import gc
import inspect
import os

import pytest

# Alias map for test registries whose parameter ID/key differs from cls.__name__
_MODEL_PARAM_ALIASES = {
    "PopT": "PopulationTransformer",
}


def _extract_item_model_name(item, known_models: frozenset[str]) -> str | None:
    """Return canonical model class name if ``item`` is parametrized over a model."""
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return None
    for val in callspec.params.values():
        cand = None
        if isinstance(val, str) and val in known_models:
            cand = val
        elif isinstance(val, tuple) and len(val) >= 1:
            first = val[0]
            if isinstance(first, str) and first in known_models:
                cand = first
            elif inspect.isclass(first) and first.__name__ in known_models:
                cand = first.__name__
        elif inspect.isclass(val) and val.__name__ in known_models:
            cand = val.__name__
        if cand is not None:
            return _MODEL_PARAM_ALIASES.get(cand, cand)
    return None


def pytest_collection_finish(session):
    """Freeze what the imports and the collection allocated, so that the
    collection after each test only walks the objects tests create.

    Only the outermost session freezes: a pytester session runs inside a test,
    which pytest marks in ``PYTEST_CURRENT_TEST``. ``gc.get_freeze_count() == 0``
    cannot tell them apart, as CPython 3.12 starts with 375 objects frozen.
    """
    if "PYTEST_CURRENT_TEST" not in os.environ:
        gc.collect()
        gc.freeze()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Free what a test leaves in reference cycles before the next test runs.

    A model in a cycle (e.g. a bound method of itself kept as a hook or as
    ``forward``) outlives its test until a full collection, which Python runs
    rarely: 1.2 GB LUNA-Huge copies piled up in test_foundation_models.py.
    Collected after the protocol, once pytest has dropped the fixture values.
    """
    yield
    gc.collect()


@pytest.fixture(autouse=True, scope="session")
def _skip_removed_torchscript_apis():
    """Skip TorchScript checks on PyTorch versions that removed jit.script/trace."""
    import torch

    def _make_skipper(name: str):
        def _skip(*args, **kwargs):
            pytest.skip(
                f"torch.jit.{name} is not available in PyTorch {torch.__version__}"
            )

        return _skip

    added = []
    for name in ("script", "trace"):
        if not hasattr(torch.jit, name):
            setattr(torch.jit, name, _make_skipper(name))
            added.append(name)
    yield
    for name in added:
        delattr(torch.jit, name)


@pytest.fixture
def acceleration_caller_state():
    """Restore the RNG, thread and grad-mode state a test changes, even if it fails."""
    import random

    import numpy as np
    import torch

    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    torch_rng, threads = torch.get_rng_state(), torch.get_num_threads()
    grad_enabled = torch.is_grad_enabled()
    # Do not initialize CUDA just to snapshot it.
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    yield
    random.setstate(python_rng)
    np.random.set_state(numpy_rng)
    torch.set_rng_state(torch_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    torch.set_num_threads(threads)
    torch.set_grad_enabled(grad_enabled)


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="run tests marked slow (or select only them with -m slow)",
    )
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="run tests that require network access",
    )
    parser.addoption(
        "--select-models",
        action="store",
        default=None,
        help=(
            "comma-separated model class names to select in parametrized model tests "
            "(always includes EEGNet as a baseline canary and enables "
            "test_model_compiled for the selected models)"
        ),
    )
    parser.addoption(
        "--model-shard",
        action="store",
        default=None,
        help=(
            "deterministic model bucket shard 'k/N' (0 <= k < N) partitioning "
            "model-parametrized tests across N shards (unparametrized tests run "
            "on shard 0 only)"
        ),
    )


_SELECTED_MODELS = pytest.StashKey[tuple[frozenset[str], frozenset[str]]]()
_MODEL_SHARD = pytest.StashKey[tuple[int, frozenset[str], frozenset[str]]]()


def _known_model_names() -> set[str]:
    from braindecode import models

    return {
        n
        for n, m in models._LAZY.items()
        if m not in {"util", "_onnx", "base"} and n != "TFMTokenizerOutput"
    }


def pytest_configure(config):
    opt = config.getoption("--select-models")
    raw = opt if opt is not None else os.environ.get("BRAINDECODE_SELECT_MODELS", "")
    shard_opt = config.getoption("--model-shard")
    if shard_opt is not None and (opt is not None or raw):
        raise pytest.UsageError("--model-shard cannot be combined with --select-models")

    if shard_opt is not None:
        parts = shard_opt.split("/")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise pytest.UsageError(
                f"--model-shard must have the form 'k/N', got {shard_opt!r}"
            )
        shard_idx, shard_total = int(parts[0]), int(parts[1])
        if shard_total < 1 or not (0 <= shard_idx < shard_total):
            raise pytest.UsageError(
                f"--model-shard requires 0 <= k < N and N >= 1, got {shard_opt!r}"
            )
        known = _known_model_names()
        shard_models = frozenset(
            name
            for i, name in enumerate(sorted(known))
            if i % shard_total == shard_idx
        )
        config.stash[_MODEL_SHARD] = (
            shard_idx,
            shard_models,
            frozenset(known | _MODEL_PARAM_ALIASES.keys()),
        )
        return

    if opt is None and not raw:
        return
    src = "--select-models" if opt is not None else "BRAINDECODE_SELECT_MODELS"
    names = {n.strip() for n in raw.split(",") if n.strip()}
    if not names:
        raise pytest.UsageError(f"{src} needs at least one model class name")
    known = _known_model_names()
    selected = {_MODEL_PARAM_ALIASES.get(n, n) for n in names}
    if bad := selected - known:
        raise pytest.UsageError(f"Unknown model(s) in {src}: {', '.join(sorted(bad))}")
    selected.add("EEGNet")
    config.stash[_SELECTED_MODELS] = (
        frozenset(selected),
        frozenset(known | _MODEL_PARAM_ALIASES.keys()),
    )
    mp = pytest.MonkeyPatch()
    mp.setenv("BRAINDECODE_SELECT_MODELS", ",".join(sorted(selected)))
    config.add_cleanup(mp.undo)


def pytest_collection_modifyitems(config, items):
    skip_network = pytest.mark.skip(
        reason="need --run-network option to run network-dependent tests"
    )
    run_network = config.getoption("--run-network")
    run_slow = config.getoption("--run-slow") or "slow" in config.option.markexpr
    selected_models, known_models = config.stash.get(
        _SELECTED_MODELS, (None, frozenset())
    )
    model_shard = config.stash.get(_MODEL_SHARD, None)

    deselected = []
    for item in items:
        if selected_models is not None:
            item_model = _extract_item_model_name(item, known_models)
            if item_model is not None and item_model not in selected_models:
                deselected.append(item)
                continue
        elif model_shard is not None:
            shard_idx, shard_models, shard_known = model_shard
            item_model = _extract_item_model_name(item, shard_known)
            if item_model is not None:
                if item_model not in shard_models:
                    deselected.append(item)
                    continue
            elif shard_idx != 0:
                deselected.append(item)
                continue
        # Network tests, even slow ones (the Hub module), follow --run-network alone.
        if "network" in item.keywords:
            if not run_network:
                item.add_marker(skip_network)
        elif "slow" in item.keywords and not run_slow:
            deselected.append(item)
    config.hook.pytest_deselected(items=deselected)
    deselected_set = set(deselected)
    items[:] = [item for item in items if item not in deselected_set]
