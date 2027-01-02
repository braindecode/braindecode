"""Cross-model contract gates for every registered Braindecode model.

These tests turn the repository model conventions into machine-enforced
invariants. A newly registered model is automatically included through
models_mandatory_parameters; no per-model test opt-in is required.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import inspect
import json
import pickle  # nosec B403 - the test reloads a model it just pickled
import re
import sys
from collections import namedtuple
from collections.abc import Mapping

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.modules.module import register_module_forward_pre_hook
from torch.nn.utils import parametrize
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map_only

import braindecode.functional
from braindecode.functional import _real_dft
from braindecode.models import (
    LUNA,
    MAPA,
    AttnSleep,
    EEGConformer,
    EEGNet,
    EEGNeX,
    GCNsNet,
)
from braindecode.models.base import _can_reset_head
from braindecode.models.labram import LABRAM_CHANNEL_ORDER
from braindecode.models.util import (
    _summary_table,
    models_dict,
    models_mandatory_parameters,
)
from test.unit_tests.models._fixtures import (
    _TOKENIZERS,
    PARAMS,
    _build_case,
    _get_signal_params,
    _materialize,
    _tensor_leaves,
)

all_models_dict = dict(models_dict)


def _clone_state(model):
    """Clone persistent tensor state after any lazy first-forward setup."""
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _batched_tensor_leaves(value, batch_size):
    """Return tensor leaves whose leading dimension represents the batch."""
    return [
        leaf
        for leaf in _tensor_leaves(value)
        if leaf.ndim > 0 and leaf.shape[0] == batch_size
    ]


@pytest.mark.parametrize(
    "model_name,required_params,signal_params",
    models_mandatory_parameters,
)
def test_registered_model_runtime_contract(model_name, required_params, signal_params):
    """Registered models preserve inputs and emit finite batched tensors."""
    model, x = _build_case(model_name, required_params, signal_params)
    x_before = x.clone()

    with torch.no_grad():
        output = model(x)

    assert torch.equal(x, x_before), (
        f"{model_name} mutated its input tensor during eval-mode forward"
    )

    leaves = list(_tensor_leaves(output))
    assert leaves, f"{model_name} returned no tensor output"

    batched = _batched_tensor_leaves(output, x.shape[0])
    assert batched, (
        f"{model_name} returned no tensor leaf preserving batch dimension {x.shape[0]}"
    )

    for leaf in leaves:
        if leaf.is_floating_point() or leaf.is_complex():
            assert torch.isfinite(leaf).all(), (
                f"{model_name} emitted non-finite values in eval-mode forward"
            )

    # A first forward may legitimately materialize lazy parameters. Once warm,
    # however, eval-mode inference must not mutate persistent model state.
    # Reuse the permutation probe below as the second forward so the gate stays
    # cheap even for large foundation models.
    state_before = _clone_state(model)

    # Reordering independent samples must only reorder the corresponding
    # outputs. This catches accidental batch-axis mixing that ordinary shape
    # checks and single-sample tests cannot see.
    permutation = torch.tensor([1, 0], device=x.device)
    with torch.no_grad():
        permuted = model(x.index_select(0, permutation))

    state_after = model.state_dict()
    assert state_before.keys() == state_after.keys()
    for name, expected_state in state_before.items():
        torch.testing.assert_close(
            state_after[name],
            expected_state,
            msg=lambda msg: (
                f"{model_name} mutated persistent state {name!r} during "
                f"eval-mode forward: {msg}"
            ),
        )

    permuted_batched = _batched_tensor_leaves(permuted, x.shape[0])
    assert len(permuted_batched) == len(batched)
    for expected_leaf, actual_leaf in zip(batched, permuted_batched):
        torch.testing.assert_close(
            actual_leaf,
            expected_leaf.index_select(0, permutation),
            msg=lambda msg: (
                f"{model_name} is not batch-permutation equivariant in eval mode: {msg}"
            ),
        )
    # Permutation equivariance alone cannot detect all cross-sample mixing: a
    # symmetric batch aggregate can influence every output and still permute
    # correctly. Keep sample 0 fixed, change only sample 1, and require sample
    # 0's outputs to remain invariant.
    composed_x = x.clone()
    composed_x[1].mul_(-3.0).add_(1.0)
    with torch.no_grad():
        recomposed = model(composed_x)

    recomposed_batched = _batched_tensor_leaves(recomposed, x.shape[0])
    assert len(recomposed_batched) == len(batched)
    for expected_leaf, actual_leaf in zip(batched, recomposed_batched):
        torch.testing.assert_close(
            actual_leaf[0],
            expected_leaf[0],
            msg=lambda msg: (
                f"{model_name} leaked information across independent batch "
                f"samples in eval mode: {msg}"
            ),
        )


@pytest.mark.parametrize(
    "model_name,required_params,signal_params",
    models_mandatory_parameters,
)
def test_registered_model_serialization_contract(
    model_name, required_params, signal_params
):
    """Config + state_dict reconstruction, deepcopy and pickle preserve outputs."""
    model, x = _build_case(model_name, required_params, signal_params)
    _check_mapping_targets(model_name, model)

    with torch.no_grad():
        expected = list(_tensor_leaves(model(x)))

    config = model.get_config()
    serialized = json.dumps(config)
    rebuilt = type(model).from_config(json.loads(serialized)).eval()
    _materialize(rebuilt, x)
    rebuilt.load_state_dict(model.state_dict(), strict=True)

    copies = {"config/state round-trip": rebuilt, "deepcopy": copy.deepcopy(model)}
    # torch refuses to pickle modules with parametrizations (weight_norm,
    # max-norm constraints): those models are saved through state_dict only.
    if not any(parametrize.is_parametrized(m) for m in model.modules()):
        copies["pickle"] = pickle.loads(pickle.dumps(model))  # nosec B301
    for how, clone in copies.items():
        with torch.no_grad():
            actual = list(_tensor_leaves(clone(x)))
        assert len(actual) == len(expected), (
            f"{model_name} changed tensor-output structure after {how}"
        )
        for expected_leaf, actual_leaf in zip(expected, actual):
            assert expected_leaf.shape == actual_leaf.shape
            torch.testing.assert_close(actual_leaf, expected_leaf)


# Trainable parameters the default forward does not reach (pretraining heads,
# other read-outs, reference quirks); kept so released checkpoints load.
_UNUSED_IN_FORWARD = {
    "ATMS": r"^subject_embedding\.",  # read only when subject_ids is given
    "AttnSleep": r"self_attn\.(convs\.0|norm)\.",  # the reference attends with the raw query
    "BrainOmni": r"^blocks\.11\.",  # the reference encode() skips the last block
    "Brant": r"spatial_encoder\.proj_out\.",  # reconstruction head
    "CBraMod": r"^proj_out\.",  # pretraining reconstruction layer
    "CORTEG": r"^patch_embed_hi\.",  # reads the optional high-gamma stream x_hi
    "CSBrain": r"^proj_out\.",  # pretraining reconstruction layer
    "CodeBrain": r"residual_blocks\.7\.(rms_norm|res_conv)|^lm_head_",  # skip-only last block, tokenizer heads
    "DANCE": r"^decoder\.",  # event decoder of detect()
    "DeepSOZ": r"^soz_layer\.",  # onset zone head (return_soz=True)
    "EEGCLIP": r"^(text_projection\.|logit_scale$)",  # text side, trained via forward_paired()
    "NDT2": r"^(mask_token$|rate_decoder\.|rate_layer\.)",  # masked autoencoding, reconstruct()
    "MSVTNet": r"^branch_head\.",  # auxiliary branch heads (return_features)
    "PopulationTransformer": r"^spec_prediction_head\.",  # pretraining head
    "SignalJEPA": r"^transformer\.decoder\.",  # pretraining decoder
    "SignalJEPA_Contextual": r"^transformer\.decoder\.",
    "SSTDPN": r"^proto_cpt$",  # prototype loss term
    "STEEGFormer": r"^norm\.",  # only the cls read-out normalises
}


@pytest.mark.parametrize("silent", [False, True], ids=["random", "mixed-silence"])
@pytest.mark.parametrize(
    "model_name,required_params,signal_params", models_mandatory_parameters
)
def test_registered_model_training_contract(
    model_name, required_params, signal_params, silent
):
    """A model used under ``torch.inference_mode`` still trains, then evaluates."""
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    with torch.inference_mode():
        expected = _batched_tensor_leaves(model(x), x.shape[0])

    train_x = x
    if silent:
        train_x = (
            torch.poisson(torch.ones_like(x))
            if _summary_table.at[model_name, "Modality"] == "Spikes"
            else x.clone()
        )
        train_x[0].zero_()
    model.train()
    leaves = [t for t in _tensor_leaves(model(train_x)) if t.requires_grad]
    assert leaves, "no differentiable output"
    assert all(t.shape[0] == x.shape[0] for t in leaves if t.ndim)
    loss = sum(t.float().square().mean() for t in leaves)
    assert torch.isfinite(loss), "non-finite train-mode output"
    loss.backward()
    unused = _UNUSED_IN_FORWARD.get(model_name)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    no_grad = [
        n
        for n, p in trainable.items()
        if p.grad is None and not (unused and re.search(unused, n))
    ]
    assert not no_grad, f"no gradient reaches {no_grad}"
    bad = [
        n
        for n, p in trainable.items()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not bad, f"non-finite gradient in {bad}"
    torch.optim.SGD(trainable.values(), lr=1e-3).step()
    assert all(torch.isfinite(p).all() for p in trainable.values())

    # e.g. keeping the best model: no non-leaf tensor may stay cached.
    model = copy.deepcopy(model)
    with torch.no_grad():
        actual = _batched_tensor_leaves(model.eval()(x), x.shape[0])
    assert [t.shape for t in actual] == [t.shape for t in expected]
    assert all(torch.isfinite(t).all() for t in actual if t.is_floating_point())


# ``.item()`` in forward, which meta tensors cannot answer (see _HOST_SYNC).
_DATA_DEPENDENT_FORWARD = {
    "BaRISTA",
    "BrainOmni",
    "BrainTokenizer",
    "CodeBrain",
    "NeuroRVQTokenizer",
}


@pytest.mark.parametrize(
    "model_name,required_params,signal_params",
    models_mandatory_parameters,
    ids=[case[0] for case in models_mandatory_parameters],
)
def test_registered_model_follows_device(model_name, required_params, signal_params):
    """``model.to(device)`` moves every tensor forward reads or creates, checked
    on ``meta``: a CPU tensor in forward is a buffer kept as a plain attribute
    or a ``torch.zeros``/``arange``/``tensor`` without ``device=``."""
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    model.to("meta")
    stray = [
        f"{prefix}.{attr}".lstrip(".")
        for prefix, module in model.named_modules()
        for attr, value in vars(module).items()
        if torch.is_tensor(value) and not value.is_meta
    ]
    assert not stray, f"tensor attributes that .to() does not move: {stray}"
    if model_name in _DATA_DEPENDENT_FORWARD:
        pytest.skip("forward reads tensor values (.item()), which meta tensors lack")
    _check_meta_forward(model, x.to("meta"))


@pytest.mark.parametrize("n_chans", [None, 5])
def test_luna_dynamic_montage_follows_device(n_chans):
    model = LUNA(n_chans=n_chans, n_outputs=2, n_times=80, patch_size=20).eval()
    model.to("meta")
    _check_meta_forward(model, torch.empty(2, 3, 80, device="meta"))


def _check_meta_forward(model, x):
    with torch.no_grad(), _record() as log:
        output = model(x)
    assert all(t.is_meta for t in _tensor_leaves(output))
    # 0-dim CPU tensors act as scalars on any device (torch.as_tensor(2.0)).
    on_cpu = sorted(
        {
            op.name
            for op in log.ops
            if any(t[1] != "meta" and t[2] for t in op.ins + op.outs)
        }
    )
    assert not on_cpu, f"forward creates CPU tensors in {on_cpu}"


class _OpLog(TorchDispatchMode):
    """Record the aten ops run under it: name, (dtype, device, ndim, contiguous)
    of the tensor inputs and outputs and the other arguments; outputs of a 3-D
    ``permute`` are remembered by identity. With ``meta_to_cpu``, copies from
    ``meta`` to the CPU return random values (meta tensors hold no data), and the
    weight-norm backward, when torch has no Meta kernel for it, returns empty
    gradients shaped like ``v`` and ``g``."""

    def __init__(self, meta_to_cpu=False):
        super().__init__()
        self.ops, self.permuted, self.meta_to_cpu = [], {}, meta_to_cpu

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            self.meta_to_cpu
            and func is torch.ops.aten._to_copy.default
            and args[0].is_meta
            and kwargs.get("device") == torch.device("cpu")
        ):
            dtype = kwargs.get("dtype") or args[0].dtype
            out = torch.randn(args[0].shape).to(dtype)
        elif (
            self.meta_to_cpu
            and func is torch.ops.aten._weight_norm_interface_backward.default
            and args[0].is_meta
            and not func.has_kernel_for_dispatch_key("Meta")
        ):
            # Older PyTorch lacks this Meta kernel. Its gradients match v and g.
            _, saved_v, saved_g, _, _ = args
            out = torch.empty_like(saved_v), torch.empty_like(saved_g)
        else:
            out = func(*args, **kwargs)
        flat = tree_flatten((args, kwargs))[0]
        ins = [t for t in flat if isinstance(t, torch.Tensor)]
        outs = [t for t in tree_flatten(out)[0] if isinstance(t, torch.Tensor)]
        name = func.overloadpacket.__name__
        if name == "permute" and ins[0].dim() == 3:
            self.permuted.update((id(t), t) for t in outs)
        self.ops.append(
            _Op(
                name,
                func._overloadname,
                tuple(_meta(t) for t in ins),
                tuple(_meta(t) for t in outs),
                tree_map_only(torch.Tensor, lambda t: None, args),
                tree_map_only(torch.Tensor, lambda t: None, kwargs),
            )
        )
        return out


# ``args``/``kwargs`` as dispatched, tensors replaced by None.
_Op = namedtuple("_Op", "name overload ins outs args kwargs")


def _meta(t):
    return t.dtype, t.device.type, t.dim(), t.is_contiguous()


@contextlib.contextmanager
def _record(meta_as_hpu=False):
    """Run the block under an ``_OpLog``; RNN modules log whether their input
    comes from a 3-D permute (op ``rnn:<module>``). With ``meta_as_hpu``,
    ``spectral_input`` and ``needs_real_dft`` treat ``meta`` tensors as HPU
    ones, so ``meta`` plays the accelerator without complex dtypes."""
    log = _OpLog(meta_to_cpu=meta_as_hpu)
    original = braindecode.functional.spectral_input
    needs_real_dft, autocast = _real_dft.needs_real_dft, torch.autocast

    def spectral_input(x):
        return original(x.cpu() if x.is_meta else x)

    def meta_autocast(device_type, **kwargs):
        # autocast has no meta device (the real-DFT path disables autocast)
        if device_type == "meta":
            return contextlib.nullcontext()
        return autocast(device_type, **kwargs)

    def rnn_input(module, args):
        if isinstance(module, nn.RNNBase) and isinstance(args[0], torch.Tensor):
            permuted = id(args[0]) in log.permuted
            log.ops.append(
                _Op(f"rnn:{type(module).__name__}", "", (), (), (permuted,), {})
            )

    patched = [
        m
        for name, m in list(sys.modules.items())
        if meta_as_hpu
        and name.startswith("braindecode")
        and getattr(m, "spectral_input", None) is original
    ]
    for m in patched:
        m.spectral_input = spectral_input
    if meta_as_hpu:
        _real_dft.needs_real_dft = lambda x: x.is_meta or needs_real_dft(x)
        torch.autocast = meta_autocast
    hook = register_module_forward_pre_hook(rnn_input)
    try:
        with log:
            yield log
    finally:
        hook.remove()
        _real_dft.needs_real_dft, torch.autocast = needs_real_dft, autocast
        for m in patched:
            m.spectral_input = original


# Gaudi has no complex dtype: an FFT/STFT input goes through
# braindecode.functional.spectral_input, which moves HPU tensors to the CPU.
@pytest.mark.parametrize(
    "model_name,required_params,signal_params", models_mandatory_parameters
)
def test_registered_model_complex_only_after_spectral_input(
    model_name, required_params, signal_params
):
    """With ``meta`` as the device, complex tensors (forward and backward) live
    on the CPU only, i.e. every FFT/STFT input went through ``spectral_input``."""
    if model_name in _DATA_DEPENDENT_FORWARD:
        pytest.skip("forward reads tensor values (.item()), which meta tensors lack")
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    model.to("meta").train()
    x = x.to("meta")
    with _record(meta_as_hpu=True) as log:
        leaves = [t for t in _tensor_leaves(model(x)) if t.requires_grad]
        sum(t.float().square().mean() for t in leaves).backward()
    found = sorted(
        {
            op.name
            for op in log.ops
            if any(t[0].is_complex and t[1] == "meta" for t in op.outs)
        }
    )
    assert not found, f"complex tensors on the device, not via spectral_input: {found}"


# Host syncs and data-dependent shapes cut the Gaudi lazy graph (and CUDA
# graphs, torch.compile) at every step.
_SYNC_OPS = {
    "_local_scalar_dense",  # .item(), bool(t), float(t), int(t)
    "is_nonzero",
    "item",
    "nonzero",
    "masked_select",
    "_unique",
    "_unique2",
    "unique_dim",
    "unique_consecutive",
}
# Allowed per model: (findings, reason).
_QUANTIZER = (
    ("_local_scalar_dense", "index_put_ with a boolean mask", "unique_dim"),
    "codebook k-means init flag, first-batch k-means (on its distinct rows) and "
    "dead-code expiry (the released EuclideanCodebook)",
)
_HOST_SYNC = {
    "BENDR": (("_local_scalar_dense",), "LayerDrop coin flip on a CPU torch.rand(1)"),
    "BrainOmni": _QUANTIZER,
    "BrainTokenizer": _QUANTIZER,
    "EEGSimpleConv": (
        ("_local_scalar_dense",),
        "torchaudio Resample takes the output length from a CPU scalar",
    ),
    "NeuroRVQTokenizer": (
        ("_local_scalar_dense",),
        "codebook k-means init flag (``initted`` buffer), as in the released code",
    ),
    "MetaNeuromotorHand": (
        ("_local_scalar_dense",),
        "training-time masking draws the mask count on the CPU (reference)",
    ),
}


@functools.cache
def _findings(model_name):
    """Host syncs and accelerator/low-precision gaps in one eval-mode and one
    train-mode forward."""
    case = next(c for c in models_mandatory_parameters if c[0] == model_name)
    model, x = _build_case(*case)
    _materialize(model, x)
    with torch.no_grad(), _record() as eval_log:
        model(x)
    model.train()
    with _record() as train_log:
        model(x)
    syncs, gaps = set(), set()
    for op in eval_log.ops + train_log.ops:
        if op.name in _SYNC_OPS:
            syncs.add(op.name)
        elif op.name.startswith("index") and any(
            t[0] == torch.bool for t in op.ins[1:]
        ):
            syncs.add(f"{op.name} with a boolean mask")
        elif (
            op.name == "repeat_interleave"
            and op.overload == "Tensor"
            and op.kwargs.get("output_size") is None
            and len(op.args) < 2
        ):
            syncs.add("repeat_interleave with tensor repeats")
        # Op patterns that broke models on Gaudi or in bfloat16/float16; each
        # one names the fix that removed it.
        if op.name == "avg_pool3d":
            # no CPU bfloat16/float16 kernel (EEGSym, c2aff52b)
            gaps.add("avg_pool3d")
        elif op.name == "elu":
            scale = op.args[2] if len(op.args) > 2 else op.kwargs.get("scale", 1)
            input_scale = (
                op.args[3] if len(op.args) > 3 else op.kwargs.get("input_scale", 1)
            )
            if (scale, input_scale) != (1, 1):
                # nn.SELU: does not train on Gaudi (BrainOmni, ba1264bf)
                gaps.add("elu with scale != 1 (nn.SELU): use scale * F.elu")
        elif op.name == "roll" and not op.ins[0][3]:
            # wrong values in Gaudi eager mode (EMG2QwertyNet, #1249)
            gaps.add("roll of a non-contiguous tensor")
        elif op.name.startswith("rnn:") and op.args[0]:
            # Gaudi lazy mode fails to compile (BrainOmni SEANet LSTM, #1249)
            gaps.add(f"{op.name[4:]} fed by a 3-D permute")
    return {"host_sync": sorted(syncs), "gaps": sorted(gaps)}


@pytest.mark.parametrize(
    "model_name,required_params,signal_params", models_mandatory_parameters
)
def test_registered_model_forward_has_no_host_sync(
    model_name, required_params, signal_params
):
    """Forward reads no tensor value on the host and has no data-dependent shape
    (except the allowed ones in ``_HOST_SYNC``)."""
    allowed = _HOST_SYNC.get(model_name, ((), ""))[0]
    found = [f for f in _findings(model_name)["host_sync"] if f not in allowed]
    assert not found, f"host syncs / data-dependent shapes in forward: {found}"


@pytest.mark.parametrize(
    "model_name,required_params,signal_params", models_mandatory_parameters
)
def test_registered_model_avoids_accelerator_gaps(
    model_name, required_params, signal_params
):
    """Forward avoids ops known to fail on Gaudi or in low precision (cdist in
    bfloat16/float16: test_forward_in_dtype)."""
    found = _findings(model_name)["gaps"]
    assert not found, f"ops with known accelerator/low-precision gaps: {found}"


@pytest.mark.parametrize(
    "model_name,required_params,signal_params",
    [
        case
        for case in models_mandatory_parameters
        if "reset_head" in vars(all_models_dict[case[0]])
    ],
)
def test_registered_model_reset_head_keeps_dtype_and_config(
    model_name, required_params, signal_params
):
    """After ``.double()``, ``reset_head`` builds the new head in float64 and
    in the model's eval mode, so the model still runs, and the config records
    the new ``n_outputs``."""
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    model = model.double()
    model.reset_head(3)
    assert model.n_outputs == 3
    assert model.get_config()["n_outputs"] == 3
    head = (
        [p for p in model.final_layer.parameters()]
        if hasattr(model, "final_layer")
        else []
    )
    assert all(p.dtype == torch.float64 for p in head), (
        f"{model_name}.reset_head built its head in {[p.dtype for p in head]}"
    )
    assert not any(m.training for m in model.modules()), (
        f"{model_name}.reset_head left modules in training mode"
    )
    with torch.no_grad():
        model(x.double())


# Input a ch_mask model needs to run on fewer channels than it was built with:
# model name -> (forward argument, f(recording index, n_chans)), which returns a
# per-sample tensor or a value the batch shares (e.g. channel names).
_CH_MASK_EXTRAS = {
    "UniversalBrainModel": ("channel_positions", lambda i, n: torch.rand(n, 3) * 0.1),
    "PopulationTransformer": (
        "coords",
        lambda i, n: torch.randint(
            0, 200, (n, 3), generator=torch.Generator().manual_seed(i)
        ),
    ),
    "Labram": ("ch_names", lambda i, n: LABRAM_CHANNEL_ORDER[:n]),
    "CORTEG": (
        "pos",
        lambda i, n: (
            0.1 * torch.rand((n, 3), generator=torch.Generator().manual_seed(i))
        ),
    ),
    "MAPA": (
        "sensor_indices",
        lambda i, n: MAPA.sensor_indices(
            [f"L{'AB'[k % 2]}{k // 2 + 1}" for k in range(n)]
        ),
    ),
}


# Channels tied to slots of the configuration: a recording keeps all of them and
# masks the missing ones, so it has no shorter input to run alone
# (test_sleepfm_masked_input_is_ignored covers its ch_mask).
_CH_MASK_SLOTS = {
    "SleepFMStager": "channels are grouped by channel_modalities slot",
    "JungMAE": "a padded channel is a missing (NaN) slot of a fixed HbO/HbR montage",
}
# Models that embed integer counts: no gradient reaches their input.
_COUNT_INPUTS = {"NDT2"}


def _ch_mask_case(model_name, required_params, signal_params):
    """Two recordings with ``C - 1`` and ``C`` real channels, padded with NaN.

    Skips a model whose ``forward`` takes no ``ch_mask``. Recording ``i`` alone
    is ``x[i, :n_i]`` of the ``_build_case`` batch, run through the same model
    without ``ch_mask``. A ``_CH_MASK_EXTRAS`` input is built for each
    recording's ``n_i`` channels: a tensor is given alone with a batch axis and
    zero-padded to ``C`` in the batch, which shares any other value built for
    ``C`` channels.
    """
    if (
        "ch_mask"
        not in inspect.signature(all_models_dict[model_name].forward).parameters
    ):
        pytest.skip("forward takes no ch_mask")
    if model_name in _CH_MASK_SLOTS:
        pytest.skip(_CH_MASK_SLOTS[model_name])
    torch.manual_seed(0)  # same weights and data on every run: no flaky tolerance
    model, x = _build_case(model_name, required_params, signal_params)
    n_real = [x.shape[1] - 1, x.shape[1]]
    mask = torch.arange(x.shape[1]) < torch.tensor(n_real)[:, None]
    x[~mask] = float("nan")
    xs = [x[i : i + 1, :n].clone() for i, n in enumerate(n_real)]
    batch_kwargs, alone_kwargs = {}, [{}, {}]
    if model_name in _CH_MASK_EXTRAS:
        key, build = _CH_MASK_EXTRAS[model_name]
        values = [build(i, n) for i, n in enumerate(n_real)]
        batch_kwargs = {key: values[1]}
        alone_kwargs = [{key: value} for value in values]
        if torch.is_tensor(values[1]):
            padded = values[1].new_zeros((2, *values[1].shape))
            for i, value in enumerate(values):
                padded[i, : len(value)] = value
            batch_kwargs = {key: padded}
            alone_kwargs = [{key: value[None]} for value in values]
    return model, x, mask, xs, batch_kwargs, alone_kwargs


def _forward_or_refuse(model, x, mask, kwargs):
    """``model(x, ch_mask=mask)``, or ``None`` if it refuses ``ch_mask`` by name."""
    try:
        return model(x, ch_mask=mask, **kwargs)
    except ValueError as error:
        if "ch_mask" not in str(error):
            raise
        return None


@pytest.mark.parametrize(
    "model_name,required_params,signal_params",
    models_mandatory_parameters,
)
def test_registered_model_ch_mask_contract(model_name, required_params, signal_params):
    """A ``forward`` that takes ``ch_mask`` gives each recording of a padded
    batch the output it gives alone (see ``_ch_mask_case``), sends no gradient
    to the padding and zeroes the padded ``tokens`` of ``return_features``; or
    it refuses ``ch_mask`` with a ``ValueError`` that names it."""
    model, x, mask, xs, batch_kwargs, alone_kwargs = _ch_mask_case(
        model_name, required_params, signal_params
    )
    x.requires_grad_(True)
    out = _forward_or_refuse(model, x, mask, batch_kwargs)
    if out is None:
        return
    batched = _batched_tensor_leaves(out, 2)
    sum(t.sum() for t in batched if t.requires_grad).backward()
    if model_name in _COUNT_INPUTS:
        assert x.grad is None
    else:
        assert torch.equal(x.grad[~mask], torch.zeros_like(x.grad[~mask]))
    with torch.no_grad():
        for i, (xi, kwargs) in enumerate(zip(xs, alone_kwargs)):
            alone = _batched_tensor_leaves(model(xi, **kwargs), 1)
            assert len(alone) == len(batched)
            for leaf, alone_leaf in zip(batched, alone):
                torch.testing.assert_close(leaf[i : i + 1].detach(), alone_leaf)
        if "return_features" in inspect.signature(type(model).forward).parameters:
            features = model(x, ch_mask=mask, return_features=True, **batch_kwargs)
            if isinstance(features, Mapping) and "tokens" in features:
                padded = features["tokens"][~mask]
                assert torch.equal(padded, torch.zeros_like(padded))


# One checkpoint of a foundation model serves many recordings, so a recording
# whose channels do not match the model must be told so.
_FOUNDATION_MODELS = set(
    _summary_table.index[
        _summary_table["Categorization"].str.contains("Foundation", na=False)
    ]
)
_N_CHANS_ERRORS: dict[str, str] = {}


@pytest.mark.parametrize(
    "model_name,required_params,signal_params",
    [case for case in models_mandatory_parameters if case[0] in _FOUNDATION_MODELS],
)
def test_foundation_model_fewer_channels_contract(
    model_name, required_params, signal_params
):
    """A foundation model given one channel fewer than it was built with, and
    no ``ch_mask`` or positions, returns a finite output or raises a
    ``ValueError`` about the channels, not a shape error deep in the network."""
    if model_name in _CH_MASK_EXTRAS:
        pytest.skip("fewer channels need the positions or names of the channels")
    model, x = _build_case(model_name, required_params, signal_params)
    try:
        with torch.no_grad():
            output = model(x[:, :-1])
    except ValueError as error:
        assert re.search(_N_CHANS_ERRORS.get(model_name, r"channels"), str(error)), (
            f"{model_name} raised an unclear error: {error}"
        )
        return
    for leaf in _tensor_leaves(output):
        if leaf.is_floating_point() or leaf.is_complex():
            assert torch.isfinite(leaf).all(), (
                f"{model_name} emitted non-finite values on fewer channels"
            )


# Legacy-key targets that only exist for a non-default configuration.
_MAPPING_TARGET_EXCEPTIONS = {
    "Deep4Net": {"conv_time_spat.conv_spat.bias"},  # only with batch_norm=False
    "ShallowFBCSPNet": {"conv_time_spat.conv_spat.bias"},  # only with batch_norm=False
}


def _check_mapping_targets(name, model):
    """Every legacy-key ``mapping`` value is a distinct ``state_dict`` key."""
    keys = set(model.state_dict())
    skip = _MAPPING_TARGET_EXCEPTIONS.get(name, set())
    targets = list((model.mapping or {}).values())
    missing = [t for t in targets if t not in keys and t not in skip]
    assert not missing, (
        f"{name}.mapping points at keys that are not in state_dict: {missing}"
    )
    assert len(targets) == len(set(targets)), f"{name}.mapping repeats a target"


@PARAMS
def test_no_lazy_weights_once_the_shape_is_known(
    model_name, required_params, signal_params
):
    if model_name == "GCNsNet":
        pytest.skip("node counts are only known once the graph is fitted")
    model, _ = _build_case(model_name, required_params, signal_params)
    lazy = [
        n
        for n, p in model.named_parameters()
        if isinstance(p, nn.UninitializedParameter)
    ]
    assert lazy == []


def test_gcnsnet_graph_fit_keeps_the_optimizer_parameters():
    """An optimizer built before the graph is fitted still trains every weight."""
    torch.manual_seed(0)
    x = torch.randn(4, 9, 16)
    x[:, 4] = 0  # a constant channel has no edges, so Graclus pads more nodes
    model = GCNsNet(n_chans=9, n_outputs=2, n_times=16)
    params = list(model.parameters())
    model.fit_graph(x)
    model(x).sum().backward()
    assert [id(p) for p in model.parameters()] == [id(p) for p in params]
    assert all(p.grad is not None for p in params)


# A backbone without a head: its classifiers are separate classes.
_NO_HEAD = {"SignalJEPA"}


@PARAMS
def test_reset_head_on_every_model(model_name, required_params, signal_params):
    if model_name in _TOKENIZERS:
        pytest.skip("tokenizer")
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    if not _can_reset_head(model):
        keys = {k: v.shape for k, v in model.state_dict().items()}
        with pytest.raises(NotImplementedError, match="needs its own reset_head"):
            model.reset_head(3)
        assert {k: v.shape for k, v in model.state_dict().items()} == keys
        return
    n = (model._signal_param("n_outputs") or 2) + 3
    model.reset_head(n)
    with torch.no_grad():
        out = next(_tensor_leaves(model(x)))
    assert n in out.shape[1:]
    assert model.n_outputs == n == model.get_config()["n_outputs"]
    rebuilt = type(model).from_config(model.get_config()).eval()
    _materialize(rebuilt, x)
    with torch.no_grad():
        assert next(_tensor_leaves(rebuilt(x))).shape == out.shape


@PARAMS
def test_headless_build_and_reset_head(model_name, required_params, signal_params):
    if model_name in _TOKENIZERS:
        pytest.skip("tokenizer")
    model, x = _build_case(model_name, required_params, signal_params, headless=True)
    _materialize(model, x, return_features=True)
    assert list(model.final_layer.parameters()) == []
    with torch.no_grad():
        feats = model(x, return_features=True)
    assert feats["embedding"].ndim == 2 and feats["embedding"].shape[0] == x.shape[0]
    with pytest.raises(ValueError, match="n_outputs not specified"):
        model.n_outputs
    if model_name in _NO_HEAD:
        return
    with pytest.raises(ValueError, match="headless"):
        model(x)
    if not _can_reset_head(model):
        with pytest.raises(NotImplementedError, match="needs its own reset_head"):
            model.reset_head(4)
        with pytest.raises(ValueError, match="headless"):
            model(x)  # still headless, not a 1-output head
        assert list(model.final_layer.parameters()) == []
        return
    model.reset_head(4)
    with torch.no_grad():
        assert 4 in next(_tensor_leaves(model(x))).shape[1:]
    assert model.get_config()["n_outputs"] == 4


def test_headless_model_takes_return_features_positionally():
    model = EEGConformer(n_chans=3, n_times=1000, n_outputs=None).eval()
    with torch.no_grad():
        assert "features" in model(torch.randn(2, 3, 1000), True)


def test_reset_head_checks_n_outputs_before_touching_the_head():
    model = EEGConformer(n_chans=3, n_times=1000, n_outputs=None).eval()
    with pytest.raises(ValueError, match="non-negative integer"):
        model.reset_head(-1)
    with pytest.raises(ValueError, match="headless"):
        model(torch.randn(2, 3, 1000))


@PARAMS
def test_autocast_bfloat16_forward(model_name, required_params, signal_params):
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    # Under bfloat16 autocast PyTorch sends an LSTM to oneDNN, which cannot build
    # it on some CI runners ("could not create a primitive descriptor", as with
    # ONEDNN_MAX_CPU_ISA=AVX2); PyTorch's own kernel runs the same recurrence.
    lstm = any(isinstance(m, torch.nn.LSTM) for m in model.modules())
    with (
        torch.no_grad(),
        torch.autocast("cpu", dtype=torch.bfloat16),
        torch.backends.mkldnn.flags(enabled=not lstm),
    ):
        out = model(x)
    assert all(torch.isfinite(t).all() for t in _tensor_leaves(out))


@PARAMS
def test_channels_last_matches_contiguous(model_name, required_params, signal_params):
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    if any(t.ndim == 5 for t in (*model.parameters(), *model.buffers())):
        pytest.skip("5-D tensors: channels_last does not apply")
    with torch.no_grad():
        ref = model(x)
        last = copy.deepcopy(model).to(memory_format=torch.channels_last)
        torch.testing.assert_close(last(x), ref, atol=1e-5, rtol=1e-4)


def test_default_reset_head_judges_only_the_head():
    # EEGNet's F1=8 equals n_outputs and a headless AttnSleep has a 1-wide SE
    # layer: neither is part of the head.
    eegnet = EEGNet(n_chans=3, n_times=128, n_outputs=8)
    eegnet.reset_head(np.int64(3))  # numpy integers are accepted
    assert eegnet.n_outputs == 3
    attn = AttnSleep(sfreq=100, n_times=3000, n_outputs=None)
    attn.reset_head(5)
    with torch.no_grad():
        assert attn(torch.randn(2, 1, 3000)).shape == (2, 5)
    with pytest.raises(ValueError, match="positive"):
        eegnet.reset_head(0)


def test_headless_override_that_calls_super_attaches_a_head():
    class _Conformer(EEGConformer):
        def reset_head(self, n_outputs):
            super().reset_head(n_outputs)

    model = _Conformer(n_chans=3, n_times=1000, n_outputs=None).eval()
    model.reset_head(4)
    with torch.no_grad():
        assert model(torch.randn(2, 3, 1000)).shape == (2, 4)


@pytest.mark.parametrize(
    "cls, kwargs, expect_bias",
    [
        (models_dict["STEEGFormer"], {"n_chans": 3, "n_times": 64}, True),
        (models_dict["TCCNet"], {"n_chans": 4, "n_times": 64, "sfreq": 100.0}, True),
        (
            models_dict["MVPFormer"],
            {"n_chans": 3, "n_times": 2000, "sfreq": 100.0, "n_layers": 1},
            False,
        ),
        (models_dict["EpiNT"], {"n_chans": 2, "n_times": 3072, "n_layers": 1}, True),
    ],
)
def test_personalized_init_head_runs_on_reset_head(cls, kwargs, expect_bias):
    model = cls(n_outputs=None, **kwargs).double().eval()
    model.reset_head(5)
    head = (
        model.final_layer[-1]
        if isinstance(model.final_layer, torch.nn.Sequential)
        else model.final_layer
    )
    assert head.out_features == 5
    assert head.weight.dtype == torch.float64
    if expect_bias:
        assert head.bias is not None
        assert torch.count_nonzero(head.bias) == 0
    else:
        assert head.bias is None


def test_from_pretrained_refused_head_change_is_a_value_error(tmp_path):
    EEGNeX(n_chans=3, n_times=256, n_outputs=2).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="does not support changing n_outputs"):
        EEGNeX.from_pretrained(tmp_path, n_outputs=4)


@PARAMS
def test_registered_model_constructs_on_meta_device(
    model_name, required_params, signal_params
):
    kwargs = _get_signal_params(signal_params, required_params)
    with torch.device("meta"):
        model = models_dict[model_name](**kwargs)
    non_meta = [
        name
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
        if not tensor.is_meta
    ]
    assert not non_meta, f"{model_name} left tensors off meta device: {non_meta[:5]}"


@PARAMS
def test_registered_model_init_does_not_mutate_inputs(
    model_name, required_params, signal_params
):
    def _equal(a, b):
        if type(a) is not type(b):
            return False
        if isinstance(a, np.ndarray):
            return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
        return a == b

    kwargs = _get_signal_params(signal_params, required_params)
    before = copy.deepcopy(kwargs)
    models_dict[model_name](**kwargs)
    assert _equal(kwargs, before), f"{model_name}.__init__ mutated caller kwargs"


@PARAMS
def test_registered_model_backward_gradients_are_finite(
    model_name, required_params, signal_params
):
    model, x = _build_case(model_name, required_params, signal_params)
    model.train()
    out = model(x)
    target = out[0] if isinstance(out, tuple) else out
    if not target.requires_grad:
        pytest.skip(f"{model_name} returns non-differentiable outputs (e.g. tokenizer)")
    target.sum().backward()
    grads = [
        (name, param.grad)
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    ]
    assert grads, f"{model_name} produced no parameter gradients"
    bad = [name for name, grad in grads if not torch.isfinite(grad).all()]
    assert not bad, f"{model_name} produced non-finite gradients: {bad[:5]}"
