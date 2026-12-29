# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)
"""Catalog-wide runtime, dtype, device and gradient contracts for ``braindecode.modules``."""

from __future__ import annotations

import contextlib
import copy
import functools
import inspect

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from braindecode import modules as M

_TARGET_CHS = [{"ch_name": n} for n in ("C3", "C4", "Fz", "Pz")]
_INPUT_CHS = [{"ch_name": n} for n in ("C3", "C4", "Cz", "Pz")]
_CORNER_POS = (
    ((0.1, 0.1), (0.1, 0.9), (0.9, 0.1), (0.9, 0.9)),
    ((0.2, 0.2), (0.2, 0.8), (0.8, 0.2), (0.8, 0.8)),
)

# 0-dim MSE commitment loss stays at least float32 so half-precision squares do not underflow.
_SCALAR_LOSS_AT_LEAST_FP32 = {"ResidualVectorQuantizer", "VectorQuantizer"}

# First-batch K-means checks bool(self.inited.item()), which meta tensors cannot answer.
_DATA_DEPENDENT_META = {"EMACodebook", "ResidualVectorQuantizer", "VectorQuantizer"}

# Discrete nearest-code buffer lookup with no straight-through estimator or trainable weights.
_NON_DIFFERENTIABLE_MODULES = {"EMACodebook"}

_SYNC_OPS = {
    "_local_scalar_dense",
    "is_nonzero",
    "item",
    "nonzero",
    "masked_select",
    "_unique",
    "_unique2",
    "unique_dim",
    "unique_consecutive",
}


def _gen() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def _x3() -> torch.Tensor:
    return torch.randn(2, 4, 32, generator=_gen())


def _x4() -> torch.Tensor:
    return torch.randn(2, 4, 1, 32, generator=_gen())


def _x_seq() -> torch.Tensor:
    return torch.randn(2, 8, 16, generator=_gen())


def _pos_x3() -> torch.Tensor:
    return torch.rand(2, 4, 32, generator=_gen()) + 0.1


def _build_intermediate_output_wrapper() -> tuple[nn.Module, tuple[torch.Tensor, ...]]:
    base = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 4))
    with pytest.warns(FutureWarning, match="IntermediateOutputWrapper is deprecated"):
        mod = M.IntermediateOutputWrapper(to_select=["0", "2"], model=base)
    return mod, (torch.randn(2, 16, generator=_gen()),)


# Minimal valid constructor + tiny input builders for every module/factory in braindecode.modules.
_MODULE_CASES = {
    "AvgPool2dWithConv": lambda: (
        M.AvgPool2dWithConv(kernel_size=(1, 4), stride=(1, 4)),
        _x4(),
    ),
    "CAT": lambda: (M.CAT(in_channels=4, reduction_rate=2, kernel_size=3), _x4()),
    "CATLite": lambda: (M.CATLite(in_channels=4, reduction_rate=2), _x4()),
    "CBAM": lambda: (M.CBAM(in_channels=4, reduction_rate=2, kernel_size=3), _x4()),
    "CausalConv1d": lambda: (
        M.CausalConv1d(in_channels=4, out_channels=4, kernel_size=3),
        _x3(),
    ),
    "ChannelLayer": lambda: (
        M.ChannelLayer(
            target=_TARGET_CHS,
            strategy="latent",
            chs_info=_INPUT_CHS,
            d_model=8,
            n_freqs=2,
        ),
        _x3(),
    ),
    "ChannelMerger": lambda: (
        M.ChannelMerger(out_channels=4, pos_dim=8),
        (_x3(), torch.tensor(_CORNER_POS, dtype=torch.float32)),
    ),
    "ChannelScaler": lambda: (M.ChannelScaler(), _x3()),
    "ChebyshevGraphConv": lambda: (
        M.ChebyshevGraphConv(in_features=8, out_features=4, cheb_order=2),
        (torch.randn(2, 4, 8, generator=_gen()), torch.eye(4)),
    ),
    "Chomp1d": lambda: (M.Chomp1d(chomp_size=2), _x3()),
    "CombinedConv": lambda: (
        M.CombinedConv(
            in_chans=4,
            n_filters_time=4,
            n_filters_spat=4,
            filter_time_length=5,
        ),
        torch.randn(2, 1, 32, 4, generator=_gen()),
    ),
    "Conv1dWithConstraint": lambda: (
        M.Conv1dWithConstraint(4, 4, kernel_size=3, padding=1),
        _x3(),
    ),
    "Conv2dWithConstraint": lambda: (
        M.Conv2dWithConstraint(4, 4, kernel_size=(1, 3), padding=(0, 1)),
        _x4(),
    ),
    "CrissCrossTransformerEncoderLayer": lambda: (
        M.CrissCrossTransformerEncoderLayer(d_model=8, nhead=4, dim_feedforward=16),
        torch.randn(2, 4, 4, 8, generator=_gen()),
    ),
    "DepthwiseConv2d": lambda: (
        M.DepthwiseConv2d(
            in_channels=4,
            depth_multiplier=2,
            kernel_size=(1, 3),
            padding=(0, 1),
        ),
        _x4(),
    ),
    "DropPath": lambda: (M.DropPath(drop_prob=0.5), _x3()),
    "ECA": lambda: (M.ECA(in_channels=4, kernel_size=3), _x4()),
    "EMACodebook": lambda: (M.EMACodebook(dim=16, codebook_size=4), _x_seq()),
    "EncNet": lambda: (M.EncNet(in_channels=4, n_codewords=2), _x4()),
    "Ensure4d": lambda: (M.Ensure4d(), _x3()),
    "Expression": lambda: (M.Expression(lambda x: x * 2.0), _x3()),
    "FCA": lambda: (M.FCA(in_channels=4, seq_len=32, reduction_rate=2), _x4()),
    "FeedForwardBlock": lambda: (
        M.FeedForwardBlock(emb_size=16, expansion=2, drop_p=0.1),
        _x_seq(),
    ),
    "FilterBankLayer": lambda: (
        M.FilterBankLayer(
            n_chans=4,
            sfreq=128,
            band_filters=[(4.0, 8.0), (8.0, 12.0)],
            verbose=False,
        ),
        _x3(),
    ),
    "FourierEmb": lambda: (
        M.FourierEmb(dimension=8),
        torch.rand(2, 4, 2, generator=_gen()),
    ),
    "GCT": lambda: (M.GCT(in_channels=4), _x4()),
    "GSoP": lambda: (M.GSoP(in_channels=4, reduction_rate=2), _x4()),
    "GatedLinearUnit": lambda: (M.GatedLinearUnit(), _x_seq()),
    "GatherExcite": lambda: (
        M.GatherExcite(in_channels=4, seq_len=32, reduction_rate=2),
        _x4(),
    ),
    "GeneralizedGaussianFilter": lambda: (
        M.GeneralizedGaussianFilter(
            in_channels=2,
            out_channels=2,
            sequence_length=32,
            sample_rate=64.0,
        ),
        torch.randn(2, 2, 32, generator=_gen()),
    ),
    "InceptionBlock": lambda: (
        M.InceptionBlock(
            [
                nn.Conv1d(4, 2, kernel_size=1),
                nn.Conv1d(4, 2, kernel_size=3, padding=1),
            ]
        ),
        _x3(),
    ),
    "IntermediateOutputWrapper": _build_intermediate_output_wrapper,
    "LearnedPositionalEncoding": lambda: (
        M.LearnedPositionalEncoding(length=16, dim=16),
        _x_seq(),
    ),
    "LinearWithConstraint": lambda: (M.LinearWithConstraint(16, 8), _x_seq()),
    "LogActivation": lambda: (M.LogActivation(), _pos_x3()),
    "LogPowerLayer": lambda: (M.LogPowerLayer(dim=-1), _x3()),
    "LogVarLayer": lambda: (M.LogVarLayer(dim=-1), _x3()),
    "MLP": lambda: (
        M.MLP(in_features=16, hidden_features=(8,), out_features=8),
        _x_seq(),
    ),
    "MaxLayer": lambda: (M.MaxLayer(dim=-1), _x3()),
    "MaxNorm": lambda: (M.MaxNorm(), torch.randn(4, 8, generator=_gen())),
    "MaxNormLinear": lambda: (M.MaxNormLinear(16, 8), _x_seq()),
    "MaxNormParametrize": lambda: (
        M.MaxNormParametrize(),
        torch.randn(4, 8, generator=_gen()),
    ),
    "MeanLayer": lambda: (M.MeanLayer(dim=-1), _x3()),
    "MultiHeadAttention": lambda: (
        M.MultiHeadAttention(emb_size=16, num_heads=4),
        _x_seq(),
    ),
    "PatchTokenizer": lambda: (
        M.PatchTokenizer(patch_size=8, n_times=32, emb_dim=8, learnable=True),
        _x3(),
    ),
    "Perceiver": lambda: (
        M.Perceiver(
            input_dim=8,
            num_latents=4,
            latent_dim=8,
            depth=1,
            cross_heads=2,
            latent_heads=2,
            cross_dim_head=4,
            latent_dim_head=4,
            num_freq_bands=2,
        ),
        torch.randn(2, 8, 8, generator=_gen()),
    ),
    "PostNormResidual": lambda: (
        M.PostNormResidual(nn.Linear(16, 16), dim=16, drop_prob=0.1),
        _x_seq(),
    ),
    "PostNormTransformerBlock": lambda: (
        M.PostNormTransformerBlock(
            dim=16,
            attn=M.MultiHeadAttention(16, 4),
            ffn=M.FeedForwardBlock(16, 2, 0.0),
            drop_prob=0.1,
        ),
        _x_seq(),
    ),
    "PreNormBlock": lambda: (
        M.PreNormBlock(
            dim=16,
            attn=M.TimmAttention(16, 4),
            mlp=M.TimmMlp(16, 32),
        ),
        _x_seq(),
    ),
    "PreNormTransformerBlock": lambda: (
        M.PreNormTransformerBlock(
            dim=16,
            attn=M.MultiHeadAttention(16, 4),
            ffn=M.FeedForwardBlock(16, 2, 0.0),
            drop_prob=0.1,
        ),
        _x_seq(),
    ),
    "Residual": lambda: (M.Residual(nn.Linear(16, 16)), _x_seq()),
    "ResidualVectorQuantizer": lambda: (
        M.ResidualVectorQuantizer(
            dim=16, codebook_dim=8, codebook_size=4, num_quantizers=2
        ),
        _x_seq(),
    ),
    "SEANetConv1d": lambda: (
        M.SEANetConv1d(in_channels=4, out_channels=4, kernel_size=3),
        _x3(),
    ),
    "SEANetConvTranspose1d": lambda: (
        M.SEANetConvTranspose1d(in_channels=4, out_channels=4, kernel_size=4, stride=2),
        _x3(),
    ),
    "SEANetDecoder": lambda: (
        M.SEANetDecoder(
            dim=8,
            n_filters=4,
            ratios=(2,),
            kernel_size=3,
            last_kernel_size=3,
            out_channels=2,
        ),
        torch.randn(2, 8, 16, generator=_gen()),
    ),
    "SEANetEncoder": lambda: (
        M.SEANetEncoder(
            dim=8,
            n_filters=4,
            ratios=(2,),
            kernel_size=3,
            last_kernel_size=3,
            in_channels=2,
        ),
        torch.randn(2, 2, 32, generator=_gen()),
    ),
    "SEANetLSTM": lambda: (
        M.SEANetLSTM(dimension=8),
        torch.randn(2, 8, 16, generator=_gen()),
    ),
    "SEANetResBlock": lambda: (
        M.SEANetResBlock(dim=8),
        torch.randn(2, 8, 16, generator=_gen()),
    ),
    "SRM": lambda: (M.SRM(in_channels=4), _x4()),
    "SafeLog": lambda: (M.SafeLog(), _pos_x3()),
    "SimpleConv": lambda: (
        M.SimpleConv(
            in_channels=4,
            out_channels=8,
            hidden=8,
            depth=2,
            kernel_size=3,
            initial_linear=8,
        ),
        _x3(),
    ),
    "SinusoidalPositionalEncoding": lambda: (
        M.SinusoidalPositionalEncoding(max_len=16, dim=16),
        _x_seq(),
    ),
    "SmoothMaximumUnit": lambda: (M.SmoothMaximumUnit(), _x3()),
    "SpatialTemporalBlock": lambda: (
        M.SpatialTemporalBlock(n_dim=8, n_head=4, dropout=0.0, rope_positions=16),
        torch.randn(2, 4, 8, 8, generator=_gen()),
    ),
    "Square": lambda: (M.Square(), _x3()),
    "SqueezeAndExcitation": lambda: (
        M.SqueezeAndExcitation(in_channels=4, reduction_rate=2),
        _x4(),
    ),
    "SqueezeFinalOutput": lambda: (
        M.SqueezeFinalOutput(),
        torch.randn(2, 4, 32, 1, generator=_gen()),
    ),
    "StatLayer": lambda: (M.StatLayer(stat_fn=torch.mean, dim=-1), _x3()),
    "StdLayer": lambda: (M.StdLayer(dim=-1), _x3()),
    "SubjectLayers": lambda: (
        M.SubjectLayers(in_channels=4, out_channels=4, n_subjects=3),
        (_x3(), torch.tensor([0, 2])),
    ),
    "TDSConvEncoder": lambda: (
        M.TDSConvEncoder(
            num_features=8,
            block_channels=(4,),
            kernel_width=3,
            time_first=False,
        ),
        torch.randn(2, 8, 16, generator=_gen()),
    ),
    "TimeDistributed": lambda: (
        M.TimeDistributed(nn.Conv1d(4, 4, kernel_size=3, padding=1)),
        torch.randn(2, 3, 4, 16, generator=_gen()),
    ),
    "TimmAttention": lambda: (M.TimmAttention(dim=16, num_heads=4), _x_seq()),
    "TimmMlp": lambda: (
        M.TimmMlp(in_features=16, hidden_features=8, out_features=8),
        _x_seq(),
    ),
    "VarLayer": lambda: (M.VarLayer(dim=-1), _x3()),
    "VectorQuantizer": lambda: (
        M.VectorQuantizer(dim=16, codebook_size=4, codebook_dim=8),
        _x_seq(),
    ),
}


def _tensor_leaves(value) -> list[torch.Tensor]:
    return [t for t in tree_flatten(value)[0] if isinstance(t, torch.Tensor)]


class _MetaOpCheck(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.cpu_ops: list[str] = []
        self.sync_ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        ins = [t for t in _tensor_leaves((args, kwargs))]
        outs = _tensor_leaves(out)
        op_name = func.overloadpacket.__name__
        if any(t.device.type != "meta" and t.ndim > 0 for t in ins + outs):
            self.cpu_ops.append(op_name)
        if op_name in _SYNC_OPS:
            self.sync_ops.append(op_name)
        return out


def test_all_public_modules_are_covered():
    public = {
        name
        for name in M.__all__
        if (inspect.isclass(obj := getattr(M, name)) and issubclass(obj, nn.Module))
        or (
            isinstance(obj, functools.partial)
            and inspect.isclass(obj.func)
            and issubclass(obj.func, nn.Module)
        )
    }
    assert public == set(_MODULE_CASES)


@pytest.mark.parametrize(
    ("name", "build_case"), list(_MODULE_CASES.items()), ids=list(_MODULE_CASES)
)
def test_module_runtime_contract(name, build_case):
    torch.manual_seed(0)
    fresh, raw_inputs = build_case()
    inputs = raw_inputs if isinstance(raw_inputs, tuple) else (raw_inputs,)
    mod = copy.deepcopy(fresh).eval()
    inputs_before = [t.clone() for t in inputs]

    # (a) eval() forward is finite and deterministic; (b) inputs are not mutated.
    with torch.no_grad():
        out1 = _tensor_leaves(mod(*inputs))
    for actual_in, expected_in in zip(inputs, inputs_before):
        assert torch.equal(actual_in, expected_in)
    with torch.no_grad():
        out2 = _tensor_leaves(mod(*inputs))
    for actual_in, expected_in in zip(inputs, inputs_before):
        assert torch.equal(actual_in, expected_in)

    assert out1
    assert len(out1) == len(out2)
    for t1, t2 in zip(out1, out2):
        if t1.is_floating_point() or t1.is_complex():
            assert torch.isfinite(t1).all()
        assert torch.equal(t1, t2)

    # (c) float64 and bfloat16 dtype propagation.
    for dtype in (torch.float64, torch.bfloat16):
        mod_dt = copy.deepcopy(fresh).eval().to(dtype)
        ins_dt = [t.to(dtype) if t.is_floating_point() else t.clone() for t in inputs]
        has_lstm = any(isinstance(m, nn.LSTM) for m in mod_dt.modules())
        mkldnn_ctx = (
            torch.backends.mkldnn.flags(enabled=False)
            if dtype == torch.bfloat16 and has_lstm
            else contextlib.nullcontext()
        )
        with torch.no_grad(), mkldnn_ctx:
            outs_dt = _tensor_leaves(mod_dt(*ins_dt))
        float_outs = [t for t in outs_dt if t.is_floating_point()]
        assert float_outs
        for t in float_outs:
            expected_dtype = (
                torch.promote_types(dtype, torch.float32)
                if name in _SCALAR_LOSS_AT_LEAST_FP32 and t.ndim == 0
                else dtype
            )
            assert t.dtype == expected_dtype
            assert torch.isfinite(t).all()

    # (d) meta-device movement (including lazy caches after forward) and meta forward.
    warmed_meta = copy.deepcopy(mod).eval().to("meta")
    stray = [
        f"{prefix}.{attr}".lstrip(".")
        for prefix, sub in warmed_meta.named_modules()
        for attr, val in vars(sub).items()
        if torch.is_tensor(val) and not val.is_meta
    ]
    assert not stray, f"non-meta tensor attributes after .to('meta'): {stray}"

    if name not in _DATA_DEPENDENT_META:
        mod_meta = copy.deepcopy(fresh).eval().to("meta")
        ins_meta = [t.to("meta") for t in inputs]
        with torch.no_grad(), _MetaOpCheck() as log:
            outs_meta = _tensor_leaves(mod_meta(*ins_meta))
        assert outs_meta
        assert all(t.is_meta for t in outs_meta)
        assert not log.cpu_ops, f"meta forward created CPU tensors in {log.cpu_ops}"
        assert not log.sync_ops, f"meta forward triggered host sync in {log.sync_ops}"

    # (e) train() backward produces finite input and parameter gradients.
    if name in _NON_DIFFERENTIABLE_MODULES:
        assert not any(p.requires_grad for p in fresh.parameters())
        return

    torch.manual_seed(0)
    mod_train = copy.deepcopy(fresh).train()
    ins_train = [
        t.clone().detach().requires_grad_(t.is_floating_point()) for t in inputs
    ]
    outs_train = _tensor_leaves(mod_train(*ins_train))
    diff_outs = [t for t in outs_train if t.is_floating_point() and t.requires_grad]
    assert diff_outs
    loss = sum(t.float().square().mean() for t in diff_outs)
    assert torch.isfinite(loss)
    loss.backward()
    for t in ins_train:
        if t.requires_grad:
            assert t.grad is not None
            assert torch.isfinite(t.grad).all()
    for pname, param in mod_train.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"no gradient for {pname}"
            assert torch.isfinite(param.grad).all(), f"non-finite grad for {pname}"
