import ast
import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .activation import (
        GatedLinearUnit,
        LogActivation,
        SafeLog,
        SmoothMaximumUnit,
        Square,
    )
    from .attention import (
        CAT,
        CBAM,
        ECA,
        FCA,
        GCT,
        SRM,
        CATLite,
        CrissCrossTransformerEncoderLayer,
        EncNet,
        GatherExcite,
        GSoP,
        MultiHeadAttention,
        SqueezeAndExcitation,
        TimmAttention,
    )
    from .blocks import (
        MLP,
        FeedForwardBlock,
        InceptionBlock,
        PatchTokenizer,
        TDSConvEncoder,
        TimmMlp,
    )
    from .channels import ChannelLayer, resolve_channel_positions
    from .convolution import (
        AvgPool2dWithConv,
        CausalConv1d,
        ChebyshevGraphConv,
        CombinedConv,
        Conv1dWithConstraint,
        Conv2dWithConstraint,
        DepthwiseConv2d,
    )
    from .dance_modules import Perceiver, SimpleConv
    from .filter import FilterBankLayer, GeneralizedGaussianFilter
    from .layers import (
        ChannelMerger,
        Chomp1d,
        DropPath,
        Ensure4d,
        FourierEmb,
        LearnedPositionalEncoding,
        PostNormResidual,
        PostNormTransformerBlock,
        PreNormBlock,
        PreNormTransformerBlock,
        Residual,
        SinusoidalPositionalEncoding,
        SqueezeFinalOutput,
        SubjectLayers,
        TimeDistributed,
    )
    from .linear import LinearWithConstraint, MaxNormLinear
    from .parametrization import MaxNorm, MaxNormParametrize
    from .quantization import EMACodebook, ResidualVectorQuantizer, VectorQuantizer
    from .seanet import (
        SEANetConv1d,
        SEANetConvTranspose1d,
        SEANetDecoder,
        SEANetEncoder,
        SEANetLSTM,
        SEANetResBlock,
    )
    from .spatial_temporal import SpatialTemporalBlock
    from .stats import (
        ChannelScaler,
        LogPowerLayer,
        LogVarLayer,
        MaxLayer,
        MeanLayer,
        StatLayer,
        StdLayer,
        VarLayer,
    )
    from .util import aggregate_probas
    from .wrapper import Expression, IntermediateOutputWrapper
else:  # hidden from checkers so misspelled names stay errors

    def _type_checking_imports():
        tree = ast.parse(__spec__.loader.get_source(__name__))
        block = next(node for node in tree.body if isinstance(node, ast.If))
        return {alias.name: imp.module for imp in block.body for alias in imp.names}

    _LAZY = _type_checking_imports()
    __all__ = list(_LAZY)

    def __getattr__(name):
        if name in _LAZY:
            value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        elif name in _LAZY.values():
            value = importlib.import_module(f".{name}", __name__)
        else:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        globals()[name] = value
        return value

    def __dir__():
        return sorted(set(globals()) | set(__all__))
