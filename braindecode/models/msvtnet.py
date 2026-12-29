# Authors: Tao Yang <sheeptao@outlook.com>
#          Bruno Aristimunha <b.aristimunha@gmail.com> (braindecode adaptation)
#
from typing import Dict, Optional, Type, Union

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from pydantic import PositiveFloat, PositiveInt

from braindecode.models.base import (
    EEGModuleMixin,
    deprecated_init_flags,
    deprecated_init_kwargs,
)
from braindecode.models.util import Probability, Sizes, check_same_length
from braindecode.modules.convolution import _spatial_first


@deprecated_init_kwargs(removed_in="3.0", num_layers="n_layers")
@deprecated_init_flags(
    return_features=("logits", "branch_logits"),
)
class MSVTNet(EEGModuleMixin, nn.Module):
    r"""MSVTNet model from Liu K et al (2024) from [msvt2024]_.

    :bdg-success:`Convolution` :bdg-secondary:`Recurrent` :bdg-info:`Attention/Transformer`

    This model implements a multi-scale convolutional transformer network
    for EEG signal classification, as described in [msvt2024]_.

    .. figure:: https://raw.githubusercontent.com/SheepTAO/MSVTNet/refs/heads/main/MSVTNet_Arch.png
       :align: center
       :alt: MSVTNet Architecture

    Parameters
    ----------
    n_filters_list : list[int], optional
        List of filter numbers for each TSConv block, by default (9, 9, 9, 9).
    conv1_kernels_size : list[int], optional
        List of kernel sizes for the first convolution in each TSConv block,
        by default (15, 31, 63, 125).
    conv2_kernel_size : int, optional
        Kernel size for the second convolution in TSConv blocks, by default 15.
    depth_multiplier : int, optional
        Depth multiplier for depthwise convolution, by default 2.
    pool1_size : int, optional
        Pooling size for the first pooling layer in TSConv blocks, by default 8.
    pool2_size : int, optional
        Pooling size for the second pooling layer in TSConv blocks, by default 7.
    drop_prob : float, optional
        Dropout probability for convolutional layers, by default 0.3.
    num_heads : int, optional
        Number of attention heads in the transformer encoder, by default 8.
    ffn_expansion_factor : float, optional
        Ratio to compute feedforward dimension in the transformer, by default 1.
    att_drop_prob : float, optional
        Dropout probability for the transformer, by default 0.5.
    n_layers : int, optional
        Number of transformer encoder layers, by default 2.
    activation : Type[nn.Module], optional
        Activation function class to use, by default nn.ELU.
    return_features : bool, optional
        Deprecated, removed in 2.3: call ``model(x, return_features=True)`` instead.
        Whether to return predictions from branch classifiers, by default False.
    num_layers : int, optional
        Deprecated, removed in 3.0: pass ``n_layers`` instead.

    Notes
    -----
    This implementation is not guaranteed to be correct, has not been checked
    by original authors, only reimplemented based on the original code [msvt2024code]_.

    References
    ----------
    .. [msvt2024] Liu, K., et al. (2024). MSVTNet: Multi-Scale Vision
       Transformer Neural Network for EEG-Based Motor Imagery Decoding.
       IEEE Journal of Biomedical an Health Informatics.
    .. [msvt2024code] Liu, K., et al. (2024). MSVTNet: Multi-Scale Vision
       Transformer Neural Network for EEG-Based Motor Imagery Decoding.
       Source Code: https://github.com/SheepTAO/MSVTNet

    .. versionadded:: 1.0
    """

    _time_axis = "fixed"  # fixed: transformer.pos_embedding.pe is sized by n_times
    _channel_axis = "fixed"  # fixed: mstsconv.0.0.2.weight is sized by n_chans

    def __init__(
        self,
        # braindecode parameters
        n_chans: int | None = None,
        n_outputs: int | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        chs_info: list[dict] | None = None,
        # Model's parameters
        n_filters_list: Sizes = (9, 9, 9, 9),
        conv1_kernels_size: Sizes = (15, 31, 63, 125),
        conv2_kernel_size: PositiveInt = 15,
        depth_multiplier: PositiveInt = 2,
        pool1_size: PositiveInt = 8,
        pool2_size: PositiveInt = 7,
        drop_prob: Probability = 0.3,
        num_heads: PositiveInt = 8,
        ffn_expansion_factor: PositiveFloat = 1,
        att_drop_prob: Probability = 0.5,
        n_layers: PositiveInt = 2,
        activation: Type[nn.Module] = nn.ELU,
        return_features: bool = False,
        *,
        num_layers: PositiveInt | None = None,
    ) -> None:
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, chs_info, n_times, input_window_seconds, sfreq

        check_same_length(
            n_filters_list=n_filters_list, conv1_kernels_size=conv1_kernels_size
        )

        self.ensure_dim = Rearrange("batch chans time -> batch 1 chans time")
        self.mstsconv = nn.ModuleList(
            [
                nn.Sequential(
                    _TSConv(
                        self.n_chans,
                        n_filters_list[b],
                        conv1_kernels_size[b],
                        conv2_kernel_size,
                        depth_multiplier,
                        pool1_size,
                        pool2_size,
                        drop_prob,
                        activation,
                    ),
                    Rearrange("batch channels 1 time -> batch time channels"),
                )
                for b in range(len(n_filters_list))
            ]
        )
        # Each branch keeps time through its "same" convolutions and divides it
        # by the two poolings; its tokens have n_filters * depth_multiplier features
        seq_len = self.n_times // pool1_size // pool2_size
        if seq_len < 1:
            raise ValueError(
                "The two poolings leave no token: too small "
                f"`n_times`/`input_window_seconds` for the input {self.input_shape}."
            )
        branch_dims = [n_filters * depth_multiplier for n_filters in n_filters_list]
        self.branch_head = nn.ModuleList(
            [_DenseLayers(seq_len * dim, self.n_outputs) for dim in branch_dims]
        )

        # The branches' tokens are concatenated feature-wise
        d_model = sum(branch_dims)
        self.transformer = _Transformer(
            seq_len,
            d_model,
            num_heads,
            ffn_expansion_factor,
            att_drop_prob,
            n_layers,
        )

        # The transformer returns its class token
        linear_in = d_model
        self.flatten_layer = nn.Flatten()
        self.final_layer = nn.Linear(linear_in, self.n_outputs)

    def _head_swap_refusal(self) -> str | None:
        # branch_head is also sized by n_outputs, outside final_layer.
        return "its branch heads are sized by n_outputs"

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        # x with shape: (batch, n_chans, n_times)
        x = self.ensure_dim(x)
        # x with shape: (batch, 1, n_chans, n_times)
        x_list = [tsconv(x) for tsconv in self.mstsconv]
        # x_list contains 4 tensors, each of shape: [batch_size, seq_len, embed_dim]
        x = torch.cat(x_list, dim=2)
        # x shape after concatenation: [batch_size, seq_len, total_embed_dim]
        feat = self.transformer(x)
        # feat shape after transformer: [batch_size, embed_dim]

        logits = self.final_layer(feat)
        if return_features:
            # The branch logits feed the paper's joint deep-supervision loss
            # ``lambda * CE(main) + (1 - lambda) * sum_i CE(branch_i)``.
            branch_preds = [
                branch(x_list[idx]) for idx, branch in enumerate(self.branch_head)
            ]
            out: Dict[str, Optional[torch.Tensor]] = {
                "features": feat,
                "cls_token": feat,
                "logits": logits,
                "branch_logits": torch.stack(branch_preds),
            }
            return out
        return logits


class _TSConv(nn.Sequential):
    r"""
    Time-Distributed Separable Convolution block.

    The architecture consists of:
    - **Temporal Convolution**
    - **Batch Normalization**
    - **Depthwise Spatial Convolution**
    - **Batch Normalization**
    - **Activation Function**
    - **First Pooling Layer**
    - **Dropout**
    - **Depthwise Temporal Convolution**
    - **Batch Normalization**
    - **Activation Function**
    - **Second Pooling Layer**
    - **Dropout**

    Parameters
    ----------
    n_channels : int
        Number of input channels (EEG channels).
    n_filters : int
        Number of filters for the convolution layers.
    conv1_kernel_size : int
        Kernel size for the first convolution layer.
    conv2_kernel_size : int
        Kernel size for the second convolution layer.
    depth_multiplier : int
        Depth multiplier for depthwise convolution.
    pool1_size : int
        Kernel size for the first pooling layer.
    pool2_size : int
        Kernel size for the second pooling layer.
    drop_prob : float
        Dropout probability.
    activation : Type[nn.Module], optional
        Activation function class to use, by default nn.ELU.
    """

    def __init__(
        self,
        n_channels: int,
        n_filters: int,
        conv1_kernel_size: int,
        conv2_kernel_size: int,
        depth_multiplier: int,
        pool1_size: int,
        pool2_size: int,
        drop_prob: float,
        activation: Type[nn.Module] = nn.ELU,
    ):
        super().__init__(
            nn.Conv2d(
                in_channels=1,
                out_channels=n_filters,
                kernel_size=(1, conv1_kernel_size),
                padding="same",
                bias=False,
            ),
            nn.BatchNorm2d(n_filters),
            nn.Conv2d(
                in_channels=n_filters,
                out_channels=n_filters * depth_multiplier,
                kernel_size=(n_channels, 1),
                groups=n_filters,
                bias=False,
            ),
            nn.BatchNorm2d(n_filters * depth_multiplier),
            activation(),
            nn.AvgPool2d(kernel_size=(1, pool1_size)),
            nn.Dropout(drop_prob),
            nn.Conv2d(
                in_channels=n_filters * depth_multiplier,
                out_channels=n_filters * depth_multiplier,
                kernel_size=(1, conv2_kernel_size),
                padding="same",
                groups=n_filters * depth_multiplier,
                bias=False,
            ),
            nn.BatchNorm2d(n_filters * depth_multiplier),
            activation(),
            nn.AvgPool2d(kernel_size=(1, pool2_size)),
            nn.Dropout(drop_prob),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() and x.device.type == "hpu":
            # On HPU without autograd the grouped convolution's forward is the
            # faster one.
            x = self[2](self[1](self[0](x)))
        elif x.numel() * self[0].weight.shape[0] >= 2**26:
            # ponytail: size heuristic. The spatial-first form adds ~50 small ops
            # per branch; they pay off once the (batch, filters, chans, times)
            # tensor it avoids reaches 2**26 elements (Gaudi lazy-mode crossover;
            # eager mode and CPU gain from smaller inputs already).
            x = _spatial_first(x, self[0], self[1], self[2])
        else:
            # The depthwise (n_channels, 1) convolution as a matmul over the
            # channel axis: same values, a faster backward than the grouped
            # convolution's.
            x = self[1](self[0](x))
            b, f, c, t = x.shape
            x = torch.matmul(self[2].weight.view(f, -1, c), x).view(b, -1, 1, t)
        for i, layer in enumerate(self):
            if i > 2:
                x = layer(x)
        return x


class _PositionalEncoding(nn.Module):
    r"""
    Positional encoding module that adds learnable positional embeddings.

    Parameters
    ----------
    seq_length : int
        Sequence length.
    d_model : int
        Dimensionality of the model.
    """

    def __init__(self, seq_length: int, d_model: int) -> None:
        super().__init__()
        self.seq_length = seq_length
        self.d_model = d_model
        self.pe = nn.Parameter(torch.zeros(1, seq_length, d_model))

    def reset_parameters(self) -> None:
        """Set the encoding to zero."""
        nn.init.zeros_(self.pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe
        return x


class _Transformer(nn.Module):
    r"""
    Transformer encoder module with learnable class token and positional encoding.

    Parameters
    ----------
    seq_length : int
        Sequence length of the input.
    d_model : int
        Dimensionality of the model.
    num_heads : int
        Number of heads in the multihead attention.
    ffn_expansion_factor : float
        Ratio to compute the dimension of the feedforward network.
    drop_prob : float, optional
        Dropout probability, by default 0.5.
    num_layers : int, optional
        Number of transformer encoder layers, by default 4.
    """

    def __init__(
        self,
        seq_length: int,
        d_model: int,
        num_heads: int,
        ffn_expansion_factor: float,
        drop_prob: float = 0.5,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = _PositionalEncoding(seq_length + 1, d_model)

        dim_ff = int(d_model * ffn_expansion_factor)
        self.dropout = nn.Dropout(drop_prob)
        self.trans = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model,
                num_heads,
                dim_ff,
                drop_prob,
                batch_first=True,
                norm_first=True,
            ),
            num_layers,
            norm=nn.LayerNorm(d_model),
        )

    def reset_parameters(self) -> None:
        """Set the class token to zero."""
        nn.init.zeros_(self.cls_embedding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x = torch.cat((self.cls_embedding.expand(batch_size, -1, -1), x), dim=1)
        x = self.pos_embedding(x)
        x = self.dropout(x)
        return self.trans(x)[:, 0]


class _DenseLayers(nn.Sequential):
    r"""
    Final classification layers.

    Parameters
    ----------
    linear_in : int
        Input dimension to the linear layer.
    n_classes : int
        Number of output classes.
    """

    def __init__(self, linear_in: int, n_classes: int):
        super().__init__(
            nn.Flatten(),
            nn.Linear(linear_in, n_classes),
        )
