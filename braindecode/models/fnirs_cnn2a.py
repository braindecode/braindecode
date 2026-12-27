# License: MIT (see NOTICE.txt)
# Adapted from kalomak/fNIRSAtlas, fnirsatlas/pipelines/dl/cnn2a.py at 1f347de.
"""Three-stage temporal convolution for fNIRS windows."""

from __future__ import annotations

import torch
from torch import nn

from braindecode.models.base import EEGModuleMixin


class FNIRSCNN2a(EEGModuleMixin, nn.Module, license="mit"):
    r"""FNIRSCNN2a from Trakoolwilaiwan et al. (2018) :footcite:`trakoolwilaiwan2018cnn`.

    :bdg-success:`Convolution`

    .. versionadded:: 2.2.0

    CNN2-a classifies fixed windows of haemoglobin concentration changes.
    The original experiment distinguished rest and left- and right-hand
    movements. This implementation follows
    `fNIRSAtlas CNN2a <https://github.com/kalomak/fNIRSAtlas/blob/1f347de3106ea995cdab997516cd790ed94bcb48/fnirsatlas/pipelines/dl/cnn2a.py>`_.
    Unlike :class:`~braindecode.models.FNIRSCNN1D`, it retains the position
    of each pooled response in the classifier.

    .. rubric:: Architecture Overview

    With the defaults and the 68 rows and 257 samples of Table 4::

        Concentration changes       (batch, 68, 257)
        Conv, ReLU, pool, dropout   (batch, 32, 128)
        Conv, ReLU, pool, dropout   (batch, 32, 64)
        Conv, ReLU, pool, dropout   (batch, 32, 32)
        Flatten                     (batch, 1024)
        Two dense layers            (batch, 256) -> (batch, 128)
        Logits                      (batch, n_outputs)

    .. rubric:: Macro Components

    - ``FNIRSCNN2a.blocks``. **Operations.** Three temporal convolutions,
      each followed by activation, max pooling and dropout. **Role.**
      Combine short responses at progressively coarser time scales.
    - ``FNIRSCNN2a.dense``. **Operations.** Two linear maps with activation.
      **Role.** Combine responses at different positions within the window.
    - ``FNIRSCNN2a.final_layer``. **Operations.** Linear projection.
      **Role.** Return one logit per class.

    .. rubric:: Temporal, Spatial, and Spectral Encoding

    - **Temporal.** Each pool drops an incomplete trailing group. With the
      default parameters a final pooled value spans 22 input samples and
      neighbouring values are eight samples apart.
    - **Spatial.** Each first-stage filter spans every site. Keep the
      training montage, sampling rate, units and window alignment at test time.
    - **Spectral.** There is no explicit frequency transform.
    - **Chromophores.** Stack all HbO rows followed by the matching HbR
      rows. Flattening the chromophore and site axes in both the input and
      the first filter preserves the full-height convolution of fNIRSAtlas.

    .. rubric:: Additional Mechanisms

    The model takes finite concentration traces. Perform optical-density
    conversion and filtering before windowing. Dropout acts independently
    on pooled values during training.

    Parameters
    ----------
    n_filters : int, default=32
        Number of filters in each convolution. CNN2-b uses 64.
    kernel_size : int, default=3
        Temporal kernel length. Symmetric padding preserves length for
        odd kernels and removes one sample for even kernels.
    pool_size : int, default=2
        Size and stride of each max pool.
    hidden_sizes : tuple of two int, default=(256, 128)
        Widths of the two dense layers.
    drop_prob : float, default=0.5
        Dropout probability after each pool.
    activation : type[nn.Module], default=nn.ReLU
        Activation after each convolution and hidden linear layer.

    References
    ----------
    .. footbibliography::
    """

    _time_axis = "fixed"
    _channel_axis = "fixed"

    def __init__(
        self,
        n_outputs: int | None = None,
        n_chans: int | None = None,
        chs_info: list[dict] | None = None,
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        sfreq: float | None = None,
        *,
        n_filters: int = 32,
        kernel_size: int = 3,
        pool_size: int = 2,
        hidden_sizes: tuple[int, int] = (256, 128),
        drop_prob: float = 0.5,
        activation: type[nn.Module] = nn.ReLU,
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

        if len(hidden_sizes) != 2:
            raise ValueError(f"hidden_sizes must have two entries, got {hidden_sizes}.")
        for name, size in (
            ("n_chans", self.n_chans),
            ("n_outputs", self.n_outputs),
            ("n_filters", n_filters),
            ("kernel_size", kernel_size),
            ("pool_size", pool_size),
            ("hidden_sizes", hidden_sizes[0]),
            ("hidden_sizes", hidden_sizes[1]),
        ):
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ValueError(f"{name} must use positive integers, got {size}.")
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        if not isinstance(activation, type) or not issubclass(activation, nn.Module):
            raise ValueError(
                f"activation must be an nn.Module class, got {activation!r}."
            )

        padding = (kernel_size - 1) // 2
        # Work back from one pooled value through the three stages.
        loss = kernel_size - 1 - 2 * padding
        minimum = pool_size**3 + loss * (pool_size**2 + pool_size + 1)
        if self.n_times < minimum:
            raise ValueError(f"n_times must be at least {minimum}, got {self.n_times}.")
        self.blocks = nn.Sequential()
        width = self.n_times
        for channels in (self.n_chans, n_filters, n_filters):
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(channels, n_filters, kernel_size, padding=padding),
                    activation(),
                    nn.MaxPool1d(pool_size),
                    nn.Dropout(drop_prob),
                )
            )
            width = (width - loss) // pool_size
        self.dense = nn.Sequential(
            nn.Linear(n_filters * width, hidden_sizes[0]),
            activation(),
            nn.Linear(*hidden_sizes),
            activation(),
        )
        self.final_layer = nn.Linear(hidden_sizes[1], self.n_outputs)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Map (batch, channels, time) to (batch, outputs) logits.

        With ``return_features=True``, return a dictionary with the last
        hidden activation in ``features`` and ``cls_token=None``.
        """
        # Pool three scales of responses (batch, filters, pooled time).
        x = self.blocks(x)
        # Preserve temporal positions (batch, filters * pooled time).
        x = x.flatten(1)
        # Combine positions (batch, hidden_sizes[1]).
        x = self.dense(x)
        if return_features:
            return {"features": x, "cls_token": None}
        # Class scores (batch, n_outputs).
        return self.final_layer(x)
