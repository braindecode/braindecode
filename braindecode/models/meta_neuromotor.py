# Authors: Meta Platforms, Inc. and affiliates (original)
#          Bruno Aristimunha <b.aristimunha@gmail.com> (Braindecode adaptation)
#
# License: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)
#
# Architecture adapted from the official implementation at
# https://github.com/facebookresearch/generic-neuromotor-interface
# released under CC BY-NC 4.0. This derivative inherits the same
# noncommercial terms and is not covered by braindecode's BSD-3 license!

from __future__ import annotations

import warnings
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Literal

import torch
import torch.nn.functional as F
import torchaudio.functional as ta_functional
import torchaudio.transforms as ta_transforms
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import nn

from braindecode.functional import spectral_input
from braindecode.functional._real_dft import real_stft
from braindecode.functional.functions import _is_onnx_export
from braindecode.models.base import EEGModuleMixin

_LPadType = int | Literal["none", "steady", "full"]


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class MetaNeuromotorHand(EEGModuleMixin, nn.Module, license="cc-by-nc-4.0"):
    r"""Generic neuromotor interface for handwriting from Meta (2025) [gni2025]_.

    :bdg-info:`Attention/Transformer` :bdg-success:`Convolution`

    .. figure:: https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41586-025-09255-w/MediaObjects/41586_2025_9255_Fig1_HTML.png
        :align: center
        :alt: Platform and decoding pipeline from the Nature paper (Figure 1).
        :width: 700px

        Figure 1 from the paper [gni2025]_ - *"A hardware and software
        platform for high-throughput recording and real-time decoding of
        sEMG at the wrist."* Shows the 16-channel sEMG-RD wristband, the
        three tasks (handwriting, gestures, wrist control) and the
        per-task decoding pipeline at a block level.

    Conformer-based surface-EMG-to-character decoder for the handwriting
    task of Meta's generic neuromotor interface (CTRL-labs at Reality
    Labs, Nature 2025). Takes raw 16-channel surface EMG recorded at the
    wrist and emits a per-token score sequence for CTC decoding
    [graves2006ctc]_. The upstream repository
    (`facebookresearch/generic-neuromotor-interface
    <https://github.com/facebookresearch/generic-neuromotor-interface>`_)
    ships one architecture per task: 1-DOF wrist control, discrete
    gestures and handwriting. Only the handwriting head is ported here.

    .. rubric:: Macro Components

    The forward pass is a strict sequence of five modules, in order:

    1. ``_MultivariatePowerFrequencyFeatures`` (MPF features, fixed
       signal-processing stage, no trainable parameters).

       - Channel-wise STFT (:func:`torch.stft`) -- ``n_fft=64`` (32 ms),
         hop ``10`` (5 ms), Hann window.
       - Strided windowing of consecutive STFT bins into
         ``mpf_window_length`` (80 ms) windows sliding every
         ``mpf_stride`` (20 ms).
       - Per-pair cross-spectral density across channels, squared
         magnitude.
       - Frequency-band averaging over 6 bands
         (0-50, 30-100, 100-225, 225-375, 375-700, 700-1000 Hz).
       - SPD matrix logarithm via eigendecomposition
         (Barachant et al. 2012; [pyriemann]_).

       Output shape ``(batch, num_freq_bins, n_chans, n_chans, time')``
       at 50 Hz (= ``sfreq / mpf_stride``).

    2. ``_MaskAug`` -- SpecAugment [park2019specaug]_ on the MPF
       features during training, no-op at eval. Zero parameters.
       Hyperparameters ``mask_max_num_masks=(3, 2)`` and
       ``mask_max_lengths=(5, 1)`` match the released checkpoints.

    3. ``_RotationInvariantMPFMLP`` -- armband-rotation invariance.

       - Circular roll of the 16-channel cross-spectral matrix by each
         offset in ``invariance_offsets`` (default ``{-1, 0, +1}``).
       - Vectorize upper triangle keeping only ``num_adjacent_cov``
         off-diagonals (assumes circular adjacency of the armband).
       - Shared MLP applied to each rotated vector.
       - Mean-pool across rotations -- enforces approximate invariance
         to rigid rotations of the armband around the wrist.

       Output shape ``(batch, hidden_dim, time')`` with
       ``hidden_dim = 64`` by default.

    4. Causal conformer encoder [gulati2020conformer]_.

       - Block structure: FF(half) -> windowed causal multi-head
         attention -> depthwise convolution -> FF(half) ->
         :class:`torch.nn.LayerNorm`.
       - Depth: 15 blocks. The paper's schedule has stride ``2`` at
         blocks 5 and 10 (total 4x temporal downsampling) and attention
         window ``16`` for blocks 1-10 then ``8`` for blocks 11-15.
       - Causality: attention is restricted to a fixed local window
         ending at the current frame, so the encoder runs as a streaming
         causal decoder. A frame-stacking step before the stack halves
         the frame rate once more.

    5. :class:`torch.nn.Linear` classification head, optionally followed
       by :func:`torch.nn.functional.log_softmax`. The final linear
       projects to ``n_outputs`` (vocabulary size, default ``100``).
       Log-softmax is gated by ``log_softmax``; disabled by default
       since braindecode models conventionally return logits.

    .. rubric:: Hardware, signal and training corpus

    The upstream sEMG-RD research wristband has 48 electrode pins
    arranged as 16 bipolar channels aligned with the proximal-distal
    forearm axis, a 2 kHz sample rate, a ~2.46 uVrms noise floor, and
    an analog front-end with a 20 Hz high-pass and 850 Hz low-pass.
    Before featurization the raw signal is rescaled by ``2.46e-6``
    (to unit noise s.d.) and digitally high-passed at 40 Hz (4th-order
    Butterworth) to suppress motion artifacts.

    The published handwriting decoder was trained on recordings from
    ~6,627 participants (~1 h 15 min each) prompted to "write" text
    sampled from Simple English Wikipedia, the Google Schema-guided
    Dialogue dataset and Reddit, in three postures (seated on surface,
    seated on leg, standing on leg). Participants wrote letters, digits,
    words and phrases; spaces were either implicit or prompted by a
    right-dash token produced via a right-index swipe. Training sizes
    scale geometrically from 25 to 6,527 participants; validation and
    test sets hold 50 participants each.

    .. rubric:: MPF featurizer (paper defaults)

    ``sEMG (2 kHz)`` ->
    ``STFT(n_fft=64 samples / 32 ms, hop=10 samples / 5 ms)`` ->
    per-pair complex cross-spectrum -> squared magnitude, band-averaged
    into 6 bins, then matrix-log on each 16x16 SPD matrix, produced
    every ``mpf_stride = 40 samples (20 ms)`` over a
    ``mpf_window_length = 160 samples (80 ms)`` window. Output rate:
    50 Hz before the conformer's ``time_reduction_stride`` and the
    2x internal strides.

    The paper's frequency bins are non-overlapping (0-62.5, 62.5-125,
    125-250, 250-375, 375-687.5, 687.5-1000 Hz), but the upstream
    training config -- matched by the ``mpf_frequency_bins`` default --
    uses slightly overlapping bins (0-50, 30-100, 100-225, 225-375,
    375-700, 700-1000 Hz); the code default reproduces the released
    checkpoints.

    .. rubric:: Training recipe (paper values, not defaults of this class)

    - **Loss**: CTC [graves2006ctc]_ with FastEmit regularization
      [fastemit2021]_ to reduce streaming latency.
    - **Vocabulary**: lowercase ``[a-z]``, digits ``[0-9]``, punctuation
      ``[,.?'!]`` and four control gestures (``space``, ``dash``,
      ``backspace``, ``pinch``); the deployed networks used
      ``vocab_size = 100`` (the default) to reserve blank / unused
      slots. Greedy CTC decoding (collapse repeats) was used at test.
    - **Optimizer**: AdamW, ``weight_decay = 5e-2``.
    - **Learning rate**: cosine annealing from ``6e-4`` (1 M-parameter
      model) or ``3e-4`` (60 M) with a 1,500-step warmup and
      ``min_lr = 0``.
    - **Batching**: global batch size 512 (= 32 processes x 16),
      prompts zero-padded to the longest in the batch; gradient
      clipping at norm ``0.1``; 200 epochs. Training the largest model
      took ~4 d 17 h on 4 x NVIDIA A10G GPUs.
    - **Augmentation**: SpecAugment on the MPF features (time and
      frequency masks; ``mask_max_num_masks=(3, 2)``,
      ``mask_max_lengths=(5, 1)``) plus random circular channel
      rotations of ``{-1, 0, +1}``.

    Reported closed-loop performance: ``20.9 WPM`` on held-out naive
    users (n = 20), compared with ``25.1 WPM`` on a pen-and-paper
    baseline and ``36 WPM`` on a mobile keyboard; personalization with
    20 min of data improves offline CER by ~16 %.

    .. rubric:: Output shape and CTC usage

    The forward pass returns a tensor of shape
    ``(batch, T_out, n_outputs)``, the natural layout for CTC.
    ``T_out`` is the downsampled emission sequence length and can be
    obtained from the input length via :meth:`compute_output_lengths`.
    For :class:`torch.nn.CTCLoss`, move the time dimension first:
    ``emissions.transpose(0, 1)``.

    .. warning::
        The rotation-invariant MLP assumes circular channel adjacency
        (the 16-electrode EMG armband used in the paper). For arbitrary
        EEG montages the rotation invariance is not meaningful and this
        model should not be used as-is.

    .. warning::
        **License -- noncommercial use only.** This module is a
        derivative of Meta's reference implementation and is released
        under `CC BY-NC 4.0
        <https://creativecommons.org/licenses/by-nc/4.0/>`_, the same
        license as the upstream repository. The paper itself is
        distributed under CC BY-NC-ND 4.0. Neither is covered by
        braindecode's BSD-3 license, and both must not be used in
        commercial products or services. Using the pretrained weights
        carries the same restriction.

    .. versionadded:: 1.5

    Parameters
    ----------
    n_outputs : int
        Vocabulary size for CTC. Defaults to ``100`` (handwriting
        charset).
    n_chans : int
        Number of EMG channels. Defaults to ``16`` (one armband).
    sfreq : float
        Sampling frequency in Hz. Defaults to ``2000``, unless
        ``n_times`` and ``input_window_seconds`` are both given, in which
        case it is inferred from them.
    mpf_window_length : int
        MPF window length in samples.
    mpf_stride : int
        MPF frame stride in samples.
    mpf_n_fft : int
        STFT window / FFT size.
    mpf_fft_stride : int
        STFT hop size. Must divide ``mpf_stride`` and be
        ``<= mpf_n_fft``.
    mpf_frequency_bins : sequence of (float, float) or None
        ``(low, high)`` Hz bands to average the cross-spectrum over.
        If ``None``, all FFT frequency bins are used.
    portable_matrix_log : bool
        Use float64 spectral features and discard eigenvalues at or below
        n_chans times float32 machine epsilon times the strongest eigenvalue across
        bands in each frame. Log contributions increase linearly from zero to full
        weight between one and two times this cutoff. This stabilizes raw ONNX
        inference on flat, low-gain, collinear or periodic signals. Defaults to
        False to preserve the released featurizer. Set this attribute on a
        loaded model to opt in.
    mask_max_num_masks : sequence of int
        Max number of SpecAugment masks per dim (order matches
        ``mask_dims``).
    mask_max_lengths : sequence of int
        Max mask length per dim (order matches ``mask_dims``).
    mask_dims : str
        Axes to mask, among ``"CFT"``. Defaults to ``"TF"``.
    mask_value : float
        Filler value for masked regions.
    invariance_hidden_dims : sequence of int
        Hidden layer sizes of the per-rotation MLP. Output feature dim
        is ``invariance_hidden_dims[-1]``.
    invariance_offsets : sequence of int
        Circular channel rotations to average over.
    num_adjacent_cov : int
        Number of adjacent off-diagonals of the cross-channel
        covariance matrix to keep.
    conformer_input_dim : int
        Conformer embedding dimension ``D``.
    conformer_ffn_dim : int
        Feed-forward hidden dim inside each block.
    conformer_kernel_size : int or sequence of int
        Depthwise-conv kernel size per block.
    conformer_stride : int or sequence of int
        Depthwise-conv stride per block. As a scalar, applied only to
        the last block (entire encoder downsamples by ``stride``); as a
        sequence of length ``conformer_num_layers``, applied per block.
        Defaults to the paper's 15-layer schedule
        ``(1, 1, 1, 1, 2) * 2 + (1,) * 5`` (2x downsampling at blocks 5
        and 10). When overriding ``conformer_num_layers``, also pass a
        matching schedule or a scalar.
    conformer_num_heads : int
        Number of attention heads.
    conformer_attn_window_size : int or sequence of int
        Attention receptive field per block. Defaults to the paper's
        15-layer schedule ``(16,) * 10 + (8,) * 5``. When overriding
        ``conformer_num_layers``, also pass a matching schedule or a
        scalar.
    conformer_num_layers : int
        Number of conformer blocks.
    drop_prob : float
        Dropout probability applied throughout the conformer (FFN,
        conv and attention blocks).
    time_reduction_stride : int
        Frame-stacking stride applied **before** the conformer.
        ``1`` disables it.
    log_softmax : bool
        If ``True``, apply :func:`torch.nn.functional.log_softmax` to
        the emissions. Disabled by default (braindecode models return
        logits).
    activation : type of nn.Module
        Activation class used inside the conformer feed-forward and
        convolution blocks. Defaults to :class:`torch.nn.SiLU`.
    invariance_activation : type of nn.Module
        Activation class used inside the rotation-invariant MLP.
        Defaults to :class:`torch.nn.LeakyReLU`.

    Examples
    --------
    Load Meta's pretrained handwriting checkpoint (`download script`_
    in the upstream repo)::

        import torch
        from braindecode.models import MetaNeuromotorHand

        ckpt = torch.load("model_checkpoint.ckpt", weights_only=False)
        sd = {
            k[len("network."):]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("network.")
        }

        model = MetaNeuromotorHand(n_times=32000, log_softmax=True)
        # load_state_dict applies the class-level ``mapping`` for
        # upstream keys.
        model.load_state_dict(sd, strict=True)

    .. _download script: https://github.com/facebookresearch/generic-neuromotor-interface#download-the-data-and-models

    References
    ----------
    .. [gni2025] CTRL-labs at Reality Labs (Kaifosh, P., Reardon, T. R.
        et al.), 2025. A generic non-invasive neuromotor interface for
        human-computer interaction. Nature 645, 702-710.
        https://doi.org/10.1038/s41586-025-09255-w
    .. [gulati2020conformer] Gulati, A. et al., 2020. Conformer:
        convolution-augmented transformer for speech recognition.
        Proc. Interspeech, 5036-5040.
    .. [graves2006ctc] Graves, A., Fernandez, S., Gomez, F.,
        Schmidhuber, J., 2006. Connectionist temporal classification:
        labelling unsegmented sequence data with recurrent neural
        networks. Proc. ICML, 369-376.
    .. [park2019specaug] Park, D. S. et al., 2019. SpecAugment:
        a simple data augmentation method for automatic speech
        recognition. Proc. Interspeech, 2613-2617.
    .. [fastemit2021] Yu, J. et al., 2021. FastEmit: low-latency
        streaming ASR with sequence-level emission regularization.
        Proc. ICASSP.
    .. [pyriemann] Barachant, A., Barthelemy, Q., King, J.-R., Gramfort,
        A., Chevallier, S., Rodrigues, P. L. C., ... Aristimunha, B.,
        2026. pyRiemann (v0.10). Zenodo.
        https://doi.org/10.5281/zenodo.593816
    """

    _time_axis = "free"
    _channel_axis = "fixed"  # fixed: rotation_invariant_mlp.fully_connected_layers.0.weight is sized by n_chans

    mapping = {
        "featurizer.window": "featurizer.stft.window",
        "featurizer.window_normalization_factor": "featurizer.stft.window_norm",
        "featurizer.freq_masks": "featurizer.band_averager.freq_masks",
        "conformer.3.weight": "final_layer.weight",
        "conformer.3.bias": "final_layer.bias",
    }

    def __init__(
        self,
        n_outputs: int = 100,
        n_chans: int = 16,
        sfreq: float | None = None,
        # MPF featurizer
        mpf_window_length: int = 160,
        mpf_stride: int = 40,
        mpf_n_fft: int = 64,
        mpf_fft_stride: int = 10,
        mpf_frequency_bins: Sequence[Sequence[float]] | None = (
            (0.0, 50.0),
            (30.0, 100.0),
            (100.0, 225.0),
            (225.0, 375.0),
            (375.0, 700.0),
            (700.0, 1000.0),
        ),
        # SpecAugment
        mask_max_num_masks: Sequence[int] = (3, 2),
        mask_max_lengths: Sequence[int] = (5, 1),
        mask_dims: str = "TF",
        mask_value: float = 0.0,
        # Rotation-invariant MLP
        invariance_hidden_dims: Sequence[int] = (64,),
        invariance_offsets: Sequence[int] = (-1, 0, 1),
        num_adjacent_cov: int = 8,
        # Conformer
        conformer_input_dim: int = 64,
        conformer_ffn_dim: int = 128,
        conformer_kernel_size: int | Sequence[int] = 8,
        conformer_stride: int | Sequence[int] = ((1, 1, 1, 1, 2) * 2 + (1,) * 5),
        conformer_num_heads: int = 4,
        conformer_attn_window_size: int | Sequence[int] = ((16,) * 10 + (8,) * 5),
        conformer_num_layers: int = 15,
        drop_prob: float = 0.1,
        time_reduction_stride: int = 2,
        log_softmax: bool = False,
        activation: type[nn.Module] = nn.SiLU,
        invariance_activation: type[nn.Module] = nn.LeakyReLU,
        # Standard braindecode args
        n_times: int | None = None,
        input_window_seconds: float | None = None,
        chs_info: list[dict] | None = None,
        *,
        portable_matrix_log: bool = False,
    ) -> None:
        if sfreq is None and (n_times is None or input_window_seconds is None):
            sfreq = 2000.0
        super().__init__(
            n_outputs=n_outputs,
            n_chans=n_chans,
            chs_info=chs_info,
            n_times=n_times,
            input_window_seconds=input_window_seconds,
            sfreq=sfreq,
        )
        del n_outputs, n_chans, sfreq, n_times, input_window_seconds, chs_info

        self.log_softmax = log_softmax
        n_mpf_freqs = (
            len(mpf_frequency_bins)
            if mpf_frequency_bins is not None
            else mpf_n_fft // 2 + 1
        )

        self.featurizer = _MultivariatePowerFrequencyFeatures(
            window_length=mpf_window_length,
            stride=mpf_stride,
            n_fft=mpf_n_fft,
            fft_stride=mpf_fft_stride,
            fs=self.sfreq,
            frequency_bins=mpf_frequency_bins,
        )
        self.portable_matrix_log = portable_matrix_log

        self.specaug = _MaskAug(
            max_num_masks=list(mask_max_num_masks),
            max_mask_lengths=list(mask_max_lengths),
            dims=mask_dims,
            mask_value=mask_value,
        )

        self.rotation_invariant_mlp = _RotationInvariantMPFMLP(
            num_channels=self.n_chans,
            num_freqs=n_mpf_freqs,
            hidden_dims=list(invariance_hidden_dims),
            offsets=list(invariance_offsets),
            num_adjacent_cov=num_adjacent_cov,
            activation=invariance_activation,
        )
        self.features_to_sequence = Rearrange(
            "batch features time -> batch time features"
        )

        self.conformer = _build_handwriting_encoder(
            in_dim=invariance_hidden_dims[-1],
            input_dim=conformer_input_dim,
            ffn_dim=conformer_ffn_dim,
            kernel_size=conformer_kernel_size,
            stride=conformer_stride,
            num_heads=conformer_num_heads,
            attn_window_size=conformer_attn_window_size,
            num_layers=conformer_num_layers,
            drop_prob=drop_prob,
            time_reduction_stride=time_reduction_stride,
            activation=activation,
        )

        # Slice describing the valid emission region (used by CTC length
        # computation). ``compute_output_lengths`` only reads ``start`` and
        # ``step``, so ``stop`` is ``None`` for clarity.
        self.output_slice: slice = slice(
            self.conformer.extra_left_context, None, self.conformer.stride
        )

        # Final classification head (kept as a top-level module so that
        # ``reset_head`` and braindecode's "last child is final_layer" convention
        # work uniformly).
        self.final_layer = nn.Linear(conformer_input_dim, self.n_outputs)
        lo = max(1, mpf_window_length, mpf_n_fft)
        hi = max(lo, self._signal_param("n_times") or 64000)
        while int(self.compute_output_lengths(torch.tensor([hi]))[0]) < 1:
            hi *= 2
        while lo < hi:
            mid = (lo + hi) // 2
            if int(self.compute_output_lengths(torch.tensor([mid]))[0]) >= 1:
                hi = mid
            else:
                lo = mid + 1
        self._min_n_times = lo

    @property
    def portable_matrix_log(self) -> bool:
        """Whether the featurizer uses the portable numerical rank convention."""
        return self.featurizer.portable_matrix_log

    @portable_matrix_log.setter
    @torch.jit.unused
    def portable_matrix_log(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise ValueError("portable_matrix_log must be a bool.")
        self.featurizer.portable_matrix_log = enabled
        # Older pickles predate the key in the saved constructor arguments.
        for config in (
            getattr(self, "_braindecode_init_kwargs", None),
            getattr(self, "_hub_mixin_config", None),
        ):
            if config is not None:
                config["portable_matrix_log"] = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the full pipeline.

        Parameters
        ----------
        x : torch.Tensor
            Raw multi-channel input of shape ``(batch, n_chans, n_times)``.

        Returns
        -------
        emissions : torch.Tensor
            Shape ``(batch, T_out, n_outputs)``. Log-probabilities if
            ``log_softmax=True``, otherwise logits.
        """
        x = self.featurizer(x)
        x = self.specaug(x)
        x = self.rotation_invariant_mlp(x)
        x = self.features_to_sequence(x)
        x = self.conformer(x)
        x = self.final_layer(x)
        if self.log_softmax:
            x = F.log_softmax(x, dim=-1)
        return x

    def reset_head(self, n_outputs: int) -> None:
        """Replace the classification head for a new number of outputs."""
        self.final_layer = nn.Linear(self.final_layer.in_features, n_outputs)
        self._n_outputs = n_outputs
        self._update_init_kwargs(n_outputs=n_outputs)

    def compute_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute the valid emission length for each input sequence.

        This is the length that should be passed to :class:`~torch.nn.CTCLoss`
        as ``input_lengths``.

        Parameters
        ----------
        input_lengths : torch.Tensor
            Integer tensor of shape ``(batch,)`` holding the input time
            lengths in samples.

        Returns
        -------
        torch.Tensor
            Integer tensor of shape ``(batch,)`` with emission lengths.
        """
        lengths = self.featurizer.compute_time_downsampling(input_lengths)
        slc = self.output_slice
        # ``floor`` (not ``trunc``): an input shorter than the first emission
        # must map to 0 emissions, not 1.
        lengths = (
            torch.div(lengths - slc.start - 1, slc.step, rounding_mode="floor") + 1
        )
        return lengths.clamp_min(0)

    def get_output_shape(self) -> tuple[int, ...]:
        """Shape of the ``forward`` output for one window, ``(1, T_out, n_outputs)``.

        ``T_out`` is :meth:`compute_output_lengths` of ``n_times``: the
        featurizer's frames, then the output slice.
        """
        n_emissions = int(self.compute_output_lengths(torch.tensor([self.n_times]))[0])
        if n_emissions < 1:
            raise ValueError(
                f"n_times={self.n_times} is too short: the featurizer and the "
                "output slice leave no emission. Use longer windows."
            )
        return (1, n_emissions, self.final_layer.out_features)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


class _ChannelwiseSTFT(ta_transforms.Spectrogram):
    """Short-time Fourier transform applied independently to every channel.

    First stage of the MPF featurizer. Thin subclass of
    :class:`torchaudio.transforms.Spectrogram` configured to match the
    paper [gni2025]_: Hann window with ``periodic=False``, ``center=False``
    for strict causality, ``normalized=True`` so every output column is
    divided by the Euclidean norm of the window, ``power=None`` so the
    result is complex. Input ``(batch, channels, time)`` becomes
    ``(batch, channels, n_fft // 2 + 1, num_stft_frames)`` complex with
    ``num_stft_frames = 1 + (time - n_fft) // hop_length``.

    Also registers a ``window_norm`` buffer, unused in forward but kept
    for state-dict compatibility with the upstream Meta checkpoint (which
    stores ``window_normalization_factor`` as a persistent scalar).

    Paper defaults (handwriting decoder): ``n_fft = 64`` (32 ms at 2 kHz),
    ``hop_length = 10`` (5 ms). The module has no trainable parameters.

    Parameters
    ----------
    n_fft : int
        FFT size (also STFT window length, in samples).
    hop_length : int
        STFT hop, in samples. Must be smaller than ``n_fft``.
    """

    def __init__(self, n_fft: int, hop_length: int) -> None:
        super().__init__(
            n_fft=n_fft,
            hop_length=hop_length,
            window_fn=lambda n: torch.hann_window(n, periodic=False),
            center=False,
            normalized=True,
            onesided=True,
            power=None,
        )
        # Kept for upstream-checkpoint key compatibility; not read anywhere.
        self.register_buffer("window_norm", torch.linalg.vector_norm(self.window))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # Spectrogram.forward with the window on the input's device and dtype
        # (spectral_input: float32 at least, CPU for HPU). Complex output.
        x = spectral_input(waveform)
        return ta_functional.spectrogram(
            x,
            self.pad,
            self.window.to(x),
            self.n_fft,
            self.hop_length,
            self.win_length,
            self.power,
            self.normalized,
            self.center,
            self.pad_mode,
            self.onesided,
        )


class _FrequencyBandAverager(nn.Module):
    """Reduce high-resolution FFT bins to a few coarse ``(low, high)`` Hz bands.

    Each band is defined by a ``(low, high)`` pair in Hz and acts as an
    indicator mask over the FFT grid: bin ``k`` is kept if
    ``low < freqs_hz[k] <= high``. The module returns, per band, the
    mean of the input tensor over the bins in that band. This is the
    "binning + sum over frequency bins" step of the MPF features in
    [gni2025]_, Methods ("MPF features").

    The paper's six non-overlapping bands span 0 Hz up to the Nyquist
    frequency at ``fs = 2 kHz``:

        (0, 62.5), (62.5, 125), (125, 250),
        (250, 375), (375, 687.5), (687.5, 1000)   # Hz

    The released training config in ``facebookresearch/generic-
    neuromotor-interface`` - mirrored by :class:`MetaNeuromotorHand`'s
    ``mpf_frequency_bins`` default - uses slightly overlapping bands
    that reproduce the pretrained checkpoints:

        (0, 50), (30, 100), (100, 225),
        (225, 375), (375, 700), (700, 1000)       # Hz

    Pass ``frequency_bins=None`` to disable the averaging and return the
    raw FFT-bin axis (a no-op forward).

    Parameters
    ----------
    n_fft : int
        FFT size used by the upstream ``_ChannelwiseSTFT`` (needed
        to recover the Hz grid of the FFT bins).
    fs : float
        Sampling frequency in Hz.
    frequency_bins : sequence of (float, float) or None
        Bands to average over. When ``None``, the module is a no-op.

    Notes
    -----
    Input : ``(batch, time, freqs, channels1, channels2)``.
    Output: ``(batch, time, num_bands, channels1, channels2)``.

    ``freq_masks`` is a ``(1, 1, num_bands, n_fft // 2 + 1, 1, 1)``
    float buffer. Each band must contain at least one FFT bin; the
    constructor raises if a band is empty for the given ``fs / n_fft``.

    A band's output is ``weighted.sum(freq_axis) / mask.sum(freq_axis)``,
    i.e. an arithmetic mean over the FFT bins the band selects.

    References
    ----------
    See ``_MultivariatePowerFrequencyFeatures``.
    """

    def __init__(
        self,
        n_fft: int,
        fs: float,
        frequency_bins: Sequence[tuple[float, float]] | None,
    ) -> None:
        super().__init__()

        self.frequency_bins = frequency_bins
        self.n_output_freqs = n_fft // 2 + 1

        if frequency_bins is not None:
            freq_masks = self._build_freq_masks(n_fft, fs, frequency_bins)
            self.register_buffer("freq_masks", freq_masks)
            self.n_output_freqs = len(frequency_bins)

    @staticmethod
    def _build_freq_masks(
        n_fft: int,
        fs: float,
        frequency_bins: Sequence[tuple[float, float]],
    ) -> torch.Tensor:
        freqs_hz = torch.fft.rfftfreq(n_fft, d=1.0 / fs)
        freq_masks = torch.stack(
            [
                torch.logical_and(freqs_hz > start, freqs_hz <= end)
                for start, end in frequency_bins
            ]
        ).to(dtype=torch.float32)
        if (freq_masks.sum(dim=1) == 0).any():
            raise ValueError("Each frequency band must contain at least one FFT bin")
        return rearrange(freq_masks, "band freq -> 1 1 band freq 1 1")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.frequency_bins is None:
            return x

        freq_masks = self.freq_masks.to(x)
        # Sum each band's bins as one matmul with the (band, freq) masks.
        summed = torch.einsum("btfij,nf->btnij", x, freq_masks[0, 0, :, :, 0, 0])
        return summed / freq_masks.sum(dim=3)


class _CrossSpectralDensity(nn.Module):
    """Magnitude-squared cross-spectral density between every channel pair.

    Paper rationale (Methods, "MPF features"): *"The cross-spectral
    density was chosen to preserve cross-channel relationships in the
    spectral domain."* The paper's matrix-log step that follows (see
    ``_SPDMatrixLog``) cites Barachant et al. 2012's Riemannian-
    geometry BCI pipelines and the pyRiemann toolbox [pyriemann]_.

    Given per-window per-channel STFT samples
    ``X`` of shape ``(channels, window)`` (complex), this module
    computes, per MPF window and per FFT bin:

    .. math::

        C = \\frac{1}{\\text{window}}\\, X \\, X^{H},
        \\qquad C \\in \\mathbb{C}^{\\text{channels} \\times
        \\text{channels}},

    where :math:`X^{H}` denotes the conjugate transpose, and then
    returns ``|C|**2`` (element-wise squared magnitude). The paper's
    Methods prose describes the ordering in the opposite direction
    (sum across frequency first, then take the squared magnitude);
    this code does element-wise ``|.|**2`` here and lets the downstream
    ``_FrequencyBandAverager`` sum real values. That is the order
    used by the released upstream implementation and reproduced by the
    pretrained checkpoints.

    Notes
    -----
    Implemented with einops ``pack`` / ``unpack`` so the same matmul
    broadcasts over any leading ``(batch, time, freq)`` structure. The
    module has no trainable parameters.

    Input : ``(..., channels, window)``, complex.
    Output: ``(..., channels1, channels2)``, real.

    References
    ----------
    See ``_MultivariatePowerFrequencyFeatures``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.transpose_last_two = Rearrange(
            "items channels window -> items window channels"
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        window_size = inputs.shape[-1]
        # Flatten all leading dims so matmul broadcasts uniformly.
        outputs = inputs.reshape(-1, inputs.shape[-2], window_size)
        outputs = (outputs @ self.transpose_last_two(outputs.conj())) / window_size
        outputs = outputs.abs().pow(2)
        return outputs.unflatten(0, inputs.shape[:-2])


@torch.jit.unused
def _cpu_eigh(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.linalg.eigh`` of a batch of matrices on all CPU threads.

    torch's CPU ``eigh`` solves a batch one matrix after another on one
    thread. Chunks of the batch in a thread pool (the op releases the GIL)
    give the same per-matrix results on every thread.
    """
    flat = inputs.reshape(-1, inputs.shape[-2], inputs.shape[-1])
    # ponytail: at least 256 matrices per chunk so small batches skip the pool.
    n_chunks = min(torch.get_num_threads(), flat.shape[0] // 256)
    # torch.compile / torch.export trace on this thread only.
    if n_chunks < 2 or torch.compiler.is_compiling():
        return torch.linalg.eigh(inputs)
    grad_enabled = torch.is_grad_enabled()

    def eigh(chunk):  # grad mode is thread-local
        with torch.set_grad_enabled(grad_enabled):
            return torch.linalg.eigh(chunk)

    with ThreadPoolExecutor(n_chunks) as pool:
        parts = list(pool.map(eigh, flat.chunk(n_chunks)))
    eigvals = torch.cat([part[0] for part in parts]).reshape(inputs.shape[:-1])
    eigvecs = torch.cat([part[1] for part in parts]).reshape(inputs.shape)
    return eigvals, eigvecs


def _portable_log_values(values: torch.Tensor, n_chans: int) -> torch.Tensor:
    """Map roundoff-scale eigenvalues to zero relative to the frame's spectrum."""
    # The shared scale across bands also excludes roundoff in unoccupied FFT bins.
    cutoff = values.amax(dim=(-2, -1), keepdim=True) * (n_chans * 2.0**-23)
    # Taper the cutoff so roundoff at its boundary cannot switch an entire log term.
    weight = (values / torch.where(cutoff > 0, cutoff, 1.0) - 1).clamp(0, 1)
    return weight * torch.where(values > 0, values, 1.0).log()


def _jacobi_unfinished(off_diag, step, matrix, vectors):
    """Stop when every off-diagonal entry is at roundoff or the sweep limit is reached."""
    size = matrix.size(-1)
    residual = (matrix * off_diag).abs().amax(dim=tuple(range(matrix.ndim)))
    return (residual > size * torch.finfo(matrix.dtype).eps) & (
        step < max(8, size) * (size - 1)
    )


def _jacobi_rotate(eye, cycle, step, matrix, vectors):
    """Rotate disjoint pairs of columns and cycle the pairings for the next round."""
    size = matrix.size(-1)
    diag = matrix.diagonal(dim1=-2, dim2=-1)
    delta = (diag.flip(-1) - diag)[..., : size // 2] / 2
    b = matrix.flip(-1).diagonal(dim1=-2, dim2=-1)[..., : size // 2]
    # The smaller tangent avoids cancellation and leaves orthogonal axes intact.
    tau = delta / torch.where(b == 0, 1.0, b)
    t = torch.where(tau < 0, -1.0, 1.0) / (tau.abs() + (1 + tau.square()).sqrt())
    t = torch.where(b == 0, 0.0, t)
    t = torch.cat((t, -t.flip(-1)), dim=-1).unsqueeze(-1)
    rotation = (eye + t * eye.flip(-1)) * (1 + t.square()).rsqrt()
    rotation = rotation.index_select(-1, cycle)
    return step + 1, rotation.mT @ matrix @ rotation, vectors @ rotation


def _jacobi_eigh(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagonalize symmetric matrices with cyclic Jacobi rotations in an ONNX Loop."""
    n = inputs.size(-1)
    x = inputs.double()
    if n % 2:
        x = F.pad(x, (0, 1, 0, 1))
    # Set a relative stopping criterion per matrix, including silent frames.
    scale = x.abs().amax(dim=(-2, -1), keepdim=True)
    scale = torch.where(scale == 0, 1.0, scale)
    x = (x / scale).contiguous()
    size = x.size(-1)
    eye = torch.eye(size, dtype=x.dtype, device=x.device)
    # Opposite columns form independent pairs. Cycling all but the first
    # column visits every pair in size - 1 rounds.
    cycle = torch.tensor([0, size - 1, *range(1, size - 1)], device=x.device)
    _, x, vectors = torch.while_loop(
        partial(_jacobi_unfinished, 1 - eye),
        partial(_jacobi_rotate, eye, cycle),
        (x.new_zeros((), dtype=torch.long), x, eye.expand_as(x).contiguous()),
    )
    values = x.diagonal(dim1=-2, dim2=-1) * scale.squeeze(-1)
    # Discard the padding row. The extra eigenvalue contributes zero to the log.
    return values, vectors[..., :n, :]


class _SPDMatrixLog(nn.Module):
    """SPD matrix logarithm via eigendecomposition (Log-Euclidean framework).

    Computes ``log(A) = V diag(log(eigvals)) V^T`` on a batch of
    symmetric positive-(semi-)definite matrices, producing their tangent
    vectors at the identity in the Barachant 2012 Log-Euclidean sense.

    Matches the upstream Meta implementation [gni2025]_ exactly:
    eigenvalues are log-transformed first, and any resulting ``NaN`` /
    ``-inf`` (from zero or numerically negative eigenvalues) is replaced
    with ``0``. Clamping to a positive floor *before* the log would be
    more numerically robust but would shift ``log`` outputs for small
    eigenvalues enough to diverge from the pretrained checkpoints - see
    the paper's `facebookresearch/generic-neuromotor-interface
    <https://github.com/facebookresearch/generic-neuromotor-interface>`_
    reference code. The opt-in portable mode uses the numerical rank convention
    documented on :class:`MetaNeuromotorHand`.

    See Also
    --------
    :func:`spd_learn.functional.matrix_log`
        A more feature-complete matrix-log in the
        `SPD Learn <https://spdlearn.org/>`_ library, part of a broader
        suite of Riemannian SPD operations (exp map, parallel transport,
        geodesics, SPDNet-family models). It applies an eigenvalue
        ``safe_clamp`` by default, which is a different numerical
        convention from the one frozen into Meta's pretrained
        checkpoint - so we inline the minimal operation here rather
        than add ``spd_learn`` as a hard dependency of this model.
    """

    def __init__(self) -> None:
        super().__init__()
        self.broadcast_eigvals = Rearrange("... channels -> ... 1 channels")
        self.transpose_eigvecs = Rearrange("... row col -> ... col row")

    def forward(self, inputs: torch.Tensor, portable: bool = False) -> torch.Tensor:
        exporting = _is_onnx_export(inputs)
        if not torch.jit.is_scripting() and exporting:
            eigvals, eigvecs = _jacobi_eigh(inputs)
        elif not torch.jit.is_scripting() and inputs.device.type == "cpu":
            eigvals, eigvecs = _cpu_eigh(inputs)
        else:
            eigvals, eigvecs = torch.linalg.eigh(inputs)
        if portable:
            eigvals = _portable_log_values(eigvals, inputs.size(-1))
        elif exporting:
            # ONNX narrows the float64 limits used by nan_to_num.
            eigvals = torch.where(eigvals > 0, eigvals.log(), 0.0)
        else:
            eigvals = eigvals.log().nan_to_num(nan=0.0, neginf=0.0)
        result = (eigvecs * self.broadcast_eigvals(eigvals)) @ self.transpose_eigvecs(
            eigvecs
        )
        return result.to(inputs)


class _MultivariatePowerFrequencyFeatures(nn.Module):
    """Multivariate power frequency (MPF) features from raw sEMG.

    MPF is the handwriting / wrist decoder's front-end featurizer from
    [gni2025]_ (Methods, "MPF features"). The module converts a raw
    multichannel time series into a per-band, time-strided stack of
    channel-by-channel cross-spectral matrices, followed by a per-matrix
    Log-Euclidean map. The paper cites Barachant et al. 2012 for the
    matrix-log step and the pyRiemann toolbox [pyriemann]_ for the
    reference implementation of both the cross-spectral density
    estimation and the matrix logarithm.

    Rationale (paper excerpt). *"In the case of EEG, MPF features have
    proven to be a simple and robust featurization achieving state of
    the art, or near state of the art, performance for many tasks. In
    agreement with the literature, we find that MPF features offer
    clear advantages on the wrist classification task over RMS power
    (Extended Data Fig. 6)."*

    .. rubric:: Pipeline

    The five stages are composed in this order; each is a separate
    submodule for readability and bit-exact parity with upstream:

    1. ``_ChannelwiseSTFT`` - complex DFT per channel.
       ``n_fft=64`` (32 ms at 2 kHz), hop ``10`` (5 ms), Hann window,
       ``center=False`` for strict causality.
    2. ``x.unfold(-1, size, step)`` - group consecutive STFT frames
       into MPF windows of length ``window_length / fft_stride`` = 16
       at the paper defaults, striding by ``stride / fft_stride`` = 4.
       The resulting MPF frame rate is ``fs / stride`` = 50 Hz at the
       paper defaults (derived; not quoted verbatim in the paper).
    3. ``_CrossSpectralDensity`` - per-window Hermitian outer
       product ``X X^H / window``, then element-wise ``|.|**2``.
       Preserves cross-channel relationships in the spectral domain
       while producing a real symmetric ``(channels, channels)`` matrix
       per FFT bin.
    4. ``_FrequencyBandAverager`` - average FFT bins into the
       paper's six bands (0-62.5, 62.5-125, 125-250, 250-375,
       375-687.5, 687.5-1000 Hz), or the released-checkpoint variant
       used as the ``mpf_frequency_bins`` default.
    5. ``_SPDMatrixLog`` - matrix logarithm on each per-band
       symmetric positive-definite matrix (Barachant et al. 2012;
       [pyriemann]_). In the Log-Euclidean framework this maps SPD
       matrices onto the tangent space at the identity, where linear
       operations like the downstream MLP are well defined.

    Paper (handwriting decoder) uses ``window_length = 160`` samples
    (80 ms), ``stride = 40`` samples (20 ms). The wrist decoder uses
    ``window_length = 200`` (100 ms). The input is assumed to be
    already rescaled by ``2.46e-6`` (to unit noise s.d.) and digitally
    high-passed at 40 Hz (4th-order Butterworth) per the paper - these
    preprocessing steps are *not* applied inside this module.

    Parameters
    ----------
    window_length : int
        Total length (in raw samples) of the MPF window. Must be > ``n_fft``.
    stride : int
        Hop between consecutive MPF windows, in raw samples. Must be a
        multiple of ``fft_stride``.
    n_fft : int
        FFT size (and length of the inner STFT window).
    fft_stride : int
        Inner STFT hop, in raw samples. Must be ``<= n_fft`` and
        ``<= stride``.
    fs : float
        Sampling frequency of the input signal in Hz.
    frequency_bins : sequence of (float, float) or None
        Frequency bands to average over. ``None`` returns raw FFT bins.

    Notes
    -----
    Input : ``(batch, channels, time)``, real, sampled at ``fs``.
    Output: ``(batch, num_bands, channels, channels, time')``, real,
    at the MPF frame rate of ``fs / stride``. The exact mapping between
    input length and output ``time'`` is in :meth:`compute_time_downsampling`;
    ``self.left_context = window_length - fft_stride + n_fft - 1`` is the
    number of *input samples* consumed before the first valid MPF frame.

    The module is a fixed signal-processing stage - it registers buffers
    (``stft.window``, ``stft.window_norm``, optional ``band_averager.
    freq_masks``) but contains *no trainable parameters*.
    """

    # Whole-model pickles predating this option use the released featurizer.
    portable_matrix_log = False

    def __init__(
        self,
        window_length: int,
        stride: int,
        n_fft: int,
        fft_stride: int,
        fs: float = 2000.0,
        frequency_bins: Sequence[Sequence[float]] | None = None,
    ) -> None:
        super().__init__()
        if window_length < n_fft:
            raise ValueError("window_length must be greater than n_fft")
        if fft_stride > n_fft:
            raise ValueError("fft_stride must be lower than n_fft")
        if fft_stride > stride:
            raise ValueError("stride must be greater than fft_stride")
        if stride % fft_stride != 0:
            raise ValueError("stride must be a multiple of fft_stride")

        self.window_length = window_length
        self.stride = stride
        self.n_fft = n_fft
        self.fft_stride = fft_stride
        self.fs = fs

        if frequency_bins is not None:
            bands: list[tuple[float, float]] = []
            for band in frequency_bins:
                if len(band) != 2:
                    raise ValueError(
                        "Each frequency bin must contain exactly two values"
                    )
                low, high = float(band[0]), float(band[1])
                if high <= low:
                    raise ValueError("Frequency bin end must be greater than start")
                bands.append((low, high))
            self.frequency_bins: tuple[tuple[float, float], ...] | None = tuple(bands)
        else:
            self.frequency_bins = None

        self.stft = _ChannelwiseSTFT(n_fft=self.n_fft, hop_length=self.fft_stride)
        # Slide over the STFT time axis with :class:`torch.nn.Unfold`
        # (2D ``im2col``, used with ``kernel_h = 1`` so it only slides the
        # last axis). On the STFT output ``(batch, channels, freqs, time)``
        # this yields ``(batch, channels * window, freqs * new_time)``; the
        # ``frame_layout`` rearrange below un-packs it into the
        # ``(batch, new_time, freqs, channels, window)`` shape the CSD
        # module expects.
        mpf_window_size = self.window_length // self.fft_stride
        mpf_window_step = self.stride // self.fft_stride
        n_freqs = self.n_fft // 2 + 1
        self.frame = nn.Unfold(
            kernel_size=(1, mpf_window_size),
            stride=(1, mpf_window_step),
        )
        self.frame_layout = Rearrange(
            "batch (channels window) (freqs new_time) -> "
            "batch new_time freqs channels window",
            window=mpf_window_size,
            freqs=n_freqs,
        )
        self.csd = _CrossSpectralDensity()
        self.band_averager = _FrequencyBandAverager(
            n_fft=self.n_fft,
            fs=self.fs,
            frequency_bins=self.frequency_bins,
        )
        self.spd_log = _SPDMatrixLog()

        # Amount by which output time length is shorter than input time length
        # when considering only the featurizer.
        self.left_context = self.window_length - self.fft_stride + self.n_fft - 1

        # Put MPF time last to match the (batch, freqs, chans, chans, time)
        # layout consumed downstream by the rotation-invariant MLP.
        self.time_last_layout = Rearrange(
            "batch time freqs channels1 channels2 -> "
            "batch freqs channels1 channels2 time"
        )

    @torch.jit.unused
    def _onnx_csd(self, x: torch.Tensor) -> torch.Tensor:
        """Squared cross spectra (batch, frames, frequencies, channels, channels)."""
        if not self.portable_matrix_log:
            warnings.warn(
                "MetaNeuromotorHand raw ONNX inference can diverge for flat, low-gain, "
                "periodic or collinear signals. Set portable_matrix_log=True for "
                "stable raw inference, or run model.featurizer in PyTorch and export "
                "the remaining layers to preserve the released predictions.",
                UserWarning,
                stacklevel=2,
            )
        # Match the Hann normalization used by torchaudio's spectrogram.
        window = self.stft.window.to(x)
        real, imag = real_stft(x, window, self.fft_stride)
        norm = torch.linalg.vector_norm(window)
        # (batch, frames, frequencies, channels, window) for each component.
        real = self.frame_layout(self.frame(real / norm))
        imag = self.frame_layout(self.frame(imag / norm))
        # Squared magnitude of the normalized complex cross-spectral density.
        power = real @ real.mT + imag @ imag.mT
        cross = imag @ real.mT
        window_size = real.size(-1)
        return (power / window_size).square() + (
            (cross - cross.mT) / window_size
        ).square()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        portable = self.portable_matrix_log
        x = spectral_input(inputs, torch.float64) if portable else inputs
        if torch.jit.is_scripting() or not _is_onnx_export(inputs):
            x = self.stft(x)
            x = self.frame(x)
            x = self.frame_layout(x)
            x = self.csd(x)
        else:
            x = self._onnx_csd(spectral_input(x))
        x = self.band_averager(x)
        x = self.spd_log(x, portable)
        # STFT to matrix log ran in spectral_input(inputs) (see _ChannelwiseSTFT).
        return self.time_last_layout(x).to(inputs)

    def compute_time_downsampling(self, input_lengths: torch.Tensor) -> torch.Tensor:
        cospectrum_len = 1 + (input_lengths - self.n_fft) // self.fft_stride
        return (cospectrum_len - self.window_length // self.fft_stride) // (
            self.stride // self.fft_stride
        ) + 1


class _VectorizeSymmetricMatrix(nn.Module):
    """Half-vectorize a symmetric matrix, keeping only adjacent off-diagonals.

    Assumes an input of 6 dimensions whose last two (``num_channels,
    num_channels``) describe a symmetric matrix. Returns the upper-
    triangular values whose row-column distance is at most
    ``num_adjacent_cov`` **in circular / modulo-``num_channels`` sense**,
    so bin ``|i - j| mod num_channels <= num_adjacent_cov`` is kept.
    That circular adjacency assumption encodes the paper's 16-electrode
    armband topology - physically adjacent channels wrap around the
    wrist, so channel 15 is a neighbour of channel 0.

    See Also
    --------
    :func:`spd_learn.functional.sym_to_upper`
        General half-vectorizer for symmetric matrices in
        `SPD Learn <https://spdlearn.org/>`_. Returns the full upper
        triangle and therefore does not carry the paper's circular-
        adjacency masking; for the handwriting decoder we need the
        armband-specific band-truncation that this class applies.
    """

    def __init__(
        self,
        num_channels: int,
        num_adjacent_cov: int | None = None,
    ) -> None:
        super().__init__()
        max_adjacent_cov = num_channels // 2
        if num_adjacent_cov is None:
            num_adjacent_cov = max_adjacent_cov
        if num_adjacent_cov > max_adjacent_cov:
            raise ValueError(
                f"num_adjacent_cov={num_adjacent_cov} must be <= {max_adjacent_cov}"
            )

        triu_row, triu_col = torch.triu_indices(num_channels, num_channels)
        adj_mask = self._get_adjacent_cov_mask(num_channels, num_adjacent_cov)
        keep = adj_mask[triu_row, triu_col] == 1
        row_indices = triu_row[keep]
        col_indices = triu_col[keep]
        flattened_matrix_indices = num_channels * row_indices + col_indices
        self.register_buffer(
            "flattened_matrix_indices",
            flattened_matrix_indices,
            persistent=False,
        )
        self.flatten_matrix = Rearrange(
            "batch time rotation freqs row col -> batch time rotation freqs (row col)"
        )

    @staticmethod
    def _get_adjacent_cov_mask(
        num_channels: int, num_adjacent_diagonals: int
    ) -> torch.Tensor:
        # 1 where |i - j| mod num_channels <= num_adjacent_diagonals (circular adjacency).
        idx = torch.arange(num_channels)
        circular_diff = (idx[:, None] - idx[None, :]) % num_channels
        is_adjacent = (circular_diff <= num_adjacent_diagonals) | (
            circular_diff >= num_channels - num_adjacent_diagonals
        )
        return is_adjacent.to(torch.float32)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = self.flatten_matrix(inputs)
        indices = self.flattened_matrix_indices
        return torch.index_select(inputs, dim=-1, index=indices)


class _RotationInvariantMPFMLP(nn.Module):
    """Rotation-invariant projection of MPF features.

    Rotates the MPF cross-channel matrix by ``offsets`` along the (circular)
    channel dimension, vectorizes each rotation, passes each through the same
    MLP, then averages the projections.

    Assumes **circular channel adjacency** (as in a 16-electrode EMG armband).
    This is not meaningful for arbitrary EEG montages.
    """

    def __init__(
        self,
        num_channels: int,
        num_freqs: int,
        hidden_dims: Sequence[int],
        offsets: Sequence[int] = (-1, 0, 1),
        num_adjacent_cov: int = 3,
        activation: type[nn.Module] = nn.LeakyReLU,
    ) -> None:
        super().__init__()
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must be non-empty")
        self.offsets = list(offsets)
        self.activation = activation()
        # Roll both channel axes by each offset, half-vectorize and flatten
        # (freqs, covariance) as one gather: entry (row, col) of rotation
        # ``offset`` reads entry ((row - offset) % C, (col - offset) % C).
        kept = _VectorizeSymmetricMatrix(
            num_channels=num_channels,
            num_adjacent_cov=num_adjacent_cov,
        ).flattened_matrix_indices
        rows, cols = kept // num_channels, kept % num_channels
        self.register_buffer(
            "rotation_index",
            torch.cat(
                [
                    freq * num_channels**2
                    + (rows - offset) % num_channels * num_channels
                    + (cols - offset) % num_channels
                    for offset in self.offsets
                    for freq in range(num_freqs)
                ]
            ),
            persistent=False,
        )
        self.features_to_time_last = Rearrange(
            "batch time features -> batch features time"
        )
        self.fully_connected_layers = nn.ModuleList()
        dim = num_freqs * min(
            num_channels * (num_adjacent_cov + 1),
            num_channels * (num_channels + 1) // 2,
        )
        for hidden_dim in hidden_dims:
            self.fully_connected_layers.append(nn.Linear(dim, hidden_dim))
            dim = hidden_dim

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # (batch, freqs, c1, c2, time) -> (batch, time, rotation, features)
        x = inputs.permute(0, 4, 1, 2, 3).flatten(2)
        x = x.index_select(-1, self.rotation_index)
        x = x.unflatten(-1, (len(self.offsets), -1))
        for layer in self.fully_connected_layers:
            x = self.activation(layer(x))
        x = x.mean(dim=2)  # average over the rotations
        return self.features_to_time_last(x)


class _MaskAug(nn.Module):
    """SpecAugment on MPF features (time / frequency masking, train-only).

    For each coord in ``dims`` (ordered among ``{"C", "F", "T"}``), draw a
    uniform ``n_masks`` in ``[0, max_num_masks[d]]`` and apply that many
    masks, each of a length drawn from ``[0, max_mask_lengths[d]]`` and
    placed at a uniform random start. A single mask is broadcast across
    every axis listed in ``axes_by_coord[coord]``, so for coord ``"C"``
    (axes ``(2, 3)`` by default) the same bin is blanked on both the row
    and column channel axes of the cross-channel covariance.

    Parameters
    ----------
    max_num_masks : sequence of int
        Max number of masks per dim (order matches ``dims``).
    max_mask_lengths : sequence of int
        Max length of each mask per dim (order matches ``dims``).
    dims : str
        Ordered coordinates to mask.
    axes_by_coord : dict[str, tuple[int, ...]] or None
        Mapping of supported dims to tensor axes.
    mask_value : float
        Filler value for masked positions.
    """

    def __init__(
        self,
        max_num_masks: Sequence[int],
        max_mask_lengths: Sequence[int],
        dims: str = "TF",
        axes_by_coord: dict[str, tuple[int, ...]] | None = None,
        mask_value: float = 0.0,
    ) -> None:
        super().__init__()
        if len(max_num_masks) != len(dims):
            raise ValueError("max_num_masks length must match dims length")
        if len(max_mask_lengths) != len(dims):
            raise ValueError("max_mask_lengths length must match dims length")
        if axes_by_coord is None:
            axes_by_coord = {"N": (0,), "F": (1,), "C": (2, 3), "T": (4,)}

        # Pre-resolve the mask schedule, in canonical "CFT" order, so forward
        # is a plain nested loop with no dict lookups or class indirection.
        plans: list[tuple[int, int, list[int]]] = []
        for dim in "CFT":
            if dim not in dims or dim not in axes_by_coord:
                continue
            for axis in axes_by_coord[dim]:
                if axis <= 0:
                    raise ValueError("Cannot mask batch dim")
            idx = dims.index(dim)
            plans.append(
                (
                    int(max_num_masks[idx]),
                    int(max_mask_lengths[idx]),
                    list(axes_by_coord[dim]),  # one list type for TorchScript
                )
            )
        self._plans = plans
        self.mask_value = mask_value

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return inputs
        x = inputs
        batch = x.size(0)
        for max_num_masks, max_mask_length, axes in self._plans:
            n_masks = int(torch.randint(max_num_masks + 1, size=()).item())
            for _ in range(n_masks):
                data_length = x.size(axes[0])
                # Inclusive upper bound so ``max_mask_length`` is reachable
                # (a float sample + ``.long()`` makes the bound exclusive and
                # always zero when ``max_mask_length == 1``).
                effective_max = min(max_mask_length, data_length)
                mask_length = torch.randint(
                    0,
                    effective_max + 1,
                    (batch,),
                    device=x.device,
                    dtype=torch.long,
                )
                # Per-sample start ~ Uniform{0, ..., data_length - mask_length}.
                # Drawn in float32 to keep integer precision under fp16/bf16
                # training and cast back to long for indexing.
                start_range = (data_length - mask_length).to(torch.float32)
                mask_start = (
                    torch.rand((batch,), device=x.device, dtype=torch.float32)
                    * start_range
                ).to(torch.long)
                mask_end = mask_start + mask_length
                for _ in range(x.ndim - 1):
                    mask_start = mask_start.unsqueeze(-1)
                    mask_end = mask_end.unsqueeze(-1)
                idx = torch.arange(0, data_length, device=x.device, dtype=torch.long)
                mask_idx = (idx >= mask_start) & (idx < mask_end)
                for axis in axes:
                    if x.size(axis) != data_length:
                        raise ValueError("All axes to mask must have the same length")
                    x = x.transpose(axis, -1)
                    x = x.masked_fill(mask_idx, self.mask_value)
                    x = x.transpose(-1, axis)
        return x


class _Window(nn.Module):
    """Causal sliding-window extraction for ``(batch, time, ...)`` tensors.

    Core utility used by the conformer's windowed causal attention
    (``_MultiHeadAttention``) and by the frame-stacking step before
    the conformer encoder (``_build_handwriting_encoder``). Given a time
    series and a ``kernel_size`` receptive field, the module slices the
    input into overlapping windows at a ``stride`` hop, optionally with
    dilation inside each window. Output windows are strictly causal:
    window ``t`` ends at input time ``t``, never looking ahead.

    Behaviour along the time axis:

    1. Left-padding of ``state_size = receptive_field - stride`` zeros is
       prepended so that the first output window is well-defined. The
       amount of padding is independent of ``lpad`` (see below).
    2. ``inputs.unfold(dim=1, size=receptive_field, step=stride)`` groups
       consecutive samples into a new last axis.
    3. ``windows[..., :: dilation]`` keeps every ``dilation``-th sample
       inside each window, leaving ``kernel_size`` effective samples per
       window regardless of ``dilation``.

    The combination of ``kernel_size``, ``stride`` and ``dilation``
    determines the effective receptive field:
    ``receptive_field = 1 + dilation * (kernel_size - 1)``.

    Parameters
    ----------
    kernel_size : int
        Number of samples kept inside each output window (after
        ``dilation`` subsampling).
    stride : int, default 1
        Hop between consecutive output windows, in input samples. Must
        be ``<= receptive_field``.
    dilation : int, default 1
        Spacing between samples kept inside each window. ``1`` is
        contiguous; larger values skip input samples.
    lpad : int or {"none", "steady", "full"}, default 0
        Number of leading output frames whose zero-padded left context
        should be treated as valid (i.e., used as a steady-state stand-in
        for real history). Does **not** affect this module's ``forward``
        computation - padding is always ``state_size`` zeros on the
        left. ``lpad`` only shifts :attr:`extra_left_context`, which is
        read by ``_Residual`` / ``_SlicedSequential`` when
        slicing skip connections.

        String aliases resolve to integers:

        - ``"none"`` / ``0``  -> ``lpad = 0``; drop every warmed-up
          frame before aligning skip connections (largest
          ``extra_left_context``).
        - ``"steady"``        -> ``lpad = state_size``; keep the
          steady-state frames (typical for unit-stride attention).
        - ``"full"``          -> ``lpad = receptive_field - 1``; trust
          every output frame, ``extra_left_context == 0``.

    Attributes
    ----------
    receptive_field : int
        ``1 + dilation * (kernel_size - 1)``.
    extra_left_context : int
        ``receptive_field - 1 - lpad``. Number of leading output frames
        to drop before the skip connection aligns with the child output.
        Consumed by ``_Residual`` / ``_SlicedSequential``.

    Notes
    -----
    Input  : ``(batch, time, ...)``.
    Output : ``(batch, time_out, ..., kernel_size)`` where
    ``time_out = ceildiv(time + state_size - receptive_field + 1, stride)``.
    """

    def __init__(
        self,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        lpad: _LPadType = 0,
    ) -> None:
        super().__init__()
        self.receptive_field = 1 + dilation * (kernel_size - 1)
        self.stride = stride
        self.state_size = self.receptive_field - self.stride
        if self.receptive_field < self.stride:
            raise ValueError(
                f"receptive_field={self.receptive_field} < stride={self.stride} "
                "is not supported"
            )
        if isinstance(lpad, int):
            self.lpad: int = lpad
        else:
            if lpad not in {"none", "steady", "full"}:
                raise ValueError(f"Invalid lpad={lpad!r}")
            self.lpad = {
                "none": 0,
                "steady": self.state_size,
                "full": self.receptive_field - 1,
            }[lpad]
        if self.lpad >= self.receptive_field:
            raise ValueError(
                f"lpad={self.lpad} should be < receptive_field={self.receptive_field}"
            )
        self.extra_left_context = self.receptive_field - 1 - self.lpad
        self.dilation = dilation
        self.kernel_size = kernel_size

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Pad, unfold the time axis, then keep every dilation-th sample in
        # each window. ``_Window`` already owns the causal-padding logic and
        # the lpad-mode branching, so the unfold and dilation slice stay
        # inline here rather than being factored into separate modules.
        if self.state_size > 0:
            inputs = F.pad(inputs, (0, 0, self.state_size, 0), "constant", 0.0)
        windows = inputs.unfold(
            dimension=1, size=self.receptive_field, step=self.stride
        )
        return windows[..., :: self.dilation]


class _Residual(nn.Module):
    """Residual wrapper that slices the skip connection to match child output."""

    def __init__(
        self, child: nn.Module, dropout: float = 0.0, weight: float = 1.0
    ) -> None:
        super().__init__()
        self.child = child
        self.extra_left_context = int(getattr(child, "extra_left_context"))
        self.stride = int(getattr(child, "stride"))
        self.dropout = nn.Dropout(dropout)
        self.weight = weight

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs[:, self.extra_left_context :: self.stride]
        x = self.child(inputs)
        x = x + self.weight * self.dropout(residual)
        return x


class _SlicedSequential(nn.Sequential):
    """``nn.Sequential`` that tracks cumulative ``extra_left_context`` and ``stride``.

    Used to compute the time downsampling factor of the full conformer encoder
    without running a dummy forward.
    """

    def __init__(self, *modules) -> None:
        super().__init__(*modules)
        self.extra_left_context, self.stride = self._get_extra_left_context_and_stride(
            list(self)
        )

    @staticmethod
    def _get_extra_left_context_and_stride(seq) -> tuple[int, int]:
        left, stride = 0, 1
        for mod in seq:
            if hasattr(mod, "extra_left_context") and hasattr(mod, "stride"):
                left += int(getattr(mod, "extra_left_context")) * stride
                stride *= int(getattr(mod, "stride"))
        return left, stride


class _MultiHeadAttention(nn.Module):
    """Causal multi-head attention over a sliding window.

    Causality is enforced by windowing: the attention at step ``t`` sees the
    previous ``window_size`` samples only (via the zero left-pad plus a
    triangular attention mask).
    """

    def __init__(
        self,
        input_dim: int,
        num_heads: int,
        window_size: int,
        stride: int = 1,
        lpad: _LPadType = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.op = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_window = _Window(
            kernel_size=window_size,
            stride=stride,
            lpad=lpad,
        )
        self.lpad = self.attention_window.lpad
        if self.lpad > 0 and stride > 1:
            raise NotImplementedError(
                "MultiHeadAttention only supports unit stride when lpad > 0"
            )
        self.extra_left_context = self.attention_window.extra_left_context
        self.stride = self.attention_window.stride
        self._init_and_register_attn_mask()

        # Static reshapes used by _windows / _attn_params / forward.
        self.flatten_trailing = Rearrange("batch time ... -> batch time (...)")
        self.window_last_to_first = Rearrange(
            "batch time channels window -> batch time window channels"
        )
        self.merge_batch_time = Rearrange(
            "batch time window channels -> (batch time) window channels"
        )
        self.transpose_and_back = Rearrange(
            "batch_time (window channels) -> batch_time window channels",
            window=self.window_size,
            channels=self.input_dim,
        )
        self.flatten_window_channels = Rearrange(
            "batch_time window channels -> batch_time (channels window)"
        )
        self.add_query_axis = Rearrange("batch_time channels -> batch_time 1 channels")
        self.add_mask_axis = Rearrange(
            "batch_time_heads window -> batch_time_heads 1 window"
        )

    def _init_and_register_attn_mask(self) -> None:
        # 1s indicate positions that are masked out (PyTorch MHA convention
        # is 0 to attend). The mask is anti-diagonal-triangular so that
        # causal histories are preserved in each window.
        attn_mask = torch.ones(self.window_size, self.window_size, dtype=torch.bool)
        attn_mask = attn_mask.triu(diagonal=1).flip(dims=[1])
        self.register_buffer("attn_mask", attn_mask)

    def _get_attn_mask(self) -> torch.Tensor:
        return self.attn_mask

    def _windows(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = self.flatten_trailing(inputs)
        if inputs.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected flattened input dim {self.input_dim}, got {inputs.shape[-1]}"
            )
        return self.window_last_to_first(self.attention_window(inputs))

    def _attn_params(self, windows: torch.Tensor):
        windows = self.merge_batch_time(windows)
        query = windows[:, -1]
        # Reorder (window, channels) then split back the same way the
        # upstream transpose(...).reshape(...) does, so key/value indexing
        # matches the pretrained checkpoints exactly.
        kv = self.transpose_and_back(self.flatten_window_channels(windows))
        return query, kv, kv

    def _attn_mask_op(
        self,
        windows: torch.Tensor,
        t_start: int,
        t_end: int,
    ) -> torch.Tensor:
        T_out = windows.shape[1]
        attn_mask = self._get_attn_mask()
        attn_mask_warmup = attn_mask[
            max(t_start, self.extra_left_context) : min(
                t_end, self.window_size - 1
            ) : self.stride
        ]
        T_out_warmup = len(attn_mask_warmup)
        T_out_steady = T_out - T_out_warmup
        if T_out_steady < 0:
            raise ValueError("Inconsistent attention mask length")
        attn_mask_steady = attn_mask[-1:, :].expand(T_out_steady, -1)
        return torch.cat([attn_mask_warmup, attn_mask_steady], dim=0)

    def _full_attn_mask(
        self,
        windows: torch.Tensor,
        t_start: int,
        t_end: int,
    ) -> torch.Tensor:
        batch_size, output_time = windows.shape[:2]
        attn_mask = self._attn_mask_op(windows, t_start, t_end)
        # (time, window) -> (batch * time * heads, window)
        return (
            attn_mask[None, :, None]
            .expand(batch_size, -1, self.op.num_heads, -1)
            .reshape(-1, attn_mask.shape[-1])
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        windows = self._windows(inputs)
        query, key, value = self._attn_params(windows)
        batch_size, input_time = inputs.shape[:2]
        attn_mask = self._full_attn_mask(windows, 0, input_time)
        output, _ = self.op(
            query=self.add_query_axis(query),
            key=key,
            value=value,
            attn_mask=self.add_mask_axis(attn_mask),
            need_weights=False,
        )
        # Un-merge (batch * time) back to (batch, time) while keeping the
        # singleton query axis the downstream conformer block expects.
        return output.unflatten(0, (batch_size, -1))


class _Conv1d(nn.Module):
    """1D convolution for ``(batch, time, channels)`` tensors.

    Used inside the conformer's convolution block
    (``_conformer_encoder_block``) as the depthwise temporal conv.
    The rest of the conformer block operates in time-major (``NTC``)
    layout - matrix multiplies, LayerNorm, GLU - whereas PyTorch's
    :class:`torch.nn.Conv1d` expects channel-first (``NCT``). Rather
    than interleave ad-hoc permutes, this wrapper sandwiches a plain
    ``nn.Conv1d`` between two :class:`einops.layers.torch.Rearrange`
    layers so the block stays uniformly ``NTC``.

    It also exposes the two attributes ``_SlicedSequential``
    consumes, so residual skips (``_Residual``) slice correctly
    when the conv stride is ``>1``:

    - ``stride``             : forwarded from :class:`torch.nn.Conv1d`.
    - ``extra_left_context`` : ``receptive_field - 1 = dilation *
      (kernel_size - 1)``, the number of input samples the conv
      consumes before producing its first valid output sample.

    Parameters
    ----------
    in_channels, out_channels : int
        Channel counts of the inner :class:`torch.nn.Conv1d`.
    kernel_size, stride, dilation, bias, groups
        Forwarded to :class:`torch.nn.Conv1d`. Handwriting conformer
        uses ``kernel_size=8`` and ``groups=in_channels`` (depthwise).

    Notes
    -----
    Input  : ``(batch, time, channels)``.
    Output : ``(batch, time_out, out_channels)`` where ``time_out``
    is the same as :class:`torch.nn.Conv1d` would produce on the
    permuted tensor (``time - receptive_field + 1`` if ``stride=1``,
    strided-downsampled otherwise).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.to_channels_first = Rearrange("batch time channels -> batch channels time")
        self.to_time_first = Rearrange("batch channels time -> batch time channels")
        self.receptive_field = 1 + dilation * (kernel_size - 1)
        self.state_size = self.receptive_field - stride
        self.stride = stride
        self.extra_left_context = self.receptive_field - 1
        self.net = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            bias=bias,
            groups=groups,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.to_time_first(self.net(self.to_channels_first(inputs)))


def _conformer_encoder_block(
    input_dim: int,
    ffn_dim: int,
    kernel_size: int,
    stride: int,
    num_heads: int,
    attn_window_size: int,
    attn_lpad: _LPadType = "steady",
    drop_prob: float = 0.0,
    activation: type[nn.Module] = nn.SiLU,
) -> nn.Module:
    """Single conformer encoder block: FF -> MHA -> Conv -> FF -> LayerNorm."""
    ff_block1 = _Residual(
        _SlicedSequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, ffn_dim),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(ffn_dim, input_dim),
            nn.Dropout(drop_prob),
        ),
        weight=0.5,
    )
    ff_block2 = _Residual(
        _SlicedSequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, ffn_dim),
            activation(),
            nn.Dropout(drop_prob),
            nn.Linear(ffn_dim, input_dim),
            nn.Dropout(drop_prob),
        ),
        weight=0.5,
    )

    if attn_window_size > 0:
        attn_block: nn.Module = _Residual(
            _SlicedSequential(
                nn.LayerNorm(input_dim),
                Rearrange("batch time channels -> batch time 1 channels"),
                _MultiHeadAttention(
                    input_dim=input_dim,
                    num_heads=num_heads,
                    window_size=attn_window_size,
                    stride=1,
                    lpad=attn_lpad,
                    dropout=drop_prob,
                ),
                Rearrange("batch time 1 channels -> batch time channels"),
                nn.Dropout(drop_prob),
            )
        )
    else:
        attn_block = nn.Identity()

    if kernel_size > 0:
        conv_block: nn.Module = _Residual(
            _SlicedSequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, 2 * input_dim),
                nn.GLU(dim=-1),
                _Conv1d(
                    in_channels=input_dim,
                    out_channels=input_dim,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=input_dim,
                ),
                nn.LayerNorm(input_dim),
                activation(),
                nn.Linear(input_dim, input_dim),
                nn.Dropout(drop_prob),
            )
        )
    else:
        conv_block = nn.Identity()

    return _SlicedSequential(
        OrderedDict(
            {
                "ff_block1": ff_block1,
                "attn_block": attn_block,
                "conv_block": conv_block,
                "ff_block2": ff_block2,
                "layer_norm": nn.LayerNorm(input_dim),
            }
        )
    )


def _conformer_encoder(
    input_dim: int,
    ffn_dim: int,
    kernel_size,
    stride,
    num_heads: int,
    attn_window_size,
    num_layers: int,
    attn_lpad="steady",
    drop_prob: float = 0.0,
    activation: type[nn.Module] = nn.SiLU,
) -> _SlicedSequential:
    def _broadcast(val, name: str):
        if isinstance(val, (list, tuple)):
            out = list(val)
            if len(out) != num_layers:
                raise ValueError(f"{name} length {len(out)} != num_layers {num_layers}")
            return out
        return [val] * num_layers

    kernel_size = _broadcast(kernel_size, "kernel_size")
    attn_window_size = _broadcast(attn_window_size, "attn_window_size")
    attn_lpad = _broadcast(attn_lpad, "attn_lpad")

    # ``stride`` has a different rule: a scalar applies only to the last
    # block so the whole encoder downsamples by that factor once.
    if isinstance(stride, (list, tuple)):
        stride = list(stride)
        if len(stride) != num_layers:
            raise ValueError("stride length must match num_layers")
    else:
        stride = [1] * (num_layers - 1) + [stride]

    seq = [
        _conformer_encoder_block(
            input_dim=input_dim,
            ffn_dim=ffn_dim,
            kernel_size=kernel_size[i],
            stride=stride[i],
            num_heads=num_heads,
            attn_window_size=attn_window_size[i],
            attn_lpad=attn_lpad[i],
            drop_prob=drop_prob,
            activation=activation,
        )
        for i in range(num_layers)
    ]
    return _SlicedSequential(*seq)


def _build_handwriting_encoder(
    in_dim: int,
    input_dim: int,
    ffn_dim: int,
    kernel_size,
    stride,
    num_heads: int,
    attn_window_size,
    num_layers: int,
    drop_prob: float,
    time_reduction_stride: int,
    activation: type[nn.Module],
) -> _SlicedSequential:
    """Build the encoder stack up to (but not including) the final readout.

    The final classification layer and optional log-softmax live on the outer
    :class:`MetaNeuromotorHand` so that ``reset_head`` and the
    ``final_layer`` introspection convention of braindecode work uniformly.
    """
    seq: list[nn.Module] = []
    dim = in_dim
    if time_reduction_stride > 1:
        # Frame-stack: (B, T, C) -> (B, T', C * stride) via a lpad="none"
        # causal window, then a pointwise Linear back to `input_dim`.
        seq.extend(
            [
                _SlicedSequential(
                    _Window(
                        kernel_size=time_reduction_stride,
                        stride=time_reduction_stride,
                        lpad="none",
                    ),
                    Rearrange(
                        "batch time channels stride -> batch time (stride channels)"
                    ),
                ),
                nn.Linear(dim * time_reduction_stride, input_dim),
            ]
        )
        dim = input_dim
    if dim != input_dim:
        seq.append(nn.Linear(dim, input_dim))

    seq.append(
        _conformer_encoder(
            input_dim=input_dim,
            ffn_dim=ffn_dim,
            kernel_size=kernel_size,
            stride=stride,
            num_heads=num_heads,
            attn_window_size=attn_window_size,
            num_layers=num_layers,
            attn_lpad="steady",
            drop_prob=drop_prob,
            activation=activation,
        )
    )
    return _SlicedSequential(*seq)
