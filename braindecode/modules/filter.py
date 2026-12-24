# Authors: Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD-3

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import Optional

import torch
from mne.filter import _check_coefficients, create_filter
from mne.utils import warn
from torch import Tensor, from_numpy, nn
from torch.fft import fftfreq

from braindecode.functional import _real_dft, spectral_input
from braindecode.functional._lfilter import filtfilt, lfilter
from braindecode.functional.functions import _is_onnx_export, _next_fast_len


class FilterBankLayer(nn.Module):
    """Apply multiple band-pass filters to generate multiview signal representation.

    This layer constructs a bank of signals filtered in specific bands for each channel.
    It uses MNE's `create_filter` function to create the band-specific filters and
    applies them to multi-channel time-series data. Each filter in the bank corresponds to a
    specific frequency band and is applied to all channels of the input data. The filtering is
    performed using FFT-based convolution if the method is FIR (one FFT of the input for all
    bands), and ``torchaudio.functional`` if the method is IIR.

    The default configuration creates 9 non-overlapping frequency bands with a 4 Hz bandwidth,
    spanning from 4 Hz to 40 Hz (i.e., 4-8 Hz, 8-12 Hz, ..., 36-40 Hz). This setup is based on the
    reference: *FBCNet: A Multi-view Convolutional Neural Network for Brain-Computer Interface*.

    Parameters
    ----------
    n_chans : int
        Number of channels in the input signal.
    sfreq : int
        Sampling frequency of the input signal in Hz.
    band_filters : Optional[list[tuple[float, float]]] or int, default=None
        List of frequency bands as (low_freq, high_freq) tuples. Each tuple defines
        the frequency range for one filter in the bank. If not provided, defaults
        to 9 non-overlapping bands with 4 Hz bandwidths spanning from 4 to 40 Hz.
    method : str, default='fir'
        ``'fir'`` will use FIR filtering, ``'iir'`` will use IIR filtering.
        For more details, please check the `MNE Preprocessing Tutorial <https://mne.tools/stable/auto_tutorials/preprocessing/25_background_filtering.html>`_.
    filter_length : str | int
        Length of the FIR filter to use (if applicable):

        * **'auto' (default)**: The filter length is chosen based
          on the size of the transition regions (6.6 times the reciprocal
          of the shortest transition band for fir_window='hamming'
          and fir_design="firwin2", and half that for "firwin").
        * **str**: A human-readable time in
          units of "s" or "ms" (e.g., "10s" or "5500ms") will be
          converted to that number of samples if ``phase="zero"``, or
          the shortest power-of-two length at least that duration for
          ``phase="zero-double"``.
        * **int**: Specified length in samples. For fir_design="firwin",
          this should not be used.
    l_trans_bandwidth : Union[str, float, int], default='auto'
        Width of the transition band at the low cut-off frequency in Hz
        (high pass or cutoff 1 in bandpass). Can be "auto"
        (default) to use a multiple of ``l_freq``::

            min(max(l_freq * 0.25, 2), l_freq)

        Only used for ``method='fir'``.
    h_trans_bandwidth : Union[str, float, int], default='auto'
        Width of the transition band at the high cut-off frequency in Hz
        (low pass or cutoff 2 in bandpass). Can be "auto"
        (default in 0.14) to use a multiple of ``h_freq``::

            min(max(h_freq * 0.25, 2.), info['sfreq'] / 2. - h_freq)

        Only used for ``method='fir'``.
    phase : str, default='zero'
        Phase of the filter.
        When ``method='fir'``, the FIR filters are constructed and applied with
        the following behaviors:

        ``"zero"`` (default)
            The delay of this filter is compensated for, making it non-causal.
        ``"minimum"``
            A minimum-phase filter will be constructed by decomposing the zero-phase filter
            into a minimum-phase and all-pass systems, and then retaining only the
            minimum-phase system (of the same length as the original zero-phase filter)
            via :func:`scipy.signal.minimum_phase`. The filter is applied once in
            the forward direction, without delay compensation, making it causal.
        ``"zero-double"``
            *This is a legacy option for compatibility with MNE <= 0.13.*
            The filter is applied twice, once forward, and once backward
            (also making it non-causal).
        ``"forward"`` or ``"causal"``
            The symmetric FIR coefficients are applied once in the forward
            (causal) direction using :func:`~scipy.signal.lfilter` semantics.
        ``"minimum-half"``
            *This is a legacy option for compatibility with MNE <= 1.6.*
            A minimum-phase filter will be reconstructed from the zero-phase filter with
            half the length of the original filter. Like ``"minimum"``, it is
            applied without delay compensation, making it causal.

        When ``method='iir'``, ``phase='zero'`` (default) or equivalently
        ``'zero-double'`` constructs and applies IIR filter twice, once forward,
        and once backward (making it non-causal) using
        :func:`~scipy.signal.filtfilt`; ``phase='forward'`` or ``'causal'`` will
        apply the filter once in the forward (causal) direction using
        :func:`~scipy.signal.lfilter`.

           The behavior for ``phase="minimum"`` was fixed to use a filter of the requested
           length and improved suppression.
    iir_params : Optional[dict], default=None
        Dictionary of parameters to use for IIR filtering.
        If ``iir_params=None`` and ``method="iir"``, 4th order Butterworth will be used.
        For more information, see :func:`mne.filter.construct_iir_filter`.
    fir_window : str, default='hamming'
        The window to use in FIR design, can be "hamming" (default),
        "hann" (default in 0.13), or "blackman".
    fir_design : str, default='firwin'
        Can be "firwin" (default) to use :func:`scipy.signal.firwin`,
        or "firwin2" to use :func:`scipy.signal.firwin2`. "firwin" uses
        a time-domain design technique that generally gives improved
        attenuation using fewer samples than "firwin2".
    verbose: bool | str | int | None, default=True
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the func:`mne.verbose` for details.
        Should only be passed as a keyword argument.

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import FilterBankLayer
    >>> module = FilterBankLayer(
    ...     n_chans=2,
    ...     sfreq=128,
    ...     band_filters=[(4.0, 8.0), (8.0, 12.0)],
    ...     method="fir",
    ...     verbose=False,
    ... )
    >>> inputs = torch.randn(2, 2, 256)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([2, 2, 2, 256])
    """

    __constants__ = ["method_iir"]

    def __init__(
        self,
        n_chans: int,
        sfreq: float,
        band_filters: Optional[list[tuple[float, float]] | int] = None,
        method: str = "fir",
        filter_length: str | float | int = "auto",
        l_trans_bandwidth: str | float | int = "auto",
        h_trans_bandwidth: str | float | int = "auto",
        phase: str = "zero",
        iir_params: Optional[dict] = None,
        fir_window: str = "hamming",
        fir_design: str = "firwin",
        verbose: bool = True,
    ) -> None:
        super(FilterBankLayer, self).__init__()

        # The first step here is to check the band_filters
        # We accept as None values.
        if band_filters is None:
            """
            the filter bank is constructed using 9 filters with non-overlapping
            frequency bands, each of 4Hz bandwidth, spanning from 4 to 40 Hz
            (4-8, 8-12, …, 36-40 Hz)

            Based on the reference: FBCNet: A Multi-view Convolutional Neural
            Network for Brain-Computer Interface
            """
            band_filters = [(low, low + 4) for low in range(4, 36 + 1, 4)]
        # We accept as int.
        if isinstance(band_filters, int):
            warn(
                "Creating the filter banks equally divided in the "
                "interval 4Hz to 40Hz with almost equal bandwidths. "
                "If you want a specific interval, "
                "please specify 'band_filters' as a list of tuples.",
                UserWarning,
            )
            start = 4.0
            end = 40.0

            total_band_width = end - start  # 4 Hz to 40 Hz

            band_width_calculated = total_band_width / band_filters
            band_filters = [
                (
                    float(start + i * band_width_calculated),
                    float(start + (i + 1) * band_width_calculated),
                )
                for i in range(band_filters)
            ]

        if not isinstance(band_filters, list):
            raise ValueError(
                "`band_filters` should be a list of tuples if you want to "
                "use them this way."
            )
        else:
            if any(len(bands) != 2 for bands in band_filters):
                raise ValueError(
                    "The band_filters items should be splitable in 2 values."
                )

        self.band_filters = band_filters
        self.n_bands = len(band_filters)
        self.phase = phase
        self.method = method
        self.n_chans = n_chans

        self.method_iir = self.method == "iir"
        self.forward_filter = phase in ("forward", "causal")
        # A minimum-phase FIR has its energy in the first taps and is causal:
        # like :func:`mne.filter.filter_data`, apply it without the half-length
        # delay compensation that only suits the symmetric zero-phase designs.
        self.fir_delay_compensated = phase not in ("minimum", "minimum-half")

        # Prepare ParameterLists
        self.fir_list = nn.ParameterList()
        self.fir_a_list = nn.ParameterList()
        # The IIR design stays float64: model.half() or .float() would round poles
        # that sit near the unit circle. Plain tensors are left alone by casts and
        # moved next to the signal in _apply_iir.
        self.b_list: list[Tensor] = []
        self.a_list: list[Tensor] = []

        if self.method_iir:
            if iir_params is None:
                iir_params = dict(output="ba")
            else:
                # MNE defaults to "sos"; the copy keeps the caller's dict unchanged.
                iir_params = {"output": "ba", **iir_params}
                if iir_params["output"] == "sos":
                    warn(
                        "It is not possible to use second-order section filtering with Torch. Changing to filter ba",
                        UserWarning,
                    )
                    iir_params["output"] = "ba"

        filter_phase = phase
        if phase == "causal" and self.method_iir:
            filter_phase = "forward"
        elif phase in ("forward", "causal") and not self.method_iir:
            # MNE designs symmetric FIR coefficients with phase="zero"; the
            # one-pass causal application is handled in forward().
            filter_phase = "zero"

        for l_freq, h_freq in band_filters:
            filt = create_filter(
                data=None,
                sfreq=sfreq,
                l_freq=float(l_freq),
                h_freq=float(h_freq),
                filter_length=filter_length,
                l_trans_bandwidth=l_trans_bandwidth,
                h_trans_bandwidth=h_trans_bandwidth,
                method=self.method,
                iir_params=iir_params,
                phase=filter_phase,
                fir_window=fir_window,
                fir_design=fir_design,
                verbose=verbose,
            )
            if not self.method_iir:
                # FIR filter
                filt = from_numpy(filt).float()
                self.fir_list.append(nn.Parameter(filt, requires_grad=False))
                fir_a = torch.nn.functional.pad(
                    torch.ones(1, dtype=filt.dtype), (0, filt.shape[0] - 1)
                )
                self.fir_a_list.append(nn.Parameter(fir_a, requires_grad=False))
            else:
                a_coeffs = filt["a"]
                b_coeffs = filt["b"]

                _check_coefficients((b_coeffs, a_coeffs))

                # On the CPU under any default device (meta, MPS), since to_empty()
                # and load_state_dict() do not restore plain tensors.
                b = torch.tensor(b_coeffs, dtype=torch.float64, device="cpu")
                a = torch.tensor(a_coeffs, dtype=torch.float64, device="cpu")
                self.b_list.append(b)
                self.a_list.append(a)

    def __setstate__(self, state: dict) -> None:
        # v2.0.0 pickles predate fir_delay_compensated (#1686).
        state.setdefault(
            "fir_delay_compensated", state["phase"] not in ("minimum", "minimum-half")
        )
        super().__setstate__(state)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # v2.0.0 saved the IIR design as float64 parameters. It is rebuilt from
        # the constructor arguments, so a checkpoint's copy is dropped.
        for key in list(state_dict):
            if key.startswith((f"{prefix}b_list.", f"{prefix}a_list.")):
                del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the filter bank to the input signal.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, n_chans, time_points).

        Returns
        -------
        torch.Tensor
            Filtered output tensor of shape (batch_size, n_bands, n_chans, filtered_time_points).
        """
        if not torch.jit.is_scripting():
            if _is_onnx_export(x):
                if self.method_iir:
                    return self._apply_iir_bank_scan(x)
                return self._apply_fir_bank_direct(x)

        outs = []
        if self.method_iir:
            for b, a in zip(self.b_list, self.a_list):
                # Pass numerator and denominator directly
                outs.append(
                    self._apply_iir(
                        x=x,
                        b_coeffs=b,
                        a_coeffs=a,
                        forward_filter=self.forward_filter,
                    )
                )
        elif not self.forward_filter:
            return self._apply_fir_bank(x)
        else:
            for fir, fir_a in zip(self.fir_list, self.fir_a_list):
                # Pass FIR filter directly
                outs.append(
                    self._apply_fir(
                        x=x,
                        filt=fir,
                        a_coeffs=fir_a,
                    )
                )

        return torch.cat(outs, dim=1)

    def _fir_delay(self, fir: Tensor) -> int:
        """Samples by which the output of ``fir`` is advanced to undo its delay."""
        if self.fir_delay_compensated and not self.forward_filter:
            return (fir.shape[-1] - 1) // 2
        return 0

    def _apply_fir_bank(self, x: Tensor) -> Tensor:
        """Every band's FIR convolution with one FFT of ``x``.

        Zero-phase filters give ``fftconvolve(x, filt, mode="same")``.

        Each filter is shifted (zeros on the left) so that its own "same"
        window starts where the longest filter's does; the FFT length is the
        5-smooth ``n >= n_times + filter_length - 1`` (a linear convolution, not
        a circular one). Equal to the per-band convolution up to float rounding.
        HPU inputs take one direct convolution on the device instead.
        Minimum-phase filters are not delay-compensated: each band is the first
        ``n_times`` samples of ``fftconvolve(x, filt, mode="full")``.

        Returns
        -------
        Tensor
            Filtered tensor of shape (batch_size, n_bands, n_chans, n_times).
        """
        if _real_dft.needs_real_dft(x):
            return self._apply_fir_bank_direct(x)
        x_in = spectral_input(x)
        n_times = x.shape[-1]
        length = max([fir.shape[-1] for fir in self.fir_list])
        n_fft = 2 * _next_fast_len((n_times + length) // 2)
        if self.phase == "zero-double":
            # The forward-backward response has zero phase and lags from
            # -(length - 1) to length - 1. Zero-padding prevents wraparound
            # over the n_times samples we keep.
            start = 0
            bank = torch.stack(
                [torch.fft.rfft(fir.to(x_in), n=n_fft) for fir in self.fir_list]
            )
            bank = bank * bank.conj()
        else:
            start = max([self._fir_delay(fir) for fir in self.fir_list])
            bank = torch.stack(
                [
                    torch.fft.rfft(
                        nn.functional.pad(
                            fir.to(x_in), [start - self._fir_delay(fir), 0]
                        ),
                        n=n_fft,
                    )
                    for fir in self.fir_list
                ]
            )
        # (batch, 1, n_chans, freq) * (n_bands, 1, freq) -> (batch, n_bands, n_chans, freq)
        spectra = torch.fft.rfft(x_in, n=n_fft).unsqueeze(1) * bank.unsqueeze(1)
        filtered = torch.fft.irfft(spectra, n=n_fft)[..., start : start + n_times]
        return filtered.to(x)

    def _apply_fir_bank_direct(self, x: Tensor) -> Tensor:
        """The FIR bank as one direct convolution on the device (HPU: no complex FFT).

        Every filter sits in one zero-padded kernel, shifted so that its own
        "same" window (start ``(filter_length - 1) // 2``, or 0 for the causal
        minimum-phase filters) lines up with the others'; flipped, since
        ``conv1d`` is a cross-correlation.
        """
        x32 = x.to(torch.promote_types(x.dtype, torch.float32))
        filters = []
        for taps in self.fir_list:
            fir = taps.to(x32)
            if self.phase == "zero-double":
                # Autocorrelation of the original taps is the two-pass kernel.
                h = fir.reshape(1, 1, -1)
                fir = nn.functional.conv1d(h, h, padding=fir.numel() - 1).flatten()
            filters.append(fir)
        start, length = 0, 0
        for fir in filters:
            start = max(start, self._fir_delay(fir))
        for fir in filters:
            length = max(length, start - self._fir_delay(fir) + fir.shape[-1])
        kernels = []
        for fir in filters:
            left = start - self._fir_delay(fir)
            kernel = nn.functional.pad(fir, [left, length - left - fir.shape[-1]])
            kernels.append(kernel.flip(-1))
        batch, n_chans, n_times = x32.shape
        padded = nn.functional.pad(
            x32.reshape(batch * n_chans, 1, n_times), [length - 1 - start, start]
        )
        out = nn.functional.conv1d(padded, torch.stack(kernels).unsqueeze(1))
        return out.reshape(batch, n_chans, -1, n_times).transpose(1, 2).to(x)

    @staticmethod
    def _apply_fir(
        x,
        filt: Tensor,
        a_coeffs: Tensor,
    ) -> Tensor:
        """
        Apply an FIR filter once in the forward direction (causal phases).

        Parameters
        ----------
        x : Tensor
            Input tensor of shape (batch_size, n_chans, n_times).
        filt : Tensor
            FIR numerator coefficients.
        a_coeffs: Tensor
            FIR denominator coefficients for one-pass filtering.

        Returns
        -------
        Tensor
            Filtered tensor of shape (batch_size, 1, n_chans, n_times).
        """
        # float64 recursion, on the CPU when the device has no float64 (MPS). The
        # taps take the same route as the signal: MPS cannot cast them to float64.
        # x64 is (batch_size, n_chans, n_times); the output goes back with .to(x).
        x64 = spectral_input(x, torch.float64)
        a64 = spectral_input(a_coeffs, torch.float64)
        filt64 = spectral_input(filt, torch.float64)
        filtered = lfilter(x64, a64, filt64)
        return filtered.to(x).unsqueeze(1)

    def _check_onnx_export(self) -> None:
        if not self.method_iir:
            return
        message = (
            "IIR ONNX export requires a PyTorch build with ONNX Scan support. "
            "Install PyTorch 2.9.1 or newer."
        )
        try:
            scan_module = import_module("torch._higher_order_ops.scan")
        except ImportError as exc:
            raise RuntimeError(message) from exc
        if not callable(getattr(scan_module, "scan", None)):
            raise RuntimeError(message)

    def _apply_iir_bank_scan(self, x: Tensor) -> Tensor:
        """Apply the zero-state IIR recurrence in ONNX Scan with float64 state."""
        from torch._higher_order_ops.scan import scan

        x64 = spectral_input(x, torch.float64)
        # Keep one history slot for order-zero filters.
        n_taps = max(2, max(a.numel() for a in self.a_list))
        numerators, denominators = [], []
        for b, a in zip(self.b_list, self.a_list):
            b, a = b.to(x64), a.to(x64)
            numerators.append(nn.functional.pad(b / a[0], (0, n_taps - b.numel())))
            denominators.append(nn.functional.pad(a / a[0], (0, n_taps - a.numel())))
        b_bank = torch.stack(numerators)
        a_bank = torch.stack(denominators)[:, 1:]
        signal = x64.unsqueeze(1).expand(-1, self.n_bands, -1, -1)
        initial = x64.new_zeros((x.shape[0], self.n_bands, x.shape[1], n_taps - 1))

        def step(state, sample):
            past_inputs, past_outputs = state
            inputs = torch.cat((sample.unsqueeze(-1), past_inputs), dim=-1)
            output = (inputs * b_bank.unsqueeze(1)).sum(dim=-1) - (
                past_outputs * a_bank.unsqueeze(1)
            ).sum(dim=-1)
            outputs = torch.cat((output.unsqueeze(-1), past_outputs[..., :-1]), dim=-1)
            return (inputs[..., :-1].contiguous(), outputs), output

        _, signal = scan(step, (initial, initial.clone()), signal.movedim(-1, 0))
        if not self.forward_filter:
            _, signal = scan(step, (initial, initial.clone()), signal, reverse=True)
        return signal.movedim(0, -1).to(x)

    @staticmethod
    def _apply_iir(
        x: Tensor, b_coeffs: Tensor, a_coeffs: Tensor, forward_filter: bool = False
    ) -> Tensor:
        """
        Apply an IIR filter to the input tensor.

        Parameters
        ----------
        x : Tensor
            Input tensor of shape (batch_size, n_chans, n_times).
        b_coeffs, a_coeffs : Tensor
            Numerator and denominator of the filter transfer function, in
            float64 design precision.
        forward_filter : bool
            If True, apply the filter once in the forward direction.

        Returns
        -------
        Tensor
            Filtered tensor of shape (batch_size, 1, n_chans, n_times).
        """
        # Run the recursion in float64 and cast back: IIR band-passes with poles
        # near the unit circle (e.g. cheby2 banks used by FBMSNet/FBCNet) diverge
        # to NaN in float32. x64: (batch_size, n_chans, n_times), on the CPU when
        # the device has no float64 (MPS); the float64 design follows it.
        x64 = spectral_input(x, torch.float64)
        if forward_filter:
            filtered = lfilter(x64, a_coeffs.to(x64), b_coeffs.to(x64))
        else:
            filtered = filtfilt(x64, a_coeffs.to(x64), b_coeffs.to(x64))
        # Rearrange dimensions to (batch_size, 1, n_chans, n_times)
        return filtered.to(x).unsqueeze(1)


class GeneralizedGaussianFilter(nn.Module):
    """Generalized Gaussian Filter from Ludwig et al (2024) [eegminer]_.

    Implements trainable temporal filters based on generalized Gaussian functions
    in the frequency domain.

    This module creates filters in the frequency domain using the generalized
    Gaussian function, allowing for trainable center frequency (`f_mean`),
    bandwidth (`bandwidth`), and shape (`shape`) parameters.

    The filters are applied to the input signal in the frequency domain, and can
    be optionally transformed back to the time domain using the inverse
    Fourier transform.

    The generalized Gaussian function in the frequency domain is defined as:

    .. math::

        F(x) = \\exp\\left( - \\left( \\frac{abs(x - \\mu)}{\\alpha} \\right)^{\\beta} \\right)

    where:
      - μ (mu) is the center frequency (`f_mean`).

      - α (alpha) is the scale parameter, reparameterized in terms of the full width at half maximum (FWHM) `h` as:

      .. math::

          \\alpha = \\frac{h}{2 \\left( \\ln(2) \\right)^{1/\\beta}}

      - β (beta) is the shape parameter (`shape`), controlling the shape of the filter.

    The filters are constructed in the frequency domain to allow full control
    over the magnitude and phase responses.

    A linear phase response is used, with an optional trainable group delay (`group_delay`).

      - Copyright (C) Cogitat, Ltd.
      - Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)
      - Patent GB2609265 - Learnable filters for eeg classification
      - https://www.ipo.gov.uk/p-ipsum/Case/ApplicationNumber/GB2113420.0

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels. Must be a multiple of `in_channels`.
    sequence_length : int
        Length of the input sequences (time steps).
    sample_rate : float
        Sampling rate of the input signals in Hz.
    inverse_fourier : bool, optional
        If True, applies the inverse Fourier transform to return to the time domain after filtering.
        Default is True.
    affine_group_delay : bool, optional
        If True, makes the group delay parameter trainable. Default is False.
    group_delay : tuple of float, optional
        Initial group delay(s) in milliseconds for the filters. Default is (20.0,).
    f_mean : tuple of float, optional
        Initial center frequency (frequencies) of the filters in Hz. Default is (23.0,).
    bandwidth : tuple of float, optional
        Initial bandwidth(s) (full width at half maximum) of the filters in Hz. Default is (44.0,).
    shape : tuple of float, optional
        Initial shape parameter(s) of the generalized Gaussian filters. Must be >= 2.0. Default is (2.0,).
    clamp_f_mean : tuple of float, optional
        Minimum and maximum allowable values for the center frequency `f_mean` in Hz.
        Specified as (min_f_mean, max_f_mean). Default is (1.0, 45.0).

    Examples
    --------
    >>> import torch
    >>> from braindecode.modules import GeneralizedGaussianFilter
    >>> module = GeneralizedGaussianFilter(
    ...     in_channels=2,
    ...     out_channels=2,
    ...     sequence_length=256,
    ...     sample_rate=128,
    ...     inverse_fourier=True,
    ... )
    >>> inputs = torch.randn(3, 2, 256)
    >>> outputs = module(inputs)
    >>> outputs.shape
    torch.Size([3, 2, 256])

    Notes
    -----
    The model and the module **have a patent** [eegminercode]_, and the **code is CC BY-NC 4.0**.

    .. versionadded:: 0.9

    References
    ----------
    .. [eegminer] Ludwig, S., Bakas, S., Adamos, D. A., Laskaris, N., Panagakis,
       Y., & Zafeiriou, S. (2024). EEGMiner: discovering interpretable features
       of brain activity with learnable filters. Journal of Neural Engineering,
       21(3), 036010.
    .. [eegminercode] Ludwig, S., Bakas, S., Adamos, D. A., Laskaris, N., Panagakis,
       Y., & Zafeiriou, S. (2024). EEGMiner: discovering interpretable features
       of brain activity with learnable filters.
       https://github.com/SMLudwig/EEGminer/.
       Cogitat, Ltd. "Learnable filters for EEG classification."
       Patent GB2609265.
       https://www.ipo.gov.uk/p-ipsum/Case/ApplicationNumber/GB2113420.0
    """

    # f_mean, bandwidth, shape and group_delay, for models pickled before the
    # attribute existed
    initial_values = ((23.0,), (44.0,), (2.0,), (20.0,))

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        sequence_length: int,
        sample_rate: float,
        inverse_fourier: bool = True,
        affine_group_delay: bool = False,
        group_delay: Sequence[float] = (20.0,),
        f_mean: Sequence[float] = (23.0,),
        bandwidth: Sequence[float] = (44.0,),
        shape: Sequence[float] = (2.0,),
        clamp_f_mean: Sequence[float] = (1.0, 45.0),
    ) -> None:
        super(GeneralizedGaussianFilter, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.sequence_length = sequence_length
        self.sample_rate = sample_rate
        self.inverse_fourier = inverse_fourier
        self.affine_group_delay = affine_group_delay
        self.clamp_f_mean = clamp_f_mean
        if out_channels % in_channels != 0:
            raise ValueError("out_channels has to be multiple of in_channels")
        if len(f_mean) * in_channels != out_channels:
            raise ValueError("len(f_mean) * in_channels must equal out_channels")
        if len(bandwidth) * in_channels != out_channels:
            raise ValueError("len(bandwidth) * in_channels must equal out_channels")
        if len(shape) * in_channels != out_channels:
            raise ValueError("len(shape) * in_channels must equal out_channels")

        # Range from 0 to half sample rate, normalized
        self.n_range = nn.Parameter(
            torch.tensor(
                list(
                    fftfreq(n=sequence_length, d=1 / sample_rate)[
                        : sequence_length // 2
                    ]
                )
                + [sample_rate / 2]
            )
            / (sample_rate / 2),
            requires_grad=False,
        )

        # Trainable filter parameters
        self.f_mean = nn.Parameter(
            torch.tensor(f_mean * in_channels) / (sample_rate / 2), requires_grad=True
        )
        self.bandwidth = nn.Parameter(
            torch.tensor(bandwidth * in_channels) / (sample_rate / 2),
            requires_grad=True,
        )  # full width half maximum
        self.shape = nn.Parameter(torch.tensor(shape * in_channels), requires_grad=True)

        # Normalize group delay so that group_delay=1 corresponds to 1000ms
        self.group_delay = nn.Parameter(
            torch.tensor(group_delay * in_channels) / 1000,
            requires_grad=affine_group_delay,
        )
        self.initial_values = (f_mean, bandwidth, shape, group_delay)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Set the filters to the values given to the constructor."""
        parameters = (self.f_mean, self.bandwidth, self.shape, self.group_delay)
        for parameter, values in zip(parameters, self.initial_values):
            n_repeats = parameter.numel() // len(values)
            parameter.copy_(torch.tensor(values).repeat(n_repeats))
        self.f_mean /= self.sample_rate / 2
        self.bandwidth /= self.sample_rate / 2
        self.group_delay /= 1000

    @staticmethod
    def exponential_power(
        x: torch.Tensor, mean: torch.Tensor, fwhm: torch.Tensor, shape: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes the generalized Gaussian function:

        .. math::

             F(x) = \\exp\\left( - \\left( \\frac{|x - \\mu|}{\\alpha} \\right)^{\\beta} \\right)

        where:

          - :math:`\\mu` is the mean (`mean`).

          - :math:`\\alpha` is the scale parameter, reparameterized using the FWHM :math:`h` as:

            .. math::

                \\alpha = \\frac{h}{2 \\left( \\ln(2) \\right)^{1/\\beta}}

          - :math:`\\beta` is the shape parameter (`shape`).

        Parameters
        ----------
        x : torch.Tensor
            The input tensor representing frequencies, normalized between 0 and 1.
        mean : torch.Tensor
            The center frequency (`f_mean`), normalized between 0 and 1.
        fwhm : torch.Tensor
            The full width at half maximum (`bandwidth`), normalized between 0 and 1.
        shape : torch.Tensor
            The shape parameter (`shape`) of the generalized Gaussian.

        Returns
        -------
        torch.Tensor
            The computed generalized Gaussian function values at frequencies `x`.

        """
        mean = mean.unsqueeze(1)
        fwhm = fwhm.unsqueeze(1)
        shape = shape.unsqueeze(1)
        log2 = torch.log(torch.tensor(2.0, device=x.device, dtype=x.dtype))
        scale = fwhm / (2 * log2 ** (1 / shape))
        # Add small constant to difference between x and mean since grad of 0 ** shape is nan
        return torch.exp(-((((x - mean).abs() + 1e-8) / scale) ** shape))

    def construct_filters(self) -> torch.Tensor:
        """
        Constructs the filters in the frequency domain based on current parameters.

        Returns
        -------
        torch.Tensor
            The constructed filters with shape `(out_channels, freq_bins, 2)`.

        """
        min_f_mean = self.clamp_f_mean[0] / (self.sample_rate / 2)
        max_f_mean = self.clamp_f_mean[1] / (self.sample_rate / 2)
        f_mean = torch.clamp(self.f_mean.clone(), min=min_f_mean, max=max_f_mean)
        bandwidth = torch.clamp(
            self.bandwidth.clone(), min=1.0 / (self.sample_rate / 2), max=1.0
        )
        shape = torch.clamp(self.shape.clone(), min=2.0, max=3.0)

        # Projected update for training; graphs captured for inference
        # (torch.export, torch.compile in eval mode) leave the parameters alone.
        if not (
            torch.jit.is_scripting()
            or torch.jit.is_tracing()
            or (torch.compiler.is_compiling() and not self.training)
        ):
            with torch.no_grad():
                # Detached, so torch.export also sees these updates as outside autograd
                self.f_mean.detach().copy_(f_mean)
                self.bandwidth.detach().copy_(bandwidth)
                self.shape.detach().copy_(shape)

        # Create magnitude response with gain=1 -> (channels, freqs)
        mag_response = self.exponential_power(
            self.n_range, f_mean, bandwidth, shape * 8 - 14
        )
        mag_response = mag_response / mag_response.max(dim=-1, keepdim=True)[0]

        # Create phase response, scaled so that normalized group_delay=1
        # corresponds to group delay of 1000ms.
        phase = torch.linspace(
            0,
            self.sample_rate,
            self.sequence_length // 2 + 1,
            device=mag_response.device,
            dtype=mag_response.dtype,
        )
        phase = phase.expand(mag_response.shape[0], -1)  # repeat for filter channels
        pha_response = -self.group_delay.unsqueeze(-1) * phase * torch.pi

        # Create real and imaginary parts of the filters
        real = mag_response * torch.cos(pha_response)
        imag = mag_response * torch.sin(pha_response)

        # Stack real and imaginary parts to create filters
        # -> (channels, freqs, 2)
        filters = torch.stack((real, imag), dim=-1)

        return filters

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the generalized Gaussian filters to the input signal.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape `(..., in_channels, sequence_length)`.

        Returns
        -------
        torch.Tensor
            The filtered signal. If `inverse_fourier` is True, returns the signal in the time domain
            with shape `(..., out_channels, sequence_length)`. Otherwise, returns the signal in the
            frequency domain with shape `(..., out_channels, freq_bins, 2)`.

        """
        # Construct filters from parameters
        filters = self.construct_filters()
        # Preserving the original dtype.
        dtype = x.dtype
        if _real_dft.needs_real_dft(x):
            return self._forward_real_dft(x, filters).to(dtype)
        # Apply FFT -> (..., channels, freqs, 2)
        x = torch.fft.rfft(spectral_input(x), dim=-1)
        x = torch.view_as_real(x)  # separate real and imag

        # Repeat channels in case of multiple filters per channel
        x = torch.repeat_interleave(x, self.out_channels // self.in_channels, dim=-3)

        # Apply filters in the frequency domain
        x = x * filters

        # Apply inverse FFT if requested
        if self.inverse_fourier:
            x = torch.view_as_complex(x)
            x = torch.fft.irfft(x, n=self.sequence_length, dim=-1)

        x = x.to(dtype)

        return x

    @torch.jit.unused
    @_real_dft.fp32_island
    def _forward_real_dft(self, x, filters):
        # Real-valued equivalent of the torch.fft path above, for devices
        # without complex tensors (Intel Gaudi / HPU), in float32 with autocast
        # disabled. ``filters`` multiplies the real and imaginary parts
        # element-wise, exactly like ``x * filters`` on the
        # ``view_as_real`` layout above (not a complex multiplication).
        # ``torch.jit.unused`` keeps this branch out of the scripted graph:
        # CPU/CUDA never take it, and HPU does not run under torch.jit.script.
        real, imag = _real_dft.real_rfft(x)
        repeat = self.out_channels // self.in_channels
        real = torch.repeat_interleave(real, repeat, dim=-2)
        imag = torch.repeat_interleave(imag, repeat, dim=-2)
        filters = filters.to(real.dtype)
        out_real = real * filters[..., 0]
        out_imag = imag * filters[..., 1]
        if self.inverse_fourier:
            return _real_dft.real_irfft(out_real, out_imag, n=self.sequence_length)
        return torch.stack((out_real, out_imag), dim=-1)
