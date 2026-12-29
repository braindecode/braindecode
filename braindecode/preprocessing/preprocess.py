"""Preprocessors that work on Raw or Epochs objects."""

# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#          Lukas Gemein <l.gemein@gmail.com>
#          Simon Brandt <simonbrandt@protonmail.com>
#          David Sabbagh <dav.sabbagh@gmail.com>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#          Léo Burgund <leo.burgund@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#          Anton Soloviev <anton@praviel.com>
#          sixty-66 <puzhexin@foxmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import platform
import sys
from collections.abc import Iterable
from copy import copy
from functools import cached_property, partial
from importlib import import_module
from inspect import signature
from typing import Annotated, Any
from warnings import warn

if sys.version_info < (3, 9):
    from typing import Callable
else:
    from collections.abc import Callable

import numpy as np
from joblib import Parallel, delayed
from mne import BaseEpochs, create_info
from mne.io import BaseRaw
from numpy.typing import NDArray
from pydantic import Field, PositiveFloat, PositiveInt
from scipy.signal import lfilter

from braindecode._validation import validate_ranges
from braindecode.datasets.base import (
    BaseConcatDataset,
    EEGWindowsDataset,
    RawDataset,
    RecordDataset,
    WindowsDataset,
    _overwrite_conflicts,
)
from braindecode.datautil.serialization import (
    _check_save_dir_empty,
    load_concat_dataset,
)


def _same_value(a, b):
    """Compare like ``a == b``, but allow arrays, also nested in containers."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a is b or np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        return len(a) == len(b) and all(map(_same_value, a, b))
    return a is b or a == b


class Preprocessor(object):
    """Preprocessor for an MNE Raw or Epochs object.

    Applies the provided preprocessing function to the data of a Raw or Epochs
    object.
    If the function is provided as a string, the method with that name will be
    used (e.g., 'pick_channels', 'filter', etc.).
    If it is provided as a callable and `apply_on_array` is True, the
    `apply_function` method of Raw and Epochs object will be used to apply the
    function on the internal arrays of Raw and Epochs.
    If `apply_on_array` is False, the callable must directly modify the Raw or
    Epochs object (e.g., by calling its method(s) or modifying its attributes).

    Parameters
    ----------
    fn : str or callable
        If str, the Raw/Epochs object must have a method with that name.
        If callable, directly apply the callable to the object.
    apply_on_array : bool
        Ignored if ``fn`` is not a callable. If True, the ``apply_function`` of Raw
        and Epochs will be used to run ``fn`` on the underlying arrays directly.
        If False, ``fn`` must directly modify the Raw or Epochs object.
    **kwargs : dict
        Keyword arguments forwarded to the MNE function or callable.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            setattr(cls, "__init__", validate_ranges(cls.__init__))

    def __init__(
        self, fn: Callable | str, *, apply_on_array: bool = True, **kwargs: Any
    ) -> None:
        if hasattr(fn, "__name__") and fn.__name__ == "<lambda>":
            warn("Preprocessing choices with lambda functions cannot be saved.")
        if callable(fn) and not hasattr(fn, "__name__"):
            warn(
                "Preprocessing choices with partials or callable objects "
                "cannot be saved."
            )
        if apply_on_array and not callable(fn):
            warn(
                "apply_on_array can only be True if fn is a callable function. "
                "Automatically correcting to apply_on_array=False."
            )
            apply_on_array = False
        # We store the exact input parameters. Simpler for serialization.
        self.fn = fn
        self.apply_on_array = apply_on_array
        self.kwargs = kwargs

    @property
    def _all_attrs(self):
        return ["fn", "apply_on_array", "kwargs"]

    @property
    def _init_attrs(self):
        return [k for k in self._all_attrs if k in signature(self.__init__).parameters]

    @cached_property
    def _function(self):
        kwargs = dict(self.kwargs)
        fn = self.fn
        if self.apply_on_array:
            channel_wise = kwargs.pop("channel_wise", False)
            picks = kwargs.pop("picks", None)
            n_jobs = kwargs.pop("n_jobs", 1)
            kwargs = dict(
                fun=partial(fn, **kwargs),
                channel_wise=channel_wise,
                picks=picks,
                n_jobs=n_jobs,
            )
            fn = "apply_function"

        if callable(fn):
            return partial(fn, **kwargs)
        return partial(self._apply_str, fn=fn, **kwargs)

    @staticmethod
    def _apply_str(raw_or_epochs: BaseRaw | BaseEpochs, fn: str, **kwargs):
        if not hasattr(raw_or_epochs, fn):
            raise AttributeError(f"MNE object does not have a {fn} method.")
        return getattr(raw_or_epochs, fn)(**kwargs)

    def apply(self, raw_or_epochs: BaseRaw | BaseEpochs) -> BaseRaw | BaseEpochs:
        function = self._function
        try:
            result = function(raw_or_epochs)
        except RuntimeError:
            # Maybe the function needs the data to be loaded and the data was
            # not loaded yet. Not all MNE functions need data to be loaded,
            # most importantly the 'crop' function can be lazily applied
            # without preloading data which can make the overall preprocessing
            # pipeline substantially faster.
            raw_or_epochs.load_data()
            result = function(raw_or_epochs)
        if result is not None:
            return result
        return raw_or_epochs

    def serialize(self) -> dict[str, Any]:
        """Return a serializable representation of the Preprocessor.

        Returns
        -------
        dict
            Dictionary with keys 'fn' and 'kwargs' representing the
            Preprocessor.
        """
        out = {k: getattr(self, k) for k in self._init_attrs}
        if "fn" in out and callable(self.fn):
            if hasattr(self.fn, "__name__"):
                out["fn"] = self.fn.__module__ + "." + self.fn.__name__
            else:
                # Partials and callable instances hold arguments and state
                # that a class path cannot recover. Keep the class only as
                # a label; deserialize() refuses it explicitly instead of
                # silently building the class itself.
                fn_cls = type(self.fn)
                out["fn"] = None
                out["fn_class"] = fn_cls.__module__ + "." + fn_cls.__qualname__
        out["__class_path__"] = (
            self.__class__.__module__ + "." + self.__class__.__name__
        )
        if "kwargs" not in out and self.kwargs:
            out["kwargs"] = self.kwargs
        return out

    @classmethod
    def deserialize(cls_parent: type[Preprocessor], data: dict) -> Preprocessor:
        """Create a Preprocessor from its serializable representation.

        Parameters
        ----------
        data : dict
            Dictionary with keys 'fn' and 'kwargs' representing the
            Preprocessor.
        Returns
        -------
        Preprocessor
            The deserialized Preprocessor object.
        """
        data = data.copy()
        class_path = data.pop("__class_path__")
        cls_name = class_path.split(".")[-1]
        cls_module_name = ".".join(class_path.split(".")[:-1])
        cls_module = import_module(cls_module_name)
        cls = getattr(cls_module, cls_name)

        kwargs = data.pop("kwargs") if "kwargs" in data else {}

        if "fn_class" in data:
            raise ValueError(
                f"Cannot deserialize a Preprocessor created from "
                f"{data.pop('fn_class')}: partials and callable instances "
                "hold arguments that cannot be serialized; re-create the "
                "Preprocessor in code."
            )

        fn = data.get("fn", None)
        if fn is not None and "." in fn:  # callable function
            fn_name = fn.split(".")[-1]
            module_name = ".".join(fn.split(".")[:-1])
            module = import_module(module_name)
            data["fn"] = getattr(module, fn_name)

        return cls._from_serialized(**data, **kwargs)

    @classmethod
    def _from_serialized(cls, /, **kwargs):
        """Reconstruct serialized state, allowing narrowly scoped migrations."""
        return cls(**kwargs)

    def __repr__(self) -> str:
        cls_name = self.__class__.__name__
        args_str = ", ".join(
            f"{k}={getattr(self, k).__repr__()}" for k in self._init_attrs
        )
        return f"{cls_name}({args_str})"

    def _same_attr(self, other, attr):
        a = getattr(self, attr)
        b = getattr(other, attr)
        if attr == "fn" and callable(a):
            if not (hasattr(a, "__name__") and hasattr(b, "__name__")):
                # Partials compare structurally; other nameless callables
                # (instances with state) only by identity.
                if isinstance(a, partial) and isinstance(b, partial):
                    return (
                        a.func == b.func
                        and _same_value(a.args, b.args)
                        and _same_value(a.keywords, b.keywords)
                    )
                return a == b
            return a.__module__ == b.__module__ and a.__name__ == b.__name__
        return _same_value(a, b)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Preprocessor):
            return False
        return all(self._same_attr(other, attr) for attr in self._all_attrs) and (
            self.__class__ == other.__class__
        )


def preprocess(
    concat_ds: BaseConcatDataset,
    preprocessors: list[Preprocessor],
    save_dir: str | None = None,
    overwrite: bool = False,
    n_jobs: int | None = None,
    offset: int = 0,
    copy_data: bool | None = None,
    parallel_kwargs: dict | None = None,
    max_nbytes: int | str | None = "1M",
) -> BaseConcatDataset:
    """Apply preprocessors to a concat dataset.

    Parameters
    ----------
    concat_ds : BaseConcatDataset
        A concat of ``RecordDataset`` to be preprocessed.
    preprocessors : list of Preprocessor
        Preprocessor objects to apply to each dataset.
    save_dir : str | None
        If provided, save preprocessed data under this directory and reload
        datasets in ``concat_ds`` with ``preload=False``.
    overwrite : bool
        When ``save_dir`` is provided, controls whether to delete the old
        subdirectories that will be written to under ``save_dir``. If False and
        the corresponding subdirectories already exist, a ``FileExistsError`` is raised.
        A ``ValueError`` is raised before deleting a subdirectory that a
        recording still reads lazily: load the data first or use another
        ``save_dir``.
    n_jobs : int | None
        Number of jobs for parallel execution. See ``joblib.Parallel`` for details.
    offset : int
        Integer added to the dataset id in the concat. Useful when processing
        and saving very large datasets in chunks to preserve original positions.
    copy_data : bool | None
        Whether the data passed to parallel jobs should be copied or passed by reference.
    parallel_kwargs : dict | None
        Additional keyword arguments forwarded to ``joblib.Parallel``.
        Defaults to None (equivalent to ``{}``).
        See https://joblib.readthedocs.io/en/stable/generated/joblib.Parallel.html for details.
    max_nbytes : int, str, or None
        Threshold (in bytes; or e.g. ``"1M"``) above which joblib memory-maps
        preloaded arrays as read-only when dispatching to worker processes.
        Effective only when ``n_jobs != 1``. Pass ``None`` to disable memory
        mapping when a preprocessor resizes the underlying data (for example
        ``filterbank``), which would otherwise fail with an ``mmap can't
        resize a readonly`` error. ``parallel_kwargs['max_nbytes']`` takes
        precedence if both are provided.

    Returns
    -------
    BaseConcatDataset
        Preprocessed dataset.
    """
    if save_dir is not None and not overwrite:
        _check_save_dir_empty(save_dir)
    elif save_dir is not None:
        # save() checks each recording's own subdirectory; joblib saves in any
        # order, so reading another recording's subdirectory is refused here.
        for i_ds, i_target, target_dir in _overwrite_conflicts(
            concat_ds.datasets, save_dir, offset
        ):
            if i_target != i_ds:
                raise ValueError(
                    f"Preprocessing with overwrite=True would delete {target_dir} "
                    f"when saving dataset {i_target}, while dataset {i_ds} still "
                    "reads its data from it. Save to another directory or load "
                    "the data into memory first (preload=True)."
                )

    if not isinstance(preprocessors, Iterable):
        raise ValueError("preprocessors must be a list of Preprocessor objects.")
    for elem in preprocessors:
        assert hasattr(elem, "apply"), "Preprocessor object needs an `apply` method."

    parallel_processing = (n_jobs is not None) and (n_jobs != 1)

    parallel_params = {} if parallel_kwargs is None else dict(parallel_kwargs)
    parallel_params.setdefault(
        "prefer", "threads" if platform.system() == "Windows" else None
    )
    parallel_params.setdefault("max_nbytes", max_nbytes)

    try:
        list_of_ds = Parallel(n_jobs=n_jobs, **parallel_params)(
            delayed(_preprocess)(
                ds,
                i + offset,
                preprocessors,
                save_dir,
                overwrite,
                copy_data=(
                    (parallel_processing and (save_dir is None))
                    if copy_data is None
                    else copy_data
                ),
            )
            for i, ds in enumerate(concat_ds.datasets)
        )
    except (BufferError, ValueError, OSError) as exc:
        msg = str(exc).lower().replace("-", "")
        if "mmap" in msg and "readonly" in msg:
            raise RuntimeError(
                "Parallel preprocessing failed because joblib memory-mapped "
                "a preloaded array that a preprocessor then attempted to "
                "resize (e.g. ``filterbank``). Pass ``max_nbytes=None`` to "
                "``preprocess`` to disable memory mapping, or supply a "
                "``save_dir`` so the data is reloaded with ``preload=False``."
            ) from exc
        raise

    if save_dir is not None:  # Reload datasets and replace in concat_ds
        ids_to_load = [i + offset for i in range(len(concat_ds.datasets))]
        concat_ds_reloaded = load_concat_dataset(
            save_dir,
            preload=False,
            target_name=None,
            ids_to_load=ids_to_load,
            # mne Epochs cannot be read in parallel with preload=False
            n_jobs=n_jobs if hasattr(concat_ds.datasets[0], "raw") else 1,
        )
        _replace_inplace(concat_ds, concat_ds_reloaded)
    else:
        if parallel_processing:  # joblib made copies
            _replace_inplace(concat_ds, BaseConcatDataset(list_of_ds))
        else:  # joblib did not make copies, the
            # preprocessing happened in-place
            # Recompute cumulative sizes as transforms might have changed them
            concat_ds.cumulative_sizes = concat_ds.cumsum(concat_ds.datasets)

    return concat_ds


def _replace_inplace(concat_ds, new_concat_ds):
    """Replace subdatasets and preproc_kwargs of a BaseConcatDataset inplace.

    Parameters
    ----------
    concat_ds : BaseConcatDataset
        Dataset to modify inplace.
    new_concat_ds : BaseConcatDataset
        Dataset to use to modify ``concat_ds``.
    """
    if len(concat_ds.datasets) != len(new_concat_ds.datasets):
        raise ValueError("Both inputs must have the same length.")
    for i in range(len(new_concat_ds.datasets)):
        concat_ds.datasets[i] = new_concat_ds.datasets[i]

    concat_kind = "raw" if hasattr(concat_ds.datasets[0], "raw") else "window"
    preproc_kwargs_attr = concat_kind + "_preproc_kwargs"
    if hasattr(new_concat_ds, preproc_kwargs_attr):
        setattr(
            concat_ds, preproc_kwargs_attr, getattr(new_concat_ds, preproc_kwargs_attr)
        )

    # Recompute cumulative_sizes after replacing datasets
    concat_ds.cumulative_sizes = concat_ds.cumsum(concat_ds.datasets)


def _preprocess_raw_or_epochs(raw_or_epochs, preprocessors, copy_data: bool):
    # Copying the data is necessary in some scenarios for parallel processing
    # to work when data is in memory (else error about _data not being writeable).
    if raw_or_epochs.preload and copy_data:
        raw_or_epochs._data = raw_or_epochs._data.copy()
    for preproc in preprocessors:
        raw_or_epochs = preproc.apply(raw_or_epochs)
    return raw_or_epochs


def _preprocess(
    ds: RecordDataset,
    ds_index,
    preprocessors,
    save_dir=None,
    overwrite=False,
    copy_data=False,
):
    """Apply preprocessor(s) to Raw or Epochs object.

    Parameters
    ----------
    ds: RecordDataset
        Dataset object to preprocess.
    ds_index : int
        Index of the ``RecordDataset`` in its ``BaseConcatDataset``. Ignored if save_dir
        is None.
    preprocessors: list(Preprocessor)
        List of preprocessors to apply to the dataset.
    save_dir : str | None
        If provided, save the preprocessed RecordDataset in the
        specified directory.
    overwrite : bool
        If True, overwrite existing file with the same name.
    copy_data : bool
        First copy the data in case it is preloaded. Necessary for parallel processing to work.
    """

    if save_dir is not None:
        # preprocess() swaps in the reloaded saved copy, so work on copies: with
        # n_jobs=1 the caller's datasets otherwise stay loaded until the end.
        ds = copy(ds)
        # copy() is shallow: _set_preproc_kwargs would extend the caller's lists.
        for attr in ("raw_preproc_kwargs", "window_preproc_kwargs"):
            if getattr(ds, attr, None) is not None:
                setattr(ds, attr, list(getattr(ds, attr)))
        kind = "raw" if hasattr(ds, "raw") else "windows"
        if hasattr(ds, kind):
            setattr(ds, kind, getattr(ds, kind).copy())

    if isinstance(ds, (EEGWindowsDataset, WindowsDataset)):
        # MNE can pick or reorder channels in place without invoking a setter.
        ds._ch_pos = None
    if hasattr(ds, "raw"):
        if isinstance(ds, EEGWindowsDataset):
            warn(
                f"Applying preprocessors {preprocessors} to the mne.io.Raw of an EEGWindowsDataset."
            )
        processed = _preprocess_raw_or_epochs(ds.raw, preprocessors, copy_data)
        if processed is not ds.raw:
            ds.raw = processed
    elif hasattr(ds, "windows"):
        processed = _preprocess_raw_or_epochs(ds.windows, preprocessors, copy_data)
        if processed is not ds.windows:
            ds.windows = processed
        # Dropping epochs leaves the cached metadata, crop_inds and y stale.
        ds._sync_with_windows()
    else:
        raise ValueError(
            "Can only preprocess concatenation of RecordDataset, "
            "with either a `raw` or `windows` attribute."
        )

    # Store preprocessing keyword arguments in the dataset
    _set_preproc_kwargs(ds, preprocessors)

    if save_dir is not None:
        concat_ds: BaseConcatDataset[RecordDataset] = BaseConcatDataset([ds])
        concat_ds.save(
            save_dir, overwrite=overwrite, offset=ds_index, _check_subdirs=False
        )
    else:
        return ds


def _set_preproc_kwargs(ds, preprocessors):
    """Record preprocessing keyword arguments in RecordDataset.

    Parameters
    ----------
    ds : RecordDataset
        Dataset in which to record preprocessing keyword arguments.
    preprocessors : list
        List of preprocessors.
    """
    preproc_kwargs = [p.serialize() for p in preprocessors]
    if isinstance(ds, WindowsDataset):
        kind = "window"
    elif isinstance(ds, EEGWindowsDataset):
        kind = "raw"
    elif isinstance(ds, RawDataset):
        kind = "raw"
    else:
        raise TypeError(f"ds must be a RecordDataset, got {type(ds)}")
    old_preproc_kwargs = getattr(ds, kind + "_preproc_kwargs")
    old_preproc_kwargs.extend(preproc_kwargs)


def _exponential_moving_mean(data: NDArray, factor_new: float) -> NDArray:
    """Exponential moving mean along the last axis, as a ratio of two filters.

    y_t = N_t / D_t
    N_t = x_t + (1-alpha) * N_{t-1}, N_0 = x_0
    D_t = 1 + (1-alpha) * D_{t-1}, D_0 = 1

    NaN samples are left out of both sums (their weight still decays), as
    ``pandas.DataFrame.ewm(alpha=factor_new).mean()`` does, so that a NaN does
    not turn every later value of its channel into NaN.
    """
    inv_alpha = 1.0 - factor_new
    _, n_times = data.shape
    nan_mask = np.isnan(data)
    if not nan_mask.any():
        # Filter a sequence of ones: [1, 1+(1-a), 1+(1-a)+(1-a)^2, ...]
        d = lfilter([1.0], [1.0, -inv_alpha], np.ones(n_times))
        n = lfilter([1.0], [1.0, -inv_alpha], data, axis=1)
        return n / d
    d = lfilter([1.0], [1.0, -inv_alpha], (~nan_mask).astype(float), axis=1)
    n = lfilter([1.0], [1.0, -inv_alpha], np.where(nan_mask, 0.0, data), axis=1)
    # no sample seen yet (D_t = 0): the mean is NaN, as in pandas
    return np.divide(n, d, out=np.full_like(n, np.nan), where=d > 0)


_PositiveUnitFloat = Annotated[float, Field(gt=0, le=1)]


@validate_ranges
def exponential_moving_standardize(
    data: NDArray,
    factor_new: _PositiveUnitFloat = 0.001,
    init_block_size: PositiveInt | None = None,
    eps: PositiveFloat = 1e-4,
) -> np.ndarray:
    r"""Perform exponential moving standardization.

    Compute the exponential moving mean :math:`m_t` at time `t` as
    a weighted average:
    :math:`m_t = \frac{\sum_{i=0}^t (1-\alpha)^i x_{t-i}}{\sum_{i=0}^t (1-\alpha)^i}`
    where :math:`\alpha` is ``factor_new``.

    Then, compute exponential moving variance :math:`v_t` at time `t` as
    a weighted average of the squared demeaned signal:
    :math:`v_t = \frac{\sum_{i=0}^t (1-\alpha)^i (x_{t-i} - m_{t-i})^2}{\sum_{i=0}^t (1-\alpha)^i}`.

    Finally, standardize the data point :math:`x_t` at time `t` as:
    :math:`x'_t=(x_t - m_t) / max(\sqrt{v_t}, eps)`.


    Parameters
    ----------
    data: np.ndarray (n_channels, n_times)
    factor_new: float
    init_block_size: int
        Standardize data before to this index with regular standardization.
    eps: float
        Stabilizer for division by zero variance.

    Returns
    -------
    standardized: np.ndarray (n_channels, n_times)
        Standardized data.
    """
    meaned = _exponential_moving_mean(data, factor_new)
    demeaned = data - meaned

    squared = demeaned * demeaned
    square_ewmed = _exponential_moving_mean(squared, factor_new)

    standardized = demeaned / np.maximum(eps, np.sqrt(square_ewmed))

    if init_block_size is not None:
        block = data[:, :init_block_size]
        present = ~np.isnan(block).all(axis=1)
        block = block[present]
        init_mean = np.nanmean(block, axis=1, keepdims=True)
        init_std = np.nanstd(block, axis=1, keepdims=True)
        standardized[present, :init_block_size] = (block - init_mean) / np.maximum(
            eps, init_std
        )

    return standardized


@validate_ranges
def exponential_moving_demean(
    data: NDArray,
    factor_new: _PositiveUnitFloat = 0.001,
    init_block_size: PositiveInt | None = None,
) -> np.ndarray:
    r"""Perform exponential moving demeaning.

    Compute the exponential moving mean :math:`m_t` at time `t` as
    a weighted average:
    :math:`m_t = \frac{\sum_{i=0}^t (1-\alpha)^i x_{t-i}}{\sum_{i=0}^t (1-\alpha)^i}`
    where :math:`\alpha` is ``factor_new``.

    Demean the data point :math:`x_t` at time `t` as:
    :math:`x'_t=(x_t - m_t)`.

    Parameters
    ----------
    data: np.ndarray (n_channels, n_times)
    factor_new: float
    init_block_size: int
        Demean data before to this index with regular demeaning.

    Returns
    -------
    demeaned: np.ndarray (n_channels, n_times)
        Demeaned data.
    """
    meaned = _exponential_moving_mean(data, factor_new)
    demeaned = data - meaned

    if init_block_size is not None:
        block = data[:, :init_block_size]
        present = ~np.isnan(block).all(axis=1)
        block = block[present]
        demeaned[present, :init_block_size] = block - np.nanmean(
            block, axis=1, keepdims=True
        )

    return demeaned


def filterbank(
    raw: BaseRaw,
    frequency_bands: list[tuple[float, float]],
    drop_original_signals: bool = True,
    order_by_frequency_band: bool = False,
    **mne_filter_kwargs: Any,
) -> None:
    """Applies multiple bandpass filters to the signals in raw. The raw will be
    modified in-place and number of channels in raw will be updated to
    len(frequency_bands) * len(raw.ch_names) (-len(raw.ch_names) if
    drop_original_signals).

    Parameters
    ----------
    raw: mne.io.Raw
        The raw signals to be filtered.
    frequency_bands: list(tuple)
        The frequency bands to be filtered for (e.g. [(4, 8), (8, 13)]).
    drop_original_signals: bool
        Whether to drop the original unfiltered signals
    order_by_frequency_band: bool
        If True will return channels ordered by frequency bands, so if there
        are channels Cz, O1 and filterbank ranges [(4,8), (8,13)], returned
        channels will be [Cz_4-8, O1_4-8, Cz_8-13, O1_8-13]. If False, order
        will be [Cz_4-8, Cz_8-13, O1_4-8, O1_8-13].
    mne_filter_kwargs: dict
        Keyword arguments for filtering supported by mne.io.Raw.filter().
        Please refer to mne for a detailed explanation.
    """
    if not frequency_bands:
        raise ValueError(f"Expected at least one frequency band, got {frequency_bands}")
    original_ch_names = raw.ch_names
    all_filtered = []
    for l_freq, h_freq in frequency_bands:
        filtered = raw.copy()
        filtered.filter(l_freq=l_freq, h_freq=h_freq, **mne_filter_kwargs)
        # mne automatically changes the highpass/lowpass info values
        # when applying filters and channels can't be added if they have
        # different such parameters. Not needed when making picks as
        # high pass is not modified by filter if pick is specified

        ch_names = filtered.info.ch_names
        ch_types = filtered.info.get_channel_types()
        sampling_freq = filtered.info["sfreq"]

        # Preserve info fields to avoid merge conflicts when adding channels
        # These fields need to match across all raw objects being merged
        fields_to_preserve = [
            "description",
            "line_freq",
            "device_info",
            "helium_info",
            "experimenter",
            "proj_name",
        ]

        info = create_info(ch_names=ch_names, ch_types=ch_types, sfreq=sampling_freq)
        for channel, filtered_channel in zip(info["chs"], filtered.info["chs"]):
            channel["loc"] = filtered_channel["loc"].copy()
            channel["coord_frame"] = filtered_channel["coord_frame"]

        # Copy fields from original info if they exist
        for field in fields_to_preserve:
            value = filtered.info.get(field)
            if value is not None:
                info[field] = value

        # rename_channels below adds the frequency band to these names too
        info["bads"] = filtered.info["bads"]
        filtered.info = info

        # add frequency band annotation to channel names
        filtered.rename_channels(
            {
                old_name: f"{old_name}_{l_freq}-{h_freq}"
                for old_name in filtered.ch_names
            }
        )
        all_filtered.append(filtered)
    raw.add_channels(all_filtered)
    if not order_by_frequency_band:
        # order channels by name and not by frequency band:
        # index the list with a stepsize of the number of channels for each of
        # the original channels
        chs_by_freq_band = []
        for i in range(len(original_ch_names)):
            chs_by_freq_band.extend(raw.ch_names[i :: len(original_ch_names)])
        raw.reorder_channels(chs_by_freq_band)
    if drop_original_signals:
        raw.drop_channels(original_ch_names)
