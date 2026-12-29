# Authors: Robin Schirrmeister <robintibor@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)
import glob
import inspect
import os
import random
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any
from warnings import warn

import h5py
import mne
import numpy as np
import numpy.typing as npt
import torch
from mne.io.constants import FIFF
from torch import Tensor


def _warn_orphaned_api(name):
    """Warn that the public ``name`` has no user in braindecode."""
    warn(
        f"{name} is deprecated and will be removed in braindecode 2.2. It has "
        "no user in braindecode: copy it into your code if you need it.",
        FutureWarning,
        stacklevel=3,
    )


def set_random_seeds(
    seed: int, cuda: bool, cudnn_benchmark: bool | None = None
) -> None:
    """Set seeds for python random module numpy.random and torch.

    For more details about reproducibility in pytorch see
    https://pytorch.org/docs/stable/notes/randomness.html

    Parameters
    ----------
    seed : int
        Random seed.
    cuda : bool
        Whether to set cuda seed with torch.
    cudnn_benchmark : bool (default=None)
        Whether pytorch will use cudnn benchmark. When set to `None` it will not modify
        torch.backends.cudnn.benchmark (displays warning in the case of possible lack of
        reproducibility). When set to True, results may not be reproducible (no warning displayed).
        When set to False it may slow down computations.

    Notes
    -----
    In some cases setting environment variable `PYTHONHASHSEED` may be needed before running a
    script to ensure full reproducibility. See
    https://forums.fast.ai/t/solved-reproducibility-where-is-the-randomness-coming-in/31628/14

    Using this function may not ensure full reproducibility of the results as we do not set
    `torch.use_deterministic_algorithms(True)`.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        if isinstance(cudnn_benchmark, bool):
            torch.backends.cudnn.benchmark = cudnn_benchmark
        elif cudnn_benchmark is None:
            if torch.backends.cudnn.benchmark:
                warn(
                    "torch.backends.cudnn.benchmark was set to True which may results in lack of "
                    "reproducibility. In some cases to ensure reproducibility you may need to "
                    "set torch.backends.cudnn.benchmark to False.",
                    UserWarning,
                )
        else:
            raise ValueError(
                f"cudnn_benchmark expected to be bool or None, got '{cudnn_benchmark}'"
            )
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def np_to_th(
    X: npt.ArrayLike | torch.Tensor,
    requires_grad: bool = False,
    dtype: npt.DTypeLike = None,
    pin_memory: bool = False,
    **tensor_kwargs: Any,
) -> torch.Tensor:
    """
    Convenience function to transform numpy array to `torch.Tensor`.

    Converts `X` to ndarray using asarray if necessary.

    Parameters
    ----------
    X : ndarray or list or number
        Input arrays
    requires_grad : bool
        passed on to Variable constructor
    dtype : numpy dtype, optional
    var_kwargs:
        passed on to Variable constructor

    Returns
    -------
    var : `torch.Tensor`
    """
    if not hasattr(X, "__len__"):
        X = [X]
    X = np.asarray(X)
    if dtype is not None:
        X = X.astype(dtype)
    X_tensor = torch.tensor(X, requires_grad=requires_grad, **tensor_kwargs)
    if pin_memory:
        X_tensor = X_tensor.pin_memory()
    return X_tensor


def th_to_np(var: Tensor) -> np.ndarray:
    """Convenience function to transform `torch.Tensor` to numpy.

    array.
    Should work both for CPU and GPU.
    """
    return var.cpu().data.numpy()


def corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Computes correlation only between terms of a and terms of b, not within.

    a and b.

    .. deprecated:: 2.1
        It has no user in braindecode and will be removed in 2.2.

    Parameters
    ----------
    a, b : 2darray, features x samples

    Returns
    -------
    Correlation between features in x and features in y
    """
    _warn_orphaned_api("corr")
    # Difference to numpy:
    # Correlation only between terms of x and y
    # not between x and x or y and y
    this_cov = _cov(a, b)
    return _cov_to_corr(this_cov, a, b)


def cov(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Computes covariance only between terms of a and terms of b, not within.

    a and b.

    .. deprecated:: 2.1
        It has no user in braindecode and will be removed in 2.2.

    Parameters
    ----------
    a, b : 2darray, features x samples

    Returns
    -------
    Covariance between features in x and features in y
    """
    _warn_orphaned_api("cov")
    return _cov(a, b)


def _cov(a, b):
    demeaned_a = a - np.mean(a, axis=1, keepdims=True)
    demeaned_b = b - np.mean(b, axis=1, keepdims=True)
    return np.dot(demeaned_a, demeaned_b.T) / (b.shape[1] - 1)


def _cov_to_corr(this_cov, a, b):
    # computing "unbiased" corr
    # ddof=1 for unbiased..
    var_a = np.var(a, axis=1, ddof=1)
    var_b = np.var(b, axis=1, ddof=1)
    return _cov_and_var_to_corr(this_cov, var_a, var_b)


def _cov_and_var_to_corr(this_cov, var_a, var_b):
    divisor = np.outer(np.sqrt(var_a), np.sqrt(var_b))
    return this_cov / divisor


def wrap_reshape_apply_fn(
    stat_fn: Callable,
    a: np.ndarray,
    b: np.ndarray,
    axis_a: int | Sequence[int],
    axis_b: int | Sequence[int],
) -> np.ndarray:
    """
    Reshape two nd-arrays into 2d-arrays, apply function and reshape.

    result back.

    Parameters
    ----------
    stat_fn : function
        Function to apply to 2d-arrays
    a : nd-array: nd-array
    b : nd-array
    axis_a : int or list of int
        sample axis
    axis_b : int or list of int
        sample axis

    Returns
    -------
    result : nd-array
        The result reshaped to remaining_dims_a + remaining_dims_b
    """
    if not hasattr(axis_a, "__len__"):
        axis_a = [axis_a]
    if not hasattr(axis_b, "__len__"):
        axis_b = [axis_b]
    other_axis_a = [i for i in range(a.ndim) if i not in axis_a]
    other_axis_b = [i for i in range(b.ndim) if i not in axis_b]
    transposed_topo_a = a.transpose(tuple(other_axis_a) + tuple(axis_a))
    n_stat_axis_a = [a.shape[i] for i in axis_a]
    n_other_axis_a = [a.shape[i] for i in other_axis_a]
    flat_topo_a = transposed_topo_a.reshape(
        np.prod(n_other_axis_a), np.prod(n_stat_axis_a)
    )
    transposed_topo_b = b.transpose(tuple(other_axis_b) + tuple(axis_b))
    n_stat_axis_b = [b.shape[i] for i in axis_b]
    n_other_axis_b = [b.shape[i] for i in other_axis_b]
    flat_topo_b = transposed_topo_b.reshape(
        np.prod(n_other_axis_b), np.prod(n_stat_axis_b)
    )
    assert np.array_equal(n_stat_axis_a, n_stat_axis_b)
    stat_result = stat_fn(flat_topo_a, flat_topo_b)
    topo_result = stat_result.reshape(tuple(n_other_axis_a) + tuple(n_other_axis_b))
    return topo_result


def get_balanced_batches(
    n_trials: int,
    rng: np.random.RandomState,
    shuffle: bool,
    n_batches: int | None = None,
    batch_size: int | None = None,
) -> list[np.ndarray]:
    """Create indices for batches balanced in size.

    (batches will have maximum size difference of 1).
    Supply either batch size or number of batches. Resulting batches
    will not have the given batch size but rather the next largest batch size
    that allows to split the set into balanced batches (maximum size difference 1).

    .. deprecated:: 2.1
        It has no user in braindecode and will be removed in 2.2.

    Parameters
    ----------
    n_trials : int
        Size of set.
    rng : RandomState
    shuffle : bool
        Whether to shuffle indices before splitting set.
    n_batches : int, optional
    batch_size : int, optional

    Returns
    -------
    batches : list of list of int
        Indices for each batch.
    """
    _warn_orphaned_api("get_balanced_batches")
    assert batch_size is not None or n_batches is not None
    if n_batches is None:
        n_batches = int(np.round(n_trials / float(batch_size)))

    if n_batches > 0:
        min_batch_size = n_trials // n_batches
        n_batches_with_extra_trial = n_trials % n_batches
    else:
        n_batches = 1
        min_batch_size = n_trials
        n_batches_with_extra_trial = 0
    assert n_batches_with_extra_trial < n_batches
    all_inds = np.array(range(n_trials))
    if shuffle:
        rng.shuffle(all_inds)
    i_start_trial = 0
    i_stop_trial = 0
    batches = []
    for i_batch in range(n_batches):
        i_stop_trial += min_batch_size
        if i_batch < n_batches_with_extra_trial:
            i_stop_trial += 1
        batch_inds = all_inds[range(i_start_trial, i_stop_trial)]
        batches.append(batch_inds)
        i_start_trial = i_stop_trial
    assert i_start_trial == n_trials
    return batches


def create_mne_dummy_raw(
    n_channels: int,
    n_times: int,
    sfreq: float,
    include_anns: bool = True,
    description: Sequence[str] | None = None,
    savedir: str | Path | None = None,
    save_format: str | list[str] = "fif",
    overwrite: bool = True,
    random_state: np.random.RandomState | int | None = None,
) -> tuple[mne.io.RawArray, dict[str, str]]:
    """Create an mne.io.RawArray with fake data, and optionally save it.

    This will overwrite already existing files.

    Parameters
    ----------
    n_channels : int
        Number of channels.
    n_times : int
        Number of samples.
    sfreq : float
        Sampling frequency.
    include_anns : bool
        If True, also create annotations.
    description : list | None
        List of descriptions used for creating annotations. It should contain
        10 elements.
    savedir : str | None
        If provided as a string, the file will be saved under that directory.
    save_format : str | list
        If `savedir` is provided, this specifies the file format the data should
        be saved to. Can be 'raw' or 'hdf5', or a list containing both.
    random_state : int | RandomState
        Random state for the generation of random data.

    Returns
    -------
    raw : mne.io.Raw
        The created Raw object.
    save_fname : dict | None
        Dictionary containing the name the raw data was saved to.
    """
    from sklearn.utils import check_random_state

    random_state = check_random_state(random_state)
    data = random_state.rand(n_channels, n_times)
    ch_names = [f"ch{i}" for i in range(n_channels)]
    ch_types = ["eeg"] * n_channels
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)

    raw = mne.io.RawArray(data, info)

    if include_anns:
        n_anns = 10
        inds = np.linspace(int(sfreq * 2), int(n_times - sfreq * 2), num=n_anns).astype(
            int
        )
        onset = raw.times[inds]
        duration = [1] * n_anns
        if description is None:
            description = ["test"] * n_anns
        anns = mne.Annotations(onset, duration, description)
        raw = raw.set_annotations(anns)

    save_fname = dict()
    if savedir is not None:
        if not isinstance(save_format, list):
            save_format = [save_format]
        fname = os.path.join(savedir, "fake_eeg_raw")

        if "fif" in save_format:
            fif_fname = fname + ".fif"
            raw.save(fif_fname, overwrite=overwrite)
            save_fname["fif"] = fif_fname
        if "hdf5" in save_format:
            h5_fname = fname + ".h5"
            with h5py.File(h5_fname, "w") as f:
                f.create_dataset("fake_raw", dtype="f8", data=raw.get_data())
            save_fname["hdf5"] = h5_fname

    return raw, save_fname


# MNE 1.13 renamed these montages (mne-python#13903); the legacy names warn and
# will raise in MNE 1.14. The positions are unchanged.
_RENAMED_STANDARD_MONTAGES = {
    "standard_1005": "colin27_1005",
    "standard_1020": "colin27_1020",
    "standard_alphabetic": "colin27_alphabetic",
    "standard_postfixed": "colin27_postfixed",
    "standard_prefixed": "colin27_prefixed",
    "standard_primed": "colin27_primed",
}


_FIFF_KIND_NAMES = {
    FIFF.FIFFV_MEG_CH: "meg",
    FIFF.FIFFV_EEG_CH: "eeg",
    FIFF.FIFFV_STIM_CH: "stim",
    FIFF.FIFFV_BIO_CH: "bio",
    FIFF.FIFFV_EOG_CH: "eog",
    FIFF.FIFFV_REF_MEG_CH: "ref_meg",
    FIFF.FIFFV_EMG_CH: "emg",
    FIFF.FIFFV_ECG_CH: "ecg",
    FIFF.FIFFV_MISC_CH: "misc",
    FIFF.FIFFV_RESP_CH: "resp",
    FIFF.FIFFV_SEEG_CH: "seeg",
    FIFF.FIFFV_DBS_CH: "dbs",
    FIFF.FIFFV_ECOG_CH: "ecog",
    FIFF.FIFFV_FNIRS_CH: "fnirs",
}


def channel_type_of(ch: dict) -> str | None:
    """Channel type of one ``chs_info`` dict, whichever dialect wrote it.

    braindecode meets three dialects: hand-written dicts with a string
    ``ch_type``, synthetic dicts with a string ``kind``, and real MNE
    ``info["chs"]`` dicts with no ``ch_type`` and a FIFF-int ``kind``.
    Complete MNE dicts (``coil_type`` and ``unit`` present) go through
    :func:`mne.channel_type`, so MEG coils split into ``mag``/``grad``
    and ``eeg``/``csd`` by unit; incomplete int dicts fall back to the
    plain FIFF kind name. Missing or unresolvable kinds give ``None``.

    Parameters
    ----------
    ch : dict
        One channel dict, as in ``raw.info["chs"]``.

    Returns
    -------
    str or None
        Lowercase MNE channel-type name (``"eeg"``, ``"eog"``, ...).
    """
    if "ch_type" in ch:
        ch_type = ch["ch_type"]
        return ch_type.lower() if isinstance(ch_type, str) else None
    kind = ch.get("kind")
    if kind is None or isinstance(kind, str):
        return kind.lower() if isinstance(kind, str) else None
    if "coil_type" in ch and "unit" in ch:
        return mne.channel_type({"chs": [ch]}, 0)
    return _FIFF_KIND_NAMES.get(int(kind))


def resolve_montage_name(name: str) -> str:
    """Return the current MNE name for a standard montage.

    Parameters
    ----------
    name : str
        A standard montage name. The legacy ``standard_*`` names that MNE
        1.13 renamed to ``colin27_*`` are also accepted.

    Returns
    -------
    str
        The corresponding MNE montage name, with the ``colin27_*`` name used
        for each renamed montage.
    """
    return _RENAMED_STANDARD_MONTAGES.get(name, name)


def _looks_like_channel_mask(tensor):
    """Tell the channel mask from channel positions in an extended batch.

    ``pad_channels_collate`` emits the mask as a boolean tensor and the
    positions as float; keying on the boolean dtype avoids misclassifying a 2D
    position array as a mask. Accepts both torch and NumPy boolean dtypes.
    """
    dtype = getattr(tensor, "dtype", None)
    return dtype == torch.bool or getattr(dtype, "kind", None) == "b"


def _prepare_signal(x):
    """Apply the loader's signal cast and report whether to cast targets."""
    if isinstance(x, dict):
        if hasattr(x["x"], "type"):
            x["x"] = x["x"].type(torch.float32)
        return x, True
    if hasattr(x, "type"):
        return x.type(torch.float32), True
    return x, False


class ThrowAwayIndexLoader(object):
    def __init__(self, net: Any, loader: Iterable, is_regression: bool) -> None:
        self.net = net
        self.loader = loader
        self.last_i = None
        self.is_regression = is_regression
        self._forward_params = None

    def _forward_kwargs(self, signal, extras):
        """Name the signal and the extras of an extended batch for the forward.

        The signal goes to the first ``forward`` parameter (``x`` on registered
        models). ``pos`` and ``ch_mask`` go under these names only, and only to
        a ``forward`` that takes them.
        """
        module = self.net.module_
        if self._forward_params is None:
            self._forward_params = inspect.signature(module.forward).parameters
            # a channel_strategy wraps forward as (*args, **kwargs): name the
            # signal after the class forward's first input
            self._signal_name = next(
                n
                for n in inspect.signature(type(module).forward).parameters
                if n != "self"
            )
        params, signal_name = self._forward_params, self._signal_name
        has_channel_layer = getattr(module, "channel_layer", None) is not None
        any_kwarg = any(p.kind is p.VAR_KEYWORD for p in params.values())
        hints = {
            "ch_mask": "this model needs a constant channel count; do not use "
            "pad_channels_collate",
            "pos": "disable channel positions with set_return_ch_pos(False)",
        }
        for name in extras:
            if not (
                any_kwarg
                or name in params
                or (has_channel_layer and name in ("ch_mask", "pos"))
            ):
                raise ValueError(
                    f"{type(module).__name__}.forward takes no {name}: {hints[name]}."
                )
        return {signal_name: signal, **extras}

    def _cast_target(self, target):
        """Float32 for regression and floating targets, int64 otherwise.

        Floats stay floats here: ``EEGClassifier.get_loss`` tells class
        probabilities from class indices stored as floats by their shape.
        """
        if self.is_regression or target.is_floating_point():
            return target.float()
        return target.long()

    def __iter__(
        self,
    ) -> Iterator:
        normal_iter = self.loader.__iter__()
        for batch in normal_iter:
            extras = {}
            if len(batch) == 3:
                x, y, i = batch
                # Store for scoring callbacks
                self.net._last_window_inds_ = i
            elif len(batch) > 3:
                # Extended batch produced by ``return_ch_pos`` /
                # ``pad_channels_collate``:
                #   (X, y, crop_inds, [ch_pos], [ch_mask]).
                # Routed to the module as a dict; skorch calls ``module_(**x)``.
                x, y, i = batch[0], batch[1], batch[2]
                self.net._last_window_inds_ = i
                for extra in batch[3:]:
                    name = "ch_mask" if _looks_like_channel_mask(extra) else "pos"
                    extras[name] = extra
            else:
                x, y = batch
                self.net._last_window_inds_ = None

            # TODO: should be on dataset side
            x, cast_target = _prepare_signal(x)
            if extras:
                x = self._forward_kwargs(x, extras)
            if cast_target:
                if isinstance(y, (tuple, list)) and len(y) == 3:
                    y_a, y_b, lam = y
                    y = self._cast_target(y_a), self._cast_target(y_b), lam.float()
                elif torch.is_tensor(y):
                    y = self._cast_target(y)
            yield x, y


def update_estimator_docstring(base_class: type, docstring: str) -> str:
    filtered_doc = base_class.__doc__.replace(" : ", ": ")
    # remove the descriptions that the braindecode docstring gives instead
    for name in ("callbacks:", "compile:"):
        idx = filtered_doc.find(name)
        idx_end = idx + filtered_doc[idx:].find("\n\n")
        filtered_doc = filtered_doc[:idx] + filtered_doc[idx_end + 6 :]
    splitted = docstring.split("Parameters\n    ----------\n    ")
    out_docstring = (
        splitted[0]
        + filtered_doc[
            filtered_doc.find("Parameters") : filtered_doc.find("Attributes")
        ]
        + splitted[1]
        + filtered_doc[filtered_doc.find("Attributes") :]
    )
    return out_docstring


def _clean_docstring_sections(doc, remove_sections=("References",)):
    """Remove numpydoc-style sections that cause Sphinx build errors.

    Numpydoc renders section headers as ``.. rubric::`` directives.
    When the section body contains indented RST directives (e.g.
    ``.. footbibliography::`` or ``.. [citation]``), Sphinx errors
    because rubric does not accept body content.  Stripping these
    sections from the *raw* docstring prevents numpydoc from
    generating the problematic output.
    """
    if not doc:
        return doc or ""

    for section in remove_sections:
        # Match the section header + underline + body lines that follow.
        # The body stops at the next numpydoc section (an optionally-indented
        # word line followed by a dashes-only underline) or at end-of-string.
        doc = re.sub(
            rf"(\n[ \t]*){re.escape(section)}\n[ \t]*-+\n"
            r"(?:(?![ \t]*\w[^\n]*\n[ \t]*-+)(?:[ \t]+[^\n]*\n|[ \t]*\n))*",
            r"\1",
            doc,
        )
    return doc


def _update_moabb_docstring(base_class, docstring):
    base_doc = base_class.__doc__
    if base_doc is None:
        return docstring
    sections = ["References", "Notes"]
    if "Parameters" in docstring:
        sections.extend(["Parameters", "See Also", "Examples"])
    base_doc = _clean_docstring_sections(base_doc, remove_sections=tuple(sections))
    # Strip dangling citation references (e.g. ``[1]_``) whose definitions
    # were in the removed References section.
    base_doc = re.sub(r"\s*\[\d+\]_", "", base_doc)
    out_docstring = base_doc + f"\n\n{docstring}"
    return out_docstring


def read_all_file_names(directory: str, extension: str) -> list[str]:
    """Read all files with specified extension from given path and sorts them.

    based on a given sorting key.

    .. deprecated:: 2.1
        It has no user in braindecode and will be removed in 2.2.

    Parameters
    ----------
    directory : str
        Parent directory to be searched for files of the specified type.
    extension : str
        File extension, i.e. ".edf" or ".txt".

    Returns
    -------
    file_paths : list(str)
        List of all files found in (sub)directories of path.
    """
    _warn_orphaned_api("read_all_file_names")
    assert extension.startswith(".")
    file_paths = glob.glob(directory + "**/*" + extension, recursive=True)
    assert len(file_paths) > 0, (
        f"something went wrong. Found no {extension} files in {directory}"
    )
    return file_paths
