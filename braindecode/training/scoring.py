# Authors: Maciej Sliwowski <maciek.sliwowski@gmail.com>
#          Robin Tibor Schirrmeister <robintibor@gmail.com>
#          Alexandre Gramfort <alexandre.gramfort@inria.fr>
#          Lukas Gemein <l.gemein@gmail.com>
#          Mohammed Fattouh <mo.fattouh@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#          Aayushya Patel <67443596+ptlnextdoor@users.noreply.github.com>
#
# License: BSD-3

import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from functools import partial
from itertools import tee
from operator import itemgetter
from typing import Any, NamedTuple

import numpy as np
import torch
from skorch.callbacks.scoring import EpochScoring
from skorch.dataset import unpack_data
from skorch.utils import to_numpy
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ._trial_aggregation import _iter_trial_pred_chunks, iter_trial_preds


def trial_preds_from_window_preds(
    preds: Sequence[np.ndarray],
    i_window_in_trials: int,
    i_stop_in_trials: Sequence[int],
) -> list[np.ndarray]:
    """
    Assigning window predictions to trials  while removing duplicate
    predictions.

    Parameters
    ----------
    preds: list of ndarrays (at least 2darrays)
        List of window predictions, in each window prediction
         time is in axis=1
    i_window_in_trials: list
        Index/number of window in trial
    i_stop_in_trials: list
        stop position of window in trial

    Returns
    -------
    preds_per_trial: list of ndarrays
        Predictions in each trial, duplicates removed

    """
    assert len(preds) == len(i_window_in_trials) == len(i_stop_in_trials), (
        f"{len(preds)}, {len(i_window_in_trials)}, {len(i_stop_in_trials)}"
    )
    return list(iter_trial_preds(preds, i_window_in_trials, i_stop_in_trials))


def _cached_forward_iter(y_preds, default_device, *args, device=None, **kwargs):
    target_device = default_device if device is None else device
    for yp in y_preds:
        yield yp.to(device=target_device)


def _restore_training_modes(modes):
    for child, training in modes:
        child.training = training


@contextmanager
def _cache_net_forward_iter(net, use_caching, y_preds):
    """Caching context for ``skorch.NeuralNet`` instance.
    Returns a modified version of the net whose ``forward_iter``
    method will subsequently return cached predictions. Leaving the
    context will undo the overwrite of the ``forward_iter`` method.
    """
    if not use_caching:
        yield net
        return
    net.forward_iter = partial(_cached_forward_iter, iter(y_preds), net.device)
    try:
        yield net
    finally:
        # By setting net.forward_iter we define an attribute
        # `forward_iter` that precedes the bound method
        # `forward_iter`. By deleting the entry from the attribute
        # dict we undo this.
        del net.__dict__["forward_iter"]


class CroppedTrialEpochScoring(EpochScoring):
    """
    Class to compute scores for trials from a model that predicts (super)crops.

    Window indices identify overlapping windows belonging to the same trial.
    Without indices (for example, numpy input), each example is a separate
    trial: average its temporal predictions, never combine different examples.
    """

    # XXX needs a docstring !!!

    def __init__(
        self,
        scoring: str | Callable,
        lower_is_better: bool = True,
        on_train: bool = False,
        name: str | None = None,
        target_extractor: Callable = to_numpy,
        use_caching: bool = True,
    ) -> None:
        super().__init__(
            scoring=scoring,
            lower_is_better=lower_is_better,
            on_train=on_train,
            name=name,
            target_extractor=target_extractor,
            use_caching=use_caching,
        )
        if not self.on_train:
            self.window_inds_ = []

    def _initialize_cache(self):
        super()._initialize_cache()
        self.crops_to_trials_computed = False
        self.y_trues_ = []
        self.y_preds_ = []
        if not self.on_train:
            self.window_inds_ = []

    def on_batch_end(
        self,
        net: Any,
        batch: Sequence,
        y_pred: torch.Tensor,
        training: bool,
        **kwargs: Any,
    ) -> None:
        # Skorch saves the predictions without moving them from GPU
        # https://github.com/skorch-dev/skorch/blob/fe71e3d55a4ae5f5f94ef7bdfc00fca3b3fd267f/skorch/callbacks/scoring.py#L385
        # This can cause memory issues in case of a large number of predictions
        # Therefore here we move them to CPU already
        super().on_batch_end(net, batch, y_pred, training, **kwargs)
        if self.use_caching and training == self.on_train:
            self.y_preds_[-1] = self.y_preds_[-1].cpu()

    def on_epoch_end(
        self, net: Any, dataset_train: Dataset, dataset_valid: Dataset, **kwargs: Any
    ) -> None:
        assert self.use_caching
        if not self.crops_to_trials_computed:
            if self.on_train:
                # Prevent that rng state of torch is changed by
                # creation+usage of iterator
                rng_state = torch.random.get_rng_state()
                pred_results = net.predict_with_window_inds_and_ys(dataset_train)
                torch.random.set_rng_state(rng_state)
            else:
                pred_results = {}
                pred_results["i_window_in_trials"] = (
                    np.concatenate([i[0].cpu().numpy() for i in self.window_inds_])
                    if self.window_inds_
                    else None
                )
                pred_results["i_window_stops"] = (
                    np.concatenate([i[2].cpu().numpy() for i in self.window_inds_])
                    if self.window_inds_
                    else None
                )
                pred_results["preds"] = np.concatenate(
                    [y_pred.cpu().numpy() for y_pred in self.y_preds_]
                )
                pred_results["window_ys"] = np.concatenate(
                    [y.cpu().numpy() for y in self.y_trues_]
                )

            if pred_results["i_window_in_trials"] is None:
                trial_ys = pred_results["window_ys"]
                trial_preds = pred_results["preds"]
            else:
                # A new trial starts
                # when the index of the window in trials
                # does not increment by 1
                # Add dummy infinity at start
                window_0_per_trial_mask = (
                    np.diff(pred_results["i_window_in_trials"], prepend=[np.inf]) != 1
                )
                trial_ys = pred_results["window_ys"][window_0_per_trial_mask]
                trial_preds = trial_preds_from_window_preds(
                    pred_results["preds"],
                    pred_results["i_window_in_trials"],
                    pred_results["i_window_stops"],
                )

            # Average across the timesteps of each trial so we have per-trial
            # predictions already, these will be just passed through the forward
            # method of the classifier/regressor to the skorch scoring function.
            # trial_preds is a list, each item is a 2d array classes x time
            y_preds_per_trial = np.array([np.mean(p, axis=1) for p in trial_preds])
            # Move into format expected by skorch (list of torch tensors)
            y_preds_per_trial = [torch.tensor(y_preds_per_trial)]

            # Store the computed trial preds for all Cropped Callbacks
            # that are also on same set
            cbs = net.callbacks_
            epoch_cbs = [
                cb
                for name, cb in cbs
                if isinstance(cb, CroppedTrialEpochScoring)
                and (cb.on_train == self.on_train)
            ]
            for cb in epoch_cbs:
                cb.y_preds_ = y_preds_per_trial
                cb.y_trues_ = trial_ys
                cb.crops_to_trials_computed = True

        dataset = dataset_train if self.on_train else dataset_valid

        with _cache_net_forward_iter(
            net, self.use_caching, self.y_preds_
        ) as cached_net:
            current_score = self._scoring(cached_net, dataset, self.y_trues_)
        self._record_score(net.history, current_score)


class CroppedTimeSeriesEpochScoring(CroppedTrialEpochScoring):
    """
    Class to compute scores for trials from a model that predicts (super)crops with
    time series target.
    """

    def on_epoch_end(
        self, net: Any, dataset_train: Dataset, dataset_valid: Dataset, **kwargs: Any
    ) -> None:
        assert self.use_caching
        if not self.crops_to_trials_computed:
            if self.on_train:
                # Prevent that rng state of torch is changed by
                # creation+usage of iterator
                rng_state = torch.random.get_rng_state()
                pred_results = net.predict_with_window_inds_and_ys(dataset_train)
                torch.random.set_rng_state(rng_state)
            else:
                pred_results = {}
                pred_results["i_window_in_trials"] = np.concatenate(
                    [i[0].cpu().numpy() for i in self.window_inds_]
                )
                pred_results["i_window_stops"] = np.concatenate(
                    [i[2].cpu().numpy() for i in self.window_inds_]
                )
                pred_results["preds"] = np.concatenate(
                    [y_pred.cpu().numpy() for y_pred in self.y_preds_]
                )
                pred_results["window_ys"] = np.concatenate(
                    [y.cpu().numpy() for y in self.y_trues_]
                )

            num_preds = pred_results["preds"][-1].shape[-1]
            # slice the targets to fit preds shape
            pred_results["window_ys"] = [
                targets[:, -num_preds:] for targets in pred_results["window_ys"]
            ]

            trial_preds = trial_preds_from_window_preds(
                pred_results["preds"],
                pred_results["i_window_in_trials"],
                pred_results["i_window_stops"],
            )

            trial_ys = trial_preds_from_window_preds(
                pred_results["window_ys"],
                pred_results["i_window_in_trials"],
                pred_results["i_window_stops"],
            )

            # the output is a list of predictions/targets per trial where each item is a
            # timeseries of predictions/targets of shape (n_classes x timesteps)

            # mask NaNs form targets
            preds = np.hstack(trial_preds)  # n_classes x timesteps in all trials
            targets = np.hstack(trial_ys)
            # create valid targets mask
            mask = ~np.isnan(targets)
            # select valid targets that have a matching predictions
            masked_targets = targets[mask]
            # For classification there is only one row in targets and n_classes rows in preds
            if mask.shape[0] != preds.shape[0]:
                masked_preds = preds[:, mask[0, :]]
            else:
                masked_preds = preds[mask]

            # Store the computed trial preds for all Cropped Callbacks
            # that are also on same set
            cbs = net.callbacks_
            epoch_cbs = [
                cb
                for name, cb in cbs
                if isinstance(cb, CroppedTimeSeriesEpochScoring)
                and (cb.on_train == self.on_train)
            ]
            masked_preds = [torch.tensor(masked_preds.T)]
            for cb in epoch_cbs:
                cb.y_preds_ = masked_preds
                cb.y_trues_ = masked_targets.T
                cb.crops_to_trials_computed = True

        dataset = dataset_train if self.on_train else dataset_valid

        with _cache_net_forward_iter(
            net, self.use_caching, self.y_preds_
        ) as cached_net:
            current_score = self._scoring(cached_net, dataset, self.y_trues_)
        self._record_score(net.history, current_score)


class PostEpochTrainScoring(EpochScoring):
    """
    Epoch Scoring class that recomputes predictions after the epoch
    on the training in validation mode.

    Note: For unknown reasons, this affects global random generator and
    therefore all results may change slightly if you add this scoring callback.

    Parameters
    ----------
    scoring : None, str, or callable (default=None)
      If None, use the ``score`` method of the model. If str, it
      should be a valid sklearn scorer (e.g. "f1", "accuracy"). If a
      callable, it should have the signature (model, X, y), and it
      should return a scalar. This works analogously to the
      ``scoring`` parameter in sklearn's ``GridSearchCV`` et al.
    lower_is_better : bool (default=True)
      Whether lower scores should be considered better or worse.
    name : str or None (default=None)
      If not an explicit string, tries to infer the name from the
      ``scoring`` argument.
    target_extractor : callable (default=to_numpy)
      This is called on y before it is passed to scoring.
    """

    def __init__(
        self,
        scoring: str | Callable,
        lower_is_better: bool = True,
        name: str | None = None,
        target_extractor: Callable = to_numpy,
    ) -> None:
        super().__init__(
            scoring=scoring,
            lower_is_better=lower_is_better,
            on_train=True,
            name=name,
            target_extractor=target_extractor,
            use_caching=False,
        )

    def on_epoch_end(
        self, net: Any, dataset_train: Dataset, dataset_valid: Dataset, **kwargs: Any
    ) -> None:
        if len(self.y_preds_) == 0:
            dataset = net.get_dataset(dataset_train)
            # Prevent that rng state of torch is changed by
            # creation+usage of iterator
            # Unfortunatenly calling __iter__() of a pytorch
            # DataLoader will change the random state
            # Note line below setting rng state back
            rng_state = torch.random.get_rng_state()
            try:
                iterator = net.get_iterator(dataset, training=False)
                y_preds = []
                y_test = []
                for batch in iterator:
                    _, batch_y = unpack_data(batch)
                    yp = net.evaluation_step(batch, training=False)
                    yp = yp.to(device="cpu")
                    y_test.append(self.target_extractor(batch_y))
                    y_preds.append(yp)
                y_test = np.concatenate(y_test)
            finally:
                torch.random.set_rng_state(rng_state)

            # Adding the recomputed preds to all other
            # instances of PostEpochTrainScoring of this
            # Skorch-Net (NeuralNet, BraindecodeClassifier etc.)
            # (They will be reinitialized to empty lists by skorch
            # each epoch)
            cbs = net.callbacks_
            epoch_cbs = [
                cb for name, cb in cbs if isinstance(cb, PostEpochTrainScoring)
            ]
            for cb in epoch_cbs:
                cb.y_preds_ = y_preds
                cb.y_trues_ = y_test
        # y pred should be same as self.y_preds_
        # Unclear if this also leads to any
        # random generator call?
        with _cache_net_forward_iter(
            net, use_caching=True, y_preds=self.y_preds_
        ) as cached_net:
            current_score = self._scoring(cached_net, dataset_train, self.y_trues_)
        self._record_score(net.history, current_score)


def predict_trials(
    module: nn.Module,
    dataset: Dataset,
    return_targets: bool = True,
    batch_size: int = 1,
    num_workers: int = 0,
    *,
    loader_kwargs: dict[str, Any] | None = None,
) -> (
    np.ndarray
    | list[np.ndarray]
    | tuple[np.ndarray | list[np.ndarray], np.ndarray | list[np.ndarray]]
):
    """Create trialwise predictions and optionally also return trialwise
    targets from a cropped dataset given a module.

    Parameters
    ----------
    module: torch.nn.Module
        A pytorch model implementing forward.
    dataset: braindecode.datasets.BaseConcatDataset
        A braindecode dataset to be predicted.
    return_targets: bool
        If True, additionally returns the trial targets.
    batch_size: int
        The batch size used to iterate the dataset.
    num_workers: int
        Number of workers used in DataLoader to iterate the dataset.
    loader_kwargs: dict | None
        DataLoader overrides, as in :func:`iter_trial_predictions`.

    Returns
    -------
        trial_predictions: np.ndarray | list of np.ndarray
            3-dimensional array (n_trials x n_classes x n_predictions), where
            the number of predictions depend on the chosen window size and the
            receptive field of the network. If trials have different lengths,
            a list with one (n_classes x n_predictions) array per trial.
        trial_targets : np.ndarray | list of np.ndarray
            Ground-truth targets from the dataset. Only returned when
            ``return_targets=True``. An ``np.ndarray`` with a leading trial
            dimension: ``(n_trials,)`` for scalar targets, with further
            dimensions for multi-value or equal-length sequence targets. If
            trial lengths differ, a list with one target array per trial.

    Notes
    -----
    Collects :func:`iter_trial_predictions` and, unlike it, leaves the module in
    eval mode. It keeps every trial in memory; for long trials, use
    :func:`iter_trial_prediction_chunks`.
    """
    module.eval()
    trials = iter_trial_predictions(
        module,
        dataset,
        return_targets,
        batch_size,
        num_workers,
        loader_kwargs=loader_kwargs,
    )
    if return_targets:
        predictions, targets = zip(*trials, strict=True)
        return _stack_trials(list(predictions)), _stack_trials(list(targets))
    return _stack_trials(list(trials))


def _trial_prediction_loader(dataset, batch_size, num_workers, loader_kwargs):
    """Construct a chronological loader; never inherit unrelated net settings."""
    options = {"batch_size": batch_size, "num_workers": num_workers}
    options.update(loader_kwargs or {})
    unsupported = set(options) - {
        "batch_size",
        "num_workers",
        "pin_memory",
        "persistent_workers",
        "prefetch_factor",
        "worker_init_fn",
        "generator",
    }
    if unsupported:
        raise ValueError(
            "Unsupported cropped prediction loader_kwargs: "
            + ", ".join(sorted(unsupported))
        )
    # Automatic batching is required for the window/metadata shape contract.
    if options["batch_size"] is None:
        raise ValueError("batch_size must be a positive integer, not None")
    return DataLoader(dataset=dataset, shuffle=False, **options)


def _iter_prediction_windows(module, loader, return_targets):
    """Yield rows of one predicted batch at a time; own the loader lifecycle."""
    device = next(module.parameters()).device
    batches = iter(loader)
    multiple_windows = False
    try:
        for batch in batches:
            if len(batch) > 3:
                raise ValueError(
                    "Cropped trial prediction does not support channel positions; "
                    "disable return_ch_pos (set_return_ch_pos(False)) for cropped "
                    "evaluation."
                )
            X, y, ind = batch
            # Keep no_grad local to forward: callers must not inherit it at yield.
            with torch.no_grad():
                predictions = module(X.to(device)).cpu().numpy().astype(np.float32)
            targets = y.cpu().numpy().astype(np.float32) if return_targets else None
            del batch, X, y
            for row, window, stop in zip(
                range(len(predictions)), ind[0], ind[2], strict=True
            ):
                multiple_windows |= bool(window != 0)
                yield (
                    predictions[row],
                    (targets[row] if return_targets else None),
                    int(window),
                    int(stop),
                )
        if not multiple_windows:
            warnings.warn(
                "This function was designed to predict trials from "
                "cropped datasets, which typically have multiple compute "
                "windows per trial. The given dataset has exactly one "
                "window per trial."
            )
    finally:
        # DataLoader has no public close; this also closes persistent workers.
        # Single-process iterators do not expose the shutdown hook.
        shutdown = getattr(batches, "_shutdown_workers", None)
        if shutdown is not None:
            shutdown()


def iter_trial_predictions(
    module: nn.Module,
    dataset: Dataset,
    return_targets: bool = True,
    batch_size: int = 1,
    num_workers: int = 0,
    *,
    loader_kwargs: dict[str, Any] | None = None,
) -> Iterator:
    """Yield cropped predictions, or ``(prediction, target)`` pairs, trial by trial.

    Parameters
    ----------
    module : torch.nn.Module
        Model implementing forward, for example the ``module_`` of a fitted
        :class:`~braindecode.EEGClassifier` or :class:`~braindecode.EEGRegressor`.
        It runs in eval mode without gradients; the mode of every submodule is
        restored on exhaustion, error or ``close()``.
    dataset : torch.utils.data.Dataset
        Chronological cropped windows with targets and window indices. Items
        with channel positions raise a ``ValueError``; call
        ``set_return_ch_pos(False)`` on the dataset first.
    return_targets : bool
        If True, yield ``(prediction, target)`` pairs.
    batch_size : int
        DataLoader batch size.
    num_workers : int
        DataLoader workers.
    loader_kwargs : dict | None
        DataLoader overrides. Only ``batch_size``, ``num_workers``,
        ``pin_memory``, ``persistent_workers``, ``prefetch_factor``,
        ``worker_init_fn`` and ``generator`` are accepted, and they replace the
        arguments of the same name. Other keys, such as ``shuffle``,
        ``sampler``, ``drop_last`` or ``collate_fn``, and ``batch_size=None``
        raise a ``ValueError``, because the reconstruction needs batches of
        windows in recording order.

    Yields
    ------
    prediction : np.ndarray or tuple of np.ndarray
        Float32 prediction of one trial, ``(n_outputs, n_predictions)``, or a
        pair with its float32 target: the first window's target for scalar and
        vector targets, the overlap-reconstructed target for time targets
        (two or more dimensions per window).

    Notes
    -----
    The iterator is lazy. On the first ``next()``, it records the training flag
    of every submodule and puts the module in eval mode. Exhaustion, an error
    or ``close()`` shuts down the loader workers and restores the flags. Only
    the forward runs under ``torch.no_grad``; the code that reads the items
    keeps its own gradient mode. Do not train the module while the iterator is
    suspended.

    Memory holds one trial, the loader batches and one window of lookahead, not
    the completed trials. It still grows with the trial length; use
    :func:`iter_trial_prediction_chunks` to bound a long trial. The bound holds
    only if each item is dropped after use, and ``list()`` keeps them all.

    A ``break`` does not close the iterator. Wrap an early exit in
    :func:`contextlib.closing`, as in the example of
    :func:`iter_trial_prediction_chunks`. The tutorial section
    :ref:`cropped-inference` runs the three trial functions on a trained model.
    """
    return _iter_trial_outputs(
        module, dataset, None, return_targets, batch_size, num_workers, loader_kwargs
    )


class TrialPredictionChunk(NamedTuple):
    """One chunk yielded by :func:`iter_trial_prediction_chunks`.

    Attributes
    ----------
    trial_index : int
        Zero-based trial index.
    prediction_start : int
        Zero-based offset of the chunk in the trial's reconstructed predictions,
        not an EEG sample index.
    prediction : np.ndarray
        Float32 array of shape ``(n_outputs, n_predictions_in_chunk)``.
    target : np.ndarray | None
        The trial's scalar or vector target (its first window's, repeated in
        every chunk), this chunk of its time target, or None when targets are
        not requested.
    """

    trial_index: int
    prediction_start: int
    prediction: np.ndarray
    target: np.ndarray | None


def iter_trial_prediction_chunks(
    module: nn.Module,
    dataset: Dataset,
    *,
    windows_per_chunk: int,
    return_targets: bool = True,
    batch_size: int = 1,
    num_workers: int = 0,
    loader_kwargs: dict[str, Any] | None = None,
) -> Iterator:
    """Yield predictions in chunks of at most ``windows_per_chunk`` windows.

    Takes the arguments of :func:`iter_trial_predictions` and has the same
    lifecycle. A chunk never spans two trials and overlap removal carries
    across chunks, so concatenating a trial's chunks along axis 1 gives its
    :func:`iter_trial_predictions` output exactly, for the predictions and for
    time targets. Memory holds one chunk, the loader batches and one window of
    lookahead, so it does not depend on the trial length.

    Parameters
    ----------
    windows_per_chunk : int
        Maximum number of source windows per chunk.
    module, dataset, return_targets, batch_size, num_workers, loader_kwargs
        As in :func:`iter_trial_predictions`.

    Yields
    ------
    chunk : TrialPredictionChunk

    Examples
    --------
    Read the first chunk of a two-window trial and stop.
    :func:`contextlib.closing` closes the iterator at the end of the block,
    which gives the model back its training mode.

    >>> import torch
    >>> from contextlib import closing
    >>> from braindecode.training import iter_trial_prediction_chunks
    >>> model = torch.nn.Conv1d(1, 1, kernel_size=1, bias=False)
    >>> _ = model.train()
    >>> windows = [(torch.ones(1, 4), 7, (i, 4 * i, 4 * (i + 1))) for i in range(2)]
    >>> with closing(
    ...     iter_trial_prediction_chunks(
    ...         model,
    ...         windows,
    ...         windows_per_chunk=1,
    ...         return_targets=False,
    ...     )
    ... ) as chunks:
    ...     chunk = next(chunks)
    ...     print(
    ...         chunk.trial_index,
    ...         chunk.prediction_start,
    ...         chunk.prediction.shape,
    ...         chunk.target,
    ...         model.training,
    ...     )
    ...
    0 0 (1, 4) None False
    >>> model.training
    True
    """
    if windows_per_chunk is None:
        raise ValueError("windows_per_chunk must be a positive integer")
    return _iter_trial_outputs(
        module,
        dataset,
        windows_per_chunk,
        return_targets,
        batch_size,
        num_workers,
        loader_kwargs,
    )


def _iter_trial_outputs(
    module,
    dataset,
    windows_per_chunk,
    return_targets,
    batch_size,
    num_workers,
    loader_kwargs,
):
    """Yield whole trials (``windows_per_chunk=None``) or chunk records."""
    loader = _trial_prediction_loader(dataset, batch_size, num_workers, loader_kwargs)
    modes = [(child, child.training) for child in module.modules()]
    # Callbacks run last-in first-out, each one even if an earlier one raises.
    with ExitStack() as cleanup:
        cleanup.callback(_restore_training_modes, modes)

        rows = _iter_prediction_windows(module, loader, return_targets)
        cleanup.callback(rows.close)
        module.eval()
        pred_rows = rows
        if return_targets:
            pred_rows, target_rows = tee(rows)
            targets = _iter_chunk_targets(target_rows, windows_per_chunk)
            cleanup.callback(targets.close)
            # An unadvanced tee cursor would keep every row read after it.
            del target_rows
        predictions = _iter_trial_pred_chunks(
            ((row[0], row[2], row[3]) for row in pred_rows), windows_per_chunk
        )
        cleanup.callback(predictions.close)
        del pred_rows
        for trial, start, prediction in predictions:
            target = next(targets) if return_targets else None
            if windows_per_chunk is not None:
                yield TrialPredictionChunk(trial, start, prediction, target)
            elif return_targets:
                yield prediction, target
            else:
                yield prediction
            # Release this output before computing the next one.
            del prediction, target


def _prepend_first(first, remaining):
    """Prepend one row, releasing it before advancing the remaining source."""
    yield first
    del first
    yield from remaining


def _iter_chunk_targets(rows, limit):
    """Yield the target of each prediction chunk.

    Time targets (``ndim >= 2``) are reconstructed like predictions. Scalar and
    vector targets repeat the trial's first-window target in each chunk.
    """
    first = next(rows)
    is_time = first[1].ndim >= 2
    rows = _prepend_first(first, rows)
    del first
    if is_time:
        chunks = _iter_trial_pred_chunks(((r[1], r[2], r[3]) for r in rows), limit)
        yield from map(itemgetter(2), chunks)
        return
    # Same partition as the predictions: a chunk ends after `limit` windows or
    # when the next trial starts.
    first, previous_window, count = None, -1, 0
    for _, target, window, _ in rows:
        if first is None or window != previous_window + 1:
            if count:
                yield first.copy()
            first, count = target, 0
        previous_window = window
        count += 1
        if count == limit:
            yield first.copy()
            count = 0
    if count:
        yield first.copy()


def _stack_trials(per_trial):
    """Stack equal-length trials into one array; keep variable-length trials a list."""
    if len({trial.shape for trial in per_trial}) <= 1:
        return np.array(per_trial)
    return per_trial


def f1_event(
    pred_events: Sequence[tuple[float, ...]],
    gt_events: Sequence[tuple[float, ...]],
    iou_threshold: float = 0.5,
) -> float:
    """COCO-style greedy event F1: TP requires IoU > threshold AND class match.

    Inputs are lists of ``(start, end, class[, conf])`` tuples with class in
    ``1..n_classes-1`` (CLASS-0 CONTRACT: callers never pass class 0 -- decoded
    detections skip ``argmax == 0`` and the target builder never stores class 0).
    """
    matched_gt = set()
    tp = 0
    preds = sorted(
        pred_events, key=lambda ev: ev[3] if len(ev) > 3 else 1.0, reverse=True
    )
    for ev in preds:
        ps, pe, pc = ev[0], ev[1], int(ev[2])
        best_iou, best_j = 0.0, -1
        for j, (gs, ge, gc) in enumerate(gt_events):
            if j in matched_gt or int(gc) != pc:
                continue
            inter = max(0.0, min(pe, ge) - max(ps, gs))
            union = (pe - ps) + (ge - gs) - inter
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou > iou_threshold and best_j >= 0:
            matched_gt.add(best_j)
            tp += 1
    fp = len(pred_events) - tp
    fn = len(gt_events) - tp
    if tp == 0:
        # Nothing to detect and nothing predicted is trivially perfect (F1=1.0);
        # 0.0 only when one side has events the other does not.
        if not pred_events and not gt_events:
            return 1.0
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def _szcore_events(events, name, max_event_duration, min_gap):
    """Validate ``(onset, offset)`` rows, merge close events, split long ones."""
    events = np.asarray(events, dtype=float)
    if events.size == 0:
        events = events.reshape(0, 2)
    if events.ndim != 2 or events.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n_events, 2), got {events.shape}.")
    if (events[:, 1] < events[:, 0]).any():
        raise ValueError(f"{name} has an event whose offset is before its onset.")
    merged = []
    for onset, offset in sorted(events.tolist()):
        if merged and onset - merged[-1][1] < min_gap:
            merged[-1][1] = max(merged[-1][1], offset)
        else:
            merged.append([onset, offset])
    split = []
    for onset, offset in merged:
        while offset - onset > max_event_duration:
            split.append((onset, onset + max_event_duration))
            onset += max_event_duration
        split.append((onset, offset))
    return split


def szcore_event_scores(
    reference: np.ndarray,
    hypothesis: Any,
    recording_duration: float,
    *,
    tolerance_start: float = 30.0,
    tolerance_end: float = 60.0,
    min_overlap: float = 0.0,
    max_event_duration: float = 300.0,
    min_duration_between_events: float = 90.0,
) -> dict[str, float]:
    """SzCORE event-based seizure scoring of one recording.

    Events closer than ``min_duration_between_events`` are merged, then events
    longer than ``max_event_duration`` are split into pieces that count as
    separate events. A reference event is detected (true positive) when the
    hypothesis overlaps it, extended by ``tolerance_start`` seconds before and
    ``tolerance_end`` seconds after, by more than ``min_overlap`` of that
    window. A hypothesis event that touches no detected window is a false
    positive. The defaults are those of the SzCORE framework
    :footcite:`Dan2025`, and the result matches ``timescoring`` 0.0.7, its
    reference implementation, for sorted, non-overlapping events. Time is
    sampled at 10 Hz.

    Parameters
    ----------
    reference : array-like of shape (n_events, 2)
        Annotated seizures as ``(onset, offset)`` in seconds. May be empty.
    hypothesis : array-like of shape (n_events, 2)
        Predicted seizures as ``(onset, offset)`` in seconds. May be empty.
    recording_duration : float
        Length of the recording in seconds, the time base of the false-alarm
        rates. Events are clipped to it; a hypothesis event that starts after
        it still counts as a false positive, as in ``timescoring``.
    tolerance_start : float
        Seconds before a reference event in which a detection still counts.
    tolerance_end : float
        Seconds after a reference event in which a detection still counts.
    min_overlap : float
        Fraction of the tolerance window the hypothesis must cover, in [0, 1).
    max_event_duration : float
        Events longer than this many seconds are split.
    min_duration_between_events : float
        Events less than this many seconds apart are merged.

    Returns
    -------
    dict
        ``n_ref_events``, ``tp`` and ``fp`` (integers, after merging and
        splitting), ``sensitivity``, ``precision``, ``f1``, ``fp_per_hour`` and
        ``fp_per_day``. ``sensitivity`` is NaN without reference events,
        ``precision`` is NaN without any hypothesis event or detection, and
        ``f1`` is NaN when there is neither a reference event nor a false
        positive. To score a subject, sum ``tp``, ``n_ref_events``, ``fp`` and
        the durations of its recordings; SzCORE reports a dataset as the mean
        of its subjects' scores.

    Examples
    --------
    Convert :class:`mne.Annotations` to events with
    ``np.c_[ann.onset, ann.onset + ann.duration]``.

    >>> from braindecode.training import szcore_event_scores
    >>> scores = szcore_event_scores([(1800, 1860)], [(1790, 1800)], 3600)
    >>> scores["tp"], scores["fp"]
    (1, 0)

    References
    ----------
    .. footbibliography::
    """
    if recording_duration <= 0:
        raise ValueError(
            f"recording_duration must be positive, got {recording_duration}."
        )
    if max_event_duration <= 0:
        raise ValueError(
            f"max_event_duration must be positive, got {max_event_duration}."
        )
    fs = 10  # timescoring's time grid, in Hz
    n = round(recording_duration * fs)
    ref = _szcore_events(
        reference, "reference", max_event_duration, min_duration_between_events
    )
    hyp = _szcore_events(
        hypothesis, "hypothesis", max_event_duration, min_duration_between_events
    )

    # Merged gaps stay in the mask: a gap inside a tolerance window is a detection.
    hyp_mask = np.zeros(n, dtype=bool)
    for onset, offset in hyp:
        hyp_mask[max(0, round(onset * fs)) : round(offset * fs)] = True
    detected = np.zeros(n, dtype=bool)
    tp = 0
    for onset, offset in ref:
        onset = max(0.0, onset - tolerance_start)
        offset = min(n / fs, offset + tolerance_end)
        window = slice(max(0, round(onset * fs)), round(offset * fs))
        covered = hyp_mask[window].sum() / fs
        # An empty window (event past the recording end) cannot be detected.
        # The 1e-6 margin is timescoring's: min_overlap=0 needs a covered sample.
        if offset > onset and covered / (offset - onset) > min_overlap + 1e-6:
            tp += 1
            detected[window] = True
    fp = sum(
        not detected[max(0, round(onset * fs)) : round(offset * fs)].any()
        for onset, offset in hyp
    )
    n_ref = len(ref)
    nan = float("nan")
    return {
        "n_ref_events": n_ref,
        "tp": tp,
        "fp": fp,
        "sensitivity": tp / n_ref if n_ref else nan,
        "precision": tp / (tp + fp) if tp + fp else nan,
        "f1": 2 * tp / (n_ref + tp + fp) if n_ref + fp else nan,
        "fp_per_hour": fp / (n / fs / 3600),
        "fp_per_day": fp / (n / fs / 86400),
    }
