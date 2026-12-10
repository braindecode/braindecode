# Authors: Maciej Sliwowski <maciek.sliwowski@gmail.com>
#          Robin Schirrmeister <robintibor@gmail.com>
#          Lukas Gemein <l.gemein@gmail.com>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#          Pierre Guetschel <pierre.guetschel@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import torch
from skorch.regressor import NeuralNetRegressor
from torch.utils.data import DataLoader, Dataset

from .eegneuralnet import _EEGNeuralNet
from .training.scoring import predict_trials
from .util import ThrowAwayIndexLoader, update_estimator_docstring


class EEGRegressor(_EEGNeuralNet, NeuralNetRegressor):
    doc = """Regressor that calls loss function directly.

    Parameters
    ----------
    module: str or torch Module (class or instance)
        Either the name of one of the braindecode models (see
        :obj:`braindecode.models.util.models_dict`) or directly a PyTorch module.
        When passing directly a torch module, uninstantiated class should be preferred,
        although instantiated modules will also work.

    cropped: bool (default=False)
        Defines whether torch model passed to this class is cropped or not.
        Currently used for callbacks definition.

    callbacks: None or list of strings or list of Callback instances (default=None)
        More callbacks, in addition to those returned by
        ``get_default_callbacks``. Each callback should inherit from
        :class:`skorch.callbacks.Callback`. If not ``None``, callbacks can be a
        list of strings specifying `sklearn` scoring functions (for scoring
        functions names see: https://scikit-learn.org/stable/modules/model_evaluation.html#scoring-parameter)
        or a list of callbacks where the callback names are inferred from the
        class name. Name conflicts are resolved by appending a count suffix
        starting with 1, e.g. ``EpochScoring_1``. Alternatively,
        a tuple ``(name, callback)`` can be passed, where ``name``
        should be unique. Callbacks may or may not be instantiated.
        The callback name can be used to set parameters on specific
        callbacks (e.g., for the callback with name ``'print_log'``, use
        ``net.set_params(callbacks__print_log__keys_ignored=['epoch',
        'train_loss'])``).

    iterator_train__shuffle: bool (default=True)
        Defines whether train dataset will be shuffled. As skorch does not
        shuffle the train dataset by default this one overwrites this option.

    aggregate_predictions: bool (default=True)
        Whether to average cropped predictions to obtain window predictions. Used only in the
        cropped mode.

    compile: bool (default=False)
        If True, compile the module and the criterion in place with
        :meth:`torch.nn.Module.compile`, passing the ``compile__*`` options
        (e.g. ``compile__dynamic=True``). Compilation is not guaranteed to be
        faster. The module keeps its Parameters, supplied and shared ones
        included, and its state-dict keys, so ``save_params`` checkpoints load
        into eager models and back.

        Checkpoints saved through skorch's ``torch.compile`` wrapper (with
        ``compile=True`` before braindecode 2.0) have keys that start with
        ``_orig_mod.``, and loading does not strip this prefix. Export
        ``_orig_mod.state_dict()`` from the wrapped module where it was saved,
        or remove only that verified prefix, then load the result strictly.

        A pickled, joblib-loaded or deep-copied estimator runs eagerly, and warm
        start and ``partial_fit`` do not compile again. ``initialize()``
        compiles again but also re-initializes the module, so call
        ``load_params`` after it to continue training. An estimator replaces or
        clears only a compiled call it installed itself. Call
        ``set_params(compile=False)`` on that estimator before reusing its
        module eagerly elsewhere.

    """  # noqa: E501
    __doc__ = update_estimator_docstring(NeuralNetRegressor, doc)

    def __init__(
        self,
        module: str | type[torch.nn.Module] | torch.nn.Module,
        *args: Any,
        cropped: bool = False,
        callbacks: list[Any] | Literal["disable"] | None = None,
        iterator_train__shuffle: bool = True,
        iterator_train__drop_last: bool = True,
        aggregate_predictions: bool = True,
        **kwargs: Any,
    ) -> None:
        self.cropped = cropped
        self.aggregate_predictions = aggregate_predictions
        self._last_window_inds_ = None
        super().__init__(
            module,
            *args,
            callbacks=callbacks,
            iterator_train__shuffle=iterator_train__shuffle,
            iterator_train__drop_last=iterator_train__drop_last,
            **kwargs,
        )

    def get_iterator(
        self, dataset: Any, training: bool = False, drop_index: bool = True
    ) -> DataLoader | ThrowAwayIndexLoader:
        iterator = super().get_iterator(dataset, training=training)
        if drop_index:
            return ThrowAwayIndexLoader(self, iterator, is_regression=True)
        else:
            return iterator

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return the output of the module's forward method as a numpy.

        array. In case of cropped decoding returns averaged values for
        each trial.

        If the module's forward method returns multiple outputs as a
        tuple, it is assumed that the first output contains the
        relevant information and the other values are ignored.
        If all values are relevant or module's output for each crop
        is needed, consider using :func:`~skorch.NeuralNet.forward`
        instead.

        Parameters
        ----------
        X : input data, compatible with skorch.dataset.Dataset
          By default, you should be able to pass:

            * numpy arrays
            * torch tensors
            * pandas DataFrame or Series
            * scipy sparse CSR matrices
            * a dictionary of the former three
            * a list/tuple of the former three
            * a Dataset

          If this doesn't work with your data, you have to pass a
          ``Dataset`` that can deal with the data.

        Returns
        -------
        y_proba : numpy ndarray

        Warnings
        --------
        Regressors predict regression targets, so output of this method
        can't be interpreted as probabilities. We advise you to use
        `predict` method instead of `predict_proba`.
        """
        y_pred = super().predict_proba(X)
        # Normally, we have to average the predictions across crops/timesteps
        # to get one prediction per window/trial
        # Predictions may be already averaged in CroppedTrialEpochScoring (y_pred.shape==2).
        # However, when predictions are computed outside of CroppedTrialEpochScoring
        # we have to average predictions, hence the check if len(y_pred.shape) == 3
        if self.cropped and self.aggregate_predictions and len(y_pred.shape) == 3:
            return y_pred.mean(-1)
        else:
            return y_pred

    def predict_trials(
        self,
        X: Dataset,
        return_targets: bool = True,
        *,
        loader_kwargs: dict[str, Any] | None = None,
    ) -> (
        np.ndarray
        | list[np.ndarray]
        | tuple[np.ndarray | list[np.ndarray], np.ndarray | list[np.ndarray]]
    ):
        """Create trialwise predictions from a cropped dataset.

        Parameters
        ----------
        X : torch.utils.data.Dataset
            In uncropped mode, returning targets reads the label of each item.
            Cropped prediction requires windows with crop indices.
        return_targets : bool
            If True, additionally returns the trial targets.
        loader_kwargs : dict | None
            Cropped mode only: DataLoader overrides, see
            :func:`braindecode.training.iter_trial_predictions`.

        Returns
        -------
        trial_predictions : np.ndarray | list of np.ndarray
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
        In cropped mode, this calls :func:`braindecode.training.predict_trials`
        on ``module_`` with the estimator's ``batch_size`` and the
        ``num_workers`` of its evaluation loader. Other loader settings, such
        as those of the training loader, are not copied; pass them in
        ``loader_kwargs``.
        """
        if not self.cropped:
            if loader_kwargs is not None:
                raise ValueError("loader_kwargs requires cropped=True")
            warnings.warn(
                "This method was designed to predict trials in cropped mode. "
                "Calling it when cropped is False will give the same result as "
                "'.predict'.",
                UserWarning,
            )
            preds = self.predict(X)
            if return_targets:
                # stack, not concatenate: scalar targets are 0-d, and
                # multi-value targets must keep one row per trial
                ys = np.stack([np.asarray(X[i][1]) for i in range(len(X))])
                if ys.ndim == 2 and ys.shape[1] == 1:
                    ys = ys[:, 0]  # single-value targets, as before
                return preds, ys
            return preds
        self.check_is_fitted()
        return predict_trials(
            module=self.module_,
            dataset=X,
            return_targets=return_targets,
            batch_size=self.batch_size,
            num_workers=self.get_iterator(X, training=False).loader.num_workers,
            loader_kwargs=loader_kwargs,
        )

    def fit(self, X: Any, y: Any = None, **kwargs: Any) -> EEGRegressor:
        """Initialize and fit the module.

        If the module was already initialized, by calling fit, the
        module will be re-initialized (unless ``warm_start`` is True).
        If possible, signal-related parameters are inferred from the
        data and passed to the module at initialisation.
        Depending on the type of input passed, the following parameters
        are inferred:

          * mne.Epochs: ``n_times``, ``n_chans``, ``n_outputs``, ``chs_info``,
            ``sfreq``, ``input_window_seconds``
          * numpy array: ``n_times``, ``n_chans``, ``n_outputs``
          * WindowsDataset with ``targets_from='metadata'``
            (or BaseConcatDataset of such datasets): ``n_times``, ``n_chans``, ``n_outputs``
          * other Dataset: ``n_times``, ``n_chans``
          * other types: no parameters are inferred.

        Parameters
        ----------
        X : input data, compatible with skorch.dataset.Dataset
          By default, you should be able to pass:

            * mne.Epochs
            * numpy arrays
            * torch tensors
            * pandas DataFrame or Series
            * scipy sparse CSR matrices
            * a dictionary of the former three
            * a list/tuple of the former three
            * a Dataset

          If this doesn't work with your data, you have to pass a
          ``Dataset`` that can deal with the data.

        y : target data, compatible with skorch.dataset.Dataset
          The same data types as for ``X`` are supported. If your X is
          a Dataset that contains the target, ``y`` may be set to
          None.

        **fit_params : dict
          Additional parameters passed to the ``forward`` method of
          the module and to the ``self.train_split`` call.
        """
        if y is not None:
            if y.ndim == 1:
                y = np.array(y).reshape(-1, 1)
        return super().fit(X=X, y=y, **kwargs)

    def get_loss(
        self, y_pred: Any, y_true: Any, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        """Return the loss for this batch.

        A one-dimensional target of shape ``(batch,)`` is reshaped to
        ``(batch, 1)`` when the prediction has shape ``(batch, 1)``, and a
        target of shape ``(batch, 1)`` to ``(batch,)`` when the prediction has
        shape ``(batch,)``, so that the criterion compares each prediction with
        its own target instead of broadcasting to ``(batch, batch)``.

        Parameters
        ----------
        y_pred : torch tensor
            Predicted target values.
        y_true : torch tensor
            True target values.

        Returns
        -------
        loss : torch tensor
            The loss value.
        """
        if (
            isinstance(y_pred, torch.Tensor)
            and isinstance(y_true, torch.Tensor)
            and y_pred.ndim == 2
            and y_pred.shape[1] == 1
            and y_true.ndim == 1
        ):
            y_true = y_true.reshape(-1, 1)
        elif (
            isinstance(y_pred, torch.Tensor)
            and isinstance(y_true, torch.Tensor)
            and y_pred.ndim == 1
            and y_true.ndim == 2
        ):
            y_true = y_true.squeeze(1)  # unchanged unless (batch, 1)
        return super().get_loss(y_pred, y_true, *args, **kwargs)

    @property
    def mode(self) -> Literal["regression"]:
        return "regression"
