# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#          Pierre Guetschel <pierre.guetschel@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#
# License: BSD (3-clause)


import abc
import inspect
import logging
import warnings
from typing import Any, Literal, Self

import mne
import numpy as np
import torch
from sklearn.metrics import get_scorer
from skorch import NeuralNet
from skorch.callbacks import BatchScoring, EpochScoring, EpochTimer, PrintLog
from skorch.utils import (
    data_from_dataset,
    is_skorch_dataset,
    noop,
    to_numpy,
    train_loss_score,
    valid_loss_score,
)
from torch.utils.data import DataLoader, Dataset

from braindecode.datautil import infer_signal_properties

from .models.util import _get_model_class
from .training.scoring import (
    CroppedTimeSeriesEpochScoring,
    CroppedTrialEpochScoring,
    PostEpochTrainScoring,
)
from .util import _prepare_signal

log = logging.getLogger(__name__)


def _get_model(model: Any) -> Any:
    """Returns the corresponding class in case the model passed is a string."""
    if isinstance(model, str):
        model = _get_model_class(model)
    return model


def _select_array(X, indices):
    """Index arrays and tensors; skorch's default fails on a ``range``."""
    return X[indices] if isinstance(X, (np.ndarray, torch.Tensor)) else None


class _EEGNeuralNet(NeuralNet, abc.ABC):
    signal_args_set_ = False
    _warned_drop_last_ = False
    cropped: bool = False
    _last_window_inds_: Any = None

    @property
    def log(self) -> logging.Logger:
        return log.getChild(self.__class__.__name__)

    def initialize_module(self) -> Self:
        """Initializes the module.

        A Braindecode model name can also be passed as module argument.

        If the module is already initialized and no parameter was changed, it
        will be left as is.
        """
        # The module parameters the user passes take precedence over the ones
        # inferred from the data at the last fit.
        kwargs = {
            **getattr(self, "_inferred_module_kwargs_", {}),
            **self.get_params_for("module"),
        }
        module = _get_model(self.module)
        module = self.initialized_instance(module, kwargs)
        # pylint: disable=attribute-defined-outside-init
        self.module_ = module
        return self

    def torch_compile(self, module: torch.nn.Module, name: str) -> torch.nn.Module:
        """Compile in place with ``Module.compile``, unlike ``torch.compile(module)``.

        The module, its Parameters and its state-dict keys (no ``_orig_mod.``
        prefix) stay the same. Only a compiled call this estimator installed is
        replaced or cleared; a module the user compiled is left as is.
        """
        ownership = getattr(self, "_compile_ownership_", {})
        owned, call = ownership.pop(name, None), module._compiled_call_impl
        if call is not None and call is not owned:
            return module  # compiled by the user or another estimator
        params = self.get_params_for("compile")
        if self.compile and not params.get("disable", False):
            module.compile(**params)
            ownership[name] = module._compiled_call_impl
            self._compile_ownership_ = ownership
        elif call is not None:
            module._compiled_call_impl = None
        return module

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        # Compiled calls do not pickle; Module.__getstate__ drops them as well.
        state.pop("_compile_ownership_", None)
        return state

    def __setstate__(self, state: dict) -> None:
        # skorch reads the tensors of the pickle with weights_only=True, which torch
        # 2.16 refuses for their format. The pickle being loaded is trusted already;
        # load_params keeps the user's torch_load_kwargs.
        trusted = {**(state.get("torch_load_kwargs") or {}), "weights_only": False}
        super().__setstate__({**state, "torch_load_kwargs": trusted})
        self.torch_load_kwargs = state.get("torch_load_kwargs")

    def _yield_callbacks(self):
        # Here we parse the callbacks supplied as strings,
        # e.g. 'accuracy', to the callbacks skorch expects
        for name, cb, named_by_user in super()._yield_callbacks():
            if name == "str":
                train_cb, valid_cb = self._parse_str_callback(cb)
                yield train_cb
                if self.train_split is not None:
                    yield valid_cb
            else:
                yield name, cb, named_by_user

    def _parse_str_callback(self, cb_supplied_name):
        get_scorer(cb_supplied_name)
        lower_is_better = False
        train_name = f"train_{cb_supplied_name}"
        valid_name = f"valid_{cb_supplied_name}"
        if self.cropped:
            train_scoring = CroppedTrialEpochScoring(
                cb_supplied_name, lower_is_better, on_train=True, name=train_name
            )
            valid_scoring = CroppedTrialEpochScoring(
                cb_supplied_name, lower_is_better, on_train=False, name=valid_name
            )
        else:
            train_scoring = PostEpochTrainScoring(
                cb_supplied_name, lower_is_better, name=train_name
            )
            valid_scoring = EpochScoring(
                cb_supplied_name, lower_is_better, on_train=False, name=valid_name
            )
        named_by_user = True
        train_valid_callbacks = [
            (train_name, train_scoring, named_by_user),
            (valid_name, valid_scoring, named_by_user),
        ]
        return train_valid_callbacks

    def get_split_datasets(
        self, X: Any, y: Any = None, **fit_params: Any
    ) -> tuple[Dataset, Dataset | None]:
        """Split the data, then fit the module's graph on the training windows.

        ``fit_loop`` calls this once per fit, and the training windows exist
        only after the split: ``on_train_begin`` receives the unsplit ``X``.
        """
        dataset_train, dataset_valid = super().get_split_datasets(X, y, **fit_params)
        fit_graph = getattr(getattr(self, "module_", None), "fit_graph", None)
        if fit_graph is not None and is_skorch_dataset(dataset_train):
            windows, _ = data_from_dataset(
                dataset_train, X_indexing=_select_array, y_indexing=noop
            )
            # Other inputs, e.g. window datasets, leave the graph to the module.
            if isinstance(windows, (np.ndarray, torch.Tensor)) and len(windows):
                fit_graph(torch.as_tensor(windows))
        return dataset_train, dataset_valid

    def on_batch_end(
        self, net: NeuralNet, *batch: Any, training: bool = False, **kwargs: Any
    ) -> None:
        # If training is false, assume that our loader has indices for this
        # batch
        if not training:
            epoch_cbs = []
            for name, cb in self.callbacks_:
                if (
                    isinstance(
                        cb, (CroppedTrialEpochScoring, CroppedTimeSeriesEpochScoring)
                    )
                    and (hasattr(cb, "window_inds_"))
                    and (not cb.on_train)
                ):
                    epoch_cbs.append(cb)
            # for trialwise decoding stuffs it might also be we don't have
            # cropped loader, so no indices there
            if len(epoch_cbs) > 0 and self._last_window_inds_ is not None:
                for cb in epoch_cbs:
                    cb.window_inds_.append(self._last_window_inds_)
                self._last_window_inds_ = None

    def predict_with_window_inds_and_ys(
        self, dataset: Dataset
    ) -> dict[str, np.ndarray | None]:
        """Predict windows, retaining their targets and optional trial indices.

        For datasets yielding only ``(X, y)``, each example is a standalone
        trial and both window-index entries in the result are ``None``.
        """
        # self.module can still be a name or a class, self.module_ is the built one
        self.module_.eval()
        preds = []
        i_window_in_trials = []
        i_window_stops = []
        window_ys = []
        for batch in self.get_iterator(dataset, drop_index=False):
            if len(batch) > 3:
                raise ValueError(
                    "Cropped prediction does not support channel positions; "
                    "disable return_ch_pos (set_return_ch_pos(False)) for cropped "
                    "evaluation."
                )
            X, y = batch[:2]
            if len(batch) == 3:
                i = batch[2]
                i_window_in_trials.append(i[0].cpu().numpy())
                i_window_stops.append(i[2].cpu().numpy())
            with torch.no_grad():
                if len(batch) == 3:
                    pred = self.module_(X.to(self.device))
                else:
                    # Match ordinary iteration, without applying prediction
                    # nonlinearities before the callback's temporal average.
                    X, _ = _prepare_signal(X)
                    pred = self.infer(X)
                preds.append(to_numpy(pred))
            window_ys.append(y.cpu().numpy())
        preds = np.concatenate(preds)
        i_window_in_trials = (
            np.concatenate(i_window_in_trials) if i_window_in_trials else None
        )
        i_window_stops = np.concatenate(i_window_stops) if i_window_stops else None
        window_ys = np.concatenate(window_ys)
        return dict(
            preds=preds,
            i_window_in_trials=i_window_in_trials,
            i_window_stops=i_window_stops,
            window_ys=window_ys,
        )

    # Changes the default target extractor to noop
    @property
    def _default_callbacks(self):
        return [
            ("epoch_timer", EpochTimer()),
            (
                "train_loss",
                BatchScoring(
                    train_loss_score,
                    name="train_loss",
                    on_train=True,
                    target_extractor=noop,
                ),
            ),
            (
                "valid_loss",
                BatchScoring(
                    valid_loss_score,
                    name="valid_loss",
                    target_extractor=noop,
                ),
            ),
            ("print_log", PrintLog()),
        ]

    @property
    @abc.abstractmethod
    def mode(self) -> Literal["classification", "regression"]:
        pass

    def _set_signal_args(self, X, y, classes):
        self._inferred_module_kwargs_ = {}
        is_init = isinstance(self.module, torch.nn.Module)
        if is_init:
            self.log.info(
                "The module passed is already initialized which is not recommended. "
                "Instead, you can pass the module class and its parameters separately.\n"
                "For more details, see "
                "https://skorch.readthedocs.io/en/stable/user/neuralnet.html#module \n"
                "Skipping setting signal-related parameters from data."
            )
            return
        if classes is None:
            classes = getattr(self, "classes", None)
        # An n_outputs the user passes is used as is, the targets are not read for it.
        n_outputs = self.get_params_for("module").get("n_outputs")
        signal_kwargs = infer_signal_properties(
            X, y, mode=self.mode, classes=classes, n_outputs=n_outputs
        )
        module = _get_model(self.module)
        if not signal_kwargs:
            return

        # kick out missing kwargs:
        module_kwargs = dict()
        all_module_kwargs = inspect.signature(module.__init__).parameters.keys()
        for k, v in signal_kwargs.items():
            if v is None:
                continue
            if k in all_module_kwargs:
                module_kwargs[k] = v
            else:
                self.log.warning(f"Module {self.module!r} is missing parameter {k!r}.")

        # kick out inferred signal kwargs if user specifies kwargs:
        user_specified_kwargs = self.get_params_for("module")
        if len(user_specified_kwargs) > 0:
            self.log.info(
                f"Overriding inferred parameters with user "
                f"specified parameters{user_specified_kwargs.items()!r}."
            )
            for k in user_specified_kwargs:
                module_kwargs.pop(k, None)

        # Inferred values are fitted state, not estimator parameters. They stay out
        # of get_params, so clone() and the next fit infer them from their own data.
        self.log.info(
            f"Passing additional parameters {module_kwargs!r} "
            f"to module {self.module!r}."
        )
        self._inferred_module_kwargs_ = module_kwargs

    def get_dataset(self, X: Any, y: Any = None) -> Dataset:
        """Get a dataset that contains the input data and is passed to.

        the iterator.

        Override this if you want to initialize your dataset
        differently.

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

        Returns
        -------
        dataset
          The initialized dataset.
        """
        if isinstance(X, mne.BaseEpochs):
            X = X.get_data(units="uV")
        return super().get_dataset(X, y)

    def get_iterator(
        self, dataset: Dataset, training: bool = False, drop_index: bool = True
    ) -> DataLoader:
        iterator = super().get_iterator(dataset, training=training)
        # Warn (once per fit) if drop_last would discard every training batch,
        # e.g. a training set smaller than batch_size. This silently skips
        # training without raising any error, which is hard to diagnose.
        if training and not self._warned_drop_last_:
            self._warn_if_training_batches_dropped(iterator)
        return iterator

    def _warn_if_training_batches_dropped(self, loader):
        """Warn if ``drop_last`` discards all training batches.

        With ``iterator_train__drop_last=True`` (the braindecode default), a
        training set smaller than ``batch_size`` yields zero batches, so no
        forward/backward pass runs and the model is left untrained without any
        error. We inspect the resolved training ``DataLoader`` (after
        ``train_split`` has been applied), so the count reflects the actual
        number of training examples.
        """
        self._warned_drop_last_ = True
        if not getattr(loader, "drop_last", False):
            return
        batch_size = getattr(loader, "batch_size", None)
        try:
            n_train = len(loader.dataset)
        except TypeError:
            return  # e.g. an IterableDataset whose length is unknown
        if not batch_size or n_train == 0 or n_train >= batch_size:
            return
        warnings.warn(
            f"The training set has {n_train} example(s), which is smaller than "
            f"batch_size={batch_size}. With iterator_train__drop_last=True "
            f"(the braindecode default), all training batches are dropped and "
            f"the model is not trained. Reduce batch_size to at most {n_train}, "
            f"or pass iterator_train__drop_last=False.",
            UserWarning,
        )

    def partial_fit(
        self, X: Any, y: Any = None, classes: Any = None, **fit_params: Any
    ) -> Self:
        """Fit the module.

        If the module is initialized, it is not re-initialized, which
        means that this method should be used if you want to continue
        training a model (warm start).
        If possible, signal-related parameters are inferred from the
        data and passed to the module at initialisation.
        Depending on the type of input passed, the following parameters
        are inferred:

          * mne.Epochs: ``n_times``, ``n_chans``, ``n_outputs``, ``chs_info``,
            ``sfreq``, ``input_window_seconds``
          * array-like: ``n_times``, ``n_chans``, ``n_outputs``
          * WindowsDataset with ``targets_from='metadata'``
            (or BaseConcatDataset of such datasets): ``n_times``, ``n_chans``, ``n_outputs``
          * other Dataset: ``n_times``, ``n_chans``
          * other types: no parameters are inferred.

        Class probabilities need ``module__n_outputs`` or ``classes``.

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

        classes : array, sahpe (n_classes,)
          Solely for sklearn compatibility, currently unused.

        **fit_params : dict
          Additional parameters passed to the ``forward`` method of
          the module and to the ``self.train_split`` call.
        """
        # this needs to be executed before the net is initialized:
        if not self.signal_args_set_:
            self._set_signal_args(X, y, classes)
            self.signal_args_set_ = True
        return super().partial_fit(X=X, y=y, classes=classes, **fit_params)

    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> Self:
        """Initialize and fit the module.

        If the module was already initialized, by calling fit, the
        module will be re-initialized (unless ``warm_start`` is True).
        If possible, signal-related parameters are inferred from the
        data and passed to the module at initialisation. They are inferred
        again at every fit that re-initializes the module, and they are not
        estimator parameters: ``get_params`` and ``clone`` leave them out.
        Depending on the type of input passed, the following parameters
        are inferred:

          * mne.Epochs: ``n_times``, ``n_chans``, ``n_outputs``, ``chs_info``,
            ``sfreq``, ``input_window_seconds``
          * array-like: ``n_times``, ``n_chans``, ``n_outputs``
          * WindowsDataset with ``targets_from='metadata'``
            (or BaseConcatDataset of such datasets): ``n_times``, ``n_chans``, ``n_outputs``
          * other Dataset: ``n_times``, ``n_chans``
          * other types: no parameters are inferred.

        Class probabilities need ``module__n_outputs`` or ``classes``.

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
        # this needs to be executed before the net is initialized:
        self._warned_drop_last_ = False  # re-check on every fresh fit
        # skorch re-initializes the module unless it warm-starts an initialized
        # one, so the signal parameters are inferred again from this data.
        if not self.signal_args_set_ or not (self.warm_start and self.initialized_):
            self._set_signal_args(X, y, classes=None)
            self.signal_args_set_ = True
        return super().fit(X=X, y=y, **fit_params)
