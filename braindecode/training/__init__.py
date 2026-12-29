"""Functionality for skorch-based training."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .losses import (
        CroppedLoss,
        DanceLoss,
        TimeSeriesLoss,
        info_nce,
        mixup_criterion,
    )
    from .scoring import (
        CroppedTimeSeriesEpochScoring,
        CroppedTrialEpochScoring,
        PostEpochTrainScoring,
        TrialPredictionChunk,
        f1_event,
        iter_trial_prediction_chunks,
        iter_trial_predictions,
        predict_trials,
        szcore_event_scores,
        trial_preds_from_window_preds,
    )
else:
    from braindecode._lazy import lazy_getattr, type_checking_imports

    _LAZY = type_checking_imports(__name__, __spec__)
    __all__ = list(_LAZY)

    def __getattr__(name):
        return lazy_getattr(__name__, name, _LAZY, globals())

    def __dir__():
        return sorted(set(globals()) | set(__all__))
