"""Classes to sample examples."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import (
        BalancedSequenceSampler,
        DistributedRecordingSampler,
        GroupedBatchSampler,
        RecordingSampler,
        SequenceSampler,
    )
    from .ssl import DistributedRelativePositioningSampler, RelativePositioningSampler
else:
    from braindecode._lazy import lazy_getattr, type_checking_imports

    _LAZY = type_checking_imports(__name__, __spec__)
    __all__ = list(_LAZY)

    def __getattr__(name):
        return lazy_getattr(__name__, name, _LAZY, globals())

    def __dir__():
        return sorted(set(globals()) | set(__all__))
