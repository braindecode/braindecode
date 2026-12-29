"""Functions for visualisations, especially of the ConvNets."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .activations import (
        capture_activations,
        run_with_activation_substitution,
    )
    from .attribution import (
        deconvolution,
        deep_lift,
        guided_backprop,
        input_x_gradient,
        integrated_gradients,
        layer_grad_cam,
        lrp,
        saliency,
    )
    from .confusion_matrices import plot_confusion_matrix
    from .frequency import amplitude_gradients, amplitude_gradients_per_trial
    from .metrics import (
        METRIC_NAMES,
        SSIM_METRIC_NAMES,
        compute_metrics,
        compute_ssim_metrics,
    )
    from .sanity import cascading_layer_reset, random_target
    from .topology import project_to_topomap
else:
    from braindecode._lazy import lazy_getattr, type_checking_imports

    _LAZY = type_checking_imports(__name__, __spec__)
    __all__ = list(_LAZY)

    def __getattr__(name):
        return lazy_getattr(__name__, name, _LAZY, globals())

    def __dir__():
        return sorted(set(globals()) | set(__all__))
