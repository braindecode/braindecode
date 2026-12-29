from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .attention import scaled_dot_product_attention
    from .channel_mask import (
        check_ch_mask,
        check_n_chans,
        masked_group_norm,
        masked_mean,
        pack_channels,
        unpack_channels,
    )
    from .channels import derivation_matrix, exact_derivation
    from .functions import (
        _get_gaussian_kernel1d,
        apply_rotary,
        daubechies_filters,
        drop_path,
        dwt_max_level,
        fft_conv1d,
        hilbert_freq,
        identity,
        iou_1d,
        pairwise_iou_1d,
        plv_time,
        prefer_fft_conv,
        rotary_angles,
        rotary_frequencies,
        rotate_half,
        rotate_pairs,
        safe_log,
        sinusoidal_positional_encoding,
        spectral_input,
        square,
        wavelet_decomposition,
    )
    from .initialization import (
        glorot_weight_zero_bias,
        init_weights_,
        rescale_parameter,
    )
    from .normalization import robust_scale, zscore
    from .patches import pad_or_crop_to_patches, patch_count
else:
    from braindecode._lazy import lazy_getattr, type_checking_imports

    _LAZY = type_checking_imports(__name__, __spec__)
    __all__ = list(_LAZY)

    def __getattr__(name):
        return lazy_getattr(__name__, name, _LAZY, globals())

    def __dir__():
        return sorted(set(globals()) | set(__all__))
