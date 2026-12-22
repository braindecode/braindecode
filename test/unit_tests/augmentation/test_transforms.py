# Authors: Cédric Rommel <cedric.rommel@inria.fr>
#          Gustavo Rodrigues <gustavenrique01@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
#          Li Qing <325196192+qinxwew@users.noreply.github.com>
#          Anton Soloviev <anton@praviel.com>
#
# License: BSD (3-clause)
import pickle  # nosec B403 - only round-trips objects built in the tests

import mne
import numpy as np
import pytest
import torch
from mne.channels import make_standard_montage
from scipy.fft import fft, fftfreq, fftshift
from scipy.signal import find_peaks, welch
from sklearn.utils import check_random_state
from skorch.helper import predefined_split
from torch import nn

from braindecode import EEGClassifier
from braindecode.augmentation import (
    AugmentedDataLoader,
    Compose,
    IdentityTransform,
)
from braindecode.augmentation.functional import (
    _frequency_shift,
    _torch_normalize_vectors,
    cutmix,
    frequency_shift,
    sensors_rotation,
)
from braindecode.augmentation.transforms import (
    AmplitudeScale,
    BandRotation,
    BandstopFilter,
    ChannelsDropout,
    ChannelsShuffle,
    ChannelsSymmetry,
    CutMix,
    FrequencyShift,
    FTSurrogate,
    GaussianNoise,
    LabelSmoothing,
    MaskEncoding,
    Mixup,
    SegmentationReconstruction,
    SensorsRotation,
    SensorsXRotation,
    SensorsYRotation,
    SensorsZRotation,
    SignFlip,
    SmoothTimeMask,
    TimeReverse,
    TrivialAugment,
    _get_standard_10_20_positions,
)
from braindecode.models import ShallowFBCSPNet
from braindecode.util import resolve_montage_name
from test.dataset import concat_ds_targets, concat_windows_dataset
from test.unit_tests.augmentation.test_base import common_transform_assertions


@pytest.fixture
def time_aranged_batch(batch_size=5):
    """Generates a batch of size 1, where the feature matrix has 64 repeated
    rows of integers arranged between 0 and 49.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.stack(
        [torch.stack([torch.arange(50, device=device)] * 64)] * batch_size
    ).float()
    return X, torch.zeros(batch_size, device=device)


@pytest.fixture
def ch_aranged_batch(time_aranged_batch):
    """Generates a batch of size 1, where the feature matrix has 50 repeated
    columns of integers arranged between 0 and 63.
    """
    X, y = time_aranged_batch
    return X.transpose(1, 2), y


@pytest.mark.parametrize("probability", [1.0, 0.5])
def test_time_reverse_transform(time_aranged_batch, probability):
    X, y = time_aranged_batch
    flip_transform = TimeReverse(probability)

    device = X.device.type
    expected_tensor = None
    if probability == 1.0:
        expected_tensor = np.stack([np.arange(50)] * 64)
        expected_tensor = (
            torch.as_tensor(expected_tensor[:, ::-1].copy(), device=device)
            .repeat(X.shape[0], 1, 1)
            .float()
        )

    common_transform_assertions(
        time_aranged_batch, flip_transform(*time_aranged_batch), expected_tensor
    )


@pytest.mark.parametrize("probability", [1.0, 0.5])
def test_sign_flip_transform(time_aranged_batch, probability):
    X, y = time_aranged_batch
    sign_flip_transform = SignFlip(probability)

    device = X.device.type
    expected_tensor = None
    if probability == 1.0:
        expected_tensor = np.stack([-np.arange(50)] * 64)
        expected_tensor = (
            torch.as_tensor(expected_tensor.copy(), device=device)
            .repeat(X.shape[0], 1, 1)
            .float()
        )

    common_transform_assertions(
        time_aranged_batch, sign_flip_transform(*time_aranged_batch), expected_tensor
    )


@pytest.mark.parametrize(
    "even,phase_noise_magnitude",
    [
        (
            False,
            1,
        ),
        (True, 1),
        (True, 0.5),
    ],
)
@pytest.mark.parametrize("channel_indep", [False, True])
@pytest.mark.parametrize("diff", [False, True])
def test_ft_surrogate_transforms(
    random_batch,
    even,
    phase_noise_magnitude,
    channel_indep,
    diff,
):
    X, y = random_batch
    if even:
        random_batch = X.repeat(1, 1, 2), y
    if diff:
        phase_noise_magnitude = nn.Parameter(
            torch.empty(1).fill_(phase_noise_magnitude).to(X.device)
        )

    transform = FTSurrogate(
        probability=1,
        phase_noise_magnitude=phase_noise_magnitude,
        channel_indep=channel_indep,
    )
    common_transform_assertions(
        random_batch,
        transform(*random_batch),
        diff_param=phase_noise_magnitude if diff else None,
    )


def ones_and_zeros_batch(zeros_ratio=0.0, shape=None, batch_size=100):
    """Generates a batch of size one, where the feature matrix (of size 66x50)
    contains rows full of zeros first, then rows full of ones.

    Parameters
    ----------
    zeros_ratio : float, optional
        Ratio of rows to be set to 0. Must be between 0 and 1. By default 0.
    """
    assert isinstance(zeros_ratio, float)
    assert zeros_ratio <= 1 and zeros_ratio >= 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if shape is None:
        X = torch.ones(batch_size, 66, 50, device=device)
    else:
        X = torch.ones(batch_size, *shape, device=device)
    nb_zero_rows = int(round(X.shape[1] * zeros_ratio))
    X[:, :nb_zero_rows, :] *= 0
    return X, torch.zeros(batch_size, device=device)


@pytest.mark.parametrize("p_drop", [0.25, 0.5])
@pytest.mark.parametrize("diff", [False, True])
def test_channels_dropout_transform(rng_seed, p_drop, diff):
    ones_batch = ones_and_zeros_batch()
    X, y = ones_batch
    if diff:
        p_drop = nn.Parameter(torch.empty(1).fill_(p_drop).to(X.device))
    transform = ChannelsDropout(1, p_drop=p_drop, random_state=rng_seed)
    new_batch = transform(*ones_batch)
    tr_X, _ = new_batch
    common_transform_assertions(ones_batch, new_batch, diff_param=p_drop if diff else None)
    zeros_mask = np.all(tr_X.detach().cpu().numpy() <= 1e-3, axis=-1)
    average_nb_of_zero_rows = np.mean(np.sum(zeros_mask.astype(int), axis=-1))
    proportion_of_zeros = transform.p_drop
    if isinstance(proportion_of_zeros, torch.Tensor):
        proportion_of_zeros = proportion_of_zeros.detach().cpu()
    expected_nb_zero_rows = proportion_of_zeros * X.shape[-2]
    # test that the expected number of channels was set to zero
    assert np.abs(average_nb_of_zero_rows - expected_nb_zero_rows) <= 1
    # test that channels are conserved (same across it)
    assert all([torch.equal(tr_X[0, :, 0], tr_X[0, :, i]) for i in range(tr_X.shape[2])])


@pytest.mark.parametrize("p_shuffle", [0.25, 0.5])
def test_channels_shuffle_transform(rng_seed, ch_aranged_batch, p_shuffle):
    X, y = ch_aranged_batch
    transform = ChannelsShuffle(1, p_shuffle=p_shuffle, random_state=rng_seed)
    new_batch = transform(*ch_aranged_batch)
    tr_X, _ = new_batch
    common_transform_assertions(ch_aranged_batch, new_batch)
    # test that rows (channels) are conserved
    assert all([torch.equal(tr_X[0, :, 0], tr_X[0, :, i]) for i in range(tr_X.shape[2])])
    # test that rows (channels) have been shuffled
    assert not torch.equal(tr_X[0, :, :], X)
    # test that number of shuffled channels is correct
    batch_size, n_channels, _ = tr_X.shape
    n_shuffled_channels = np.sum(
        [
            not torch.equal(tr_X[k, i, :], X[k, i, :])
            for i in range(n_channels)
            for k in range(batch_size)
        ]
    )
    theor_n_shuffled_channels = int(round(p_shuffle * n_channels * batch_size))
    # Check we are within 5% of asymptotic number of shuffled channels
    assert (
        theor_n_shuffled_channels - n_shuffled_channels
    ) / theor_n_shuffled_channels < 0.05


@pytest.mark.parametrize("probability", [1.0, 0.5])
@pytest.mark.parametrize("diff", [False, True])
def test_gaussian_noise_transform(rng_seed, probability, diff):
    ones_batch = ones_and_zeros_batch()
    X, y = ones_batch
    std = 2.0

    if diff:
        std = nn.Parameter(torch.Tensor([std]).to(X.device))
    transform = GaussianNoise(probability, std=std, random_state=rng_seed)
    new_batch = transform(*ones_batch)
    tr_X, _ = new_batch
    common_transform_assertions(ones_batch, new_batch, diff_param=std if diff else None)

    if probability == 1.0:
        # check that the values of X changed, but the rows and cols means are
        # unchanged (within Gaussian confidence interval)
        assert not torch.equal(tr_X, X)
        assert (
            torch.mean((torch.abs(torch.mean(tr_X, 1) - 1.0) < 1.96 * std).float()) > 0.95
        )
        assert (
            torch.mean((torch.abs(torch.mean(tr_X, 2) - 1.0) < 1.96 * std).float()) > 0.95
        )


@pytest.mark.parametrize("probability", [1.0, 0.5])
def test_channels_symmetry_transform(probability):
    batch_size = 5
    seq_len = 64
    X = torch.stack([torch.stack([torch.arange(21)] * seq_len).T] * batch_size)
    X = X.float()

    ch_names = [
        "Fp1",
        "Fpz",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "T3",
        "C3",
        "Cz",
        "C4",
        "T4",
        "T5",
        "P3",
        "Pz",
        "P4",
        "T6",
        "O1",
        "Oz",
        "O2",
    ]
    transform = ChannelsSymmetry(probability, ch_names)

    expected_tensor = None
    if probability == 1.0:
        expected_perm = [
            2,
            1,
            0,
            7,
            6,
            5,
            4,
            3,
            12,
            11,
            10,
            9,
            8,
            17,
            16,
            15,
            14,
            13,
            20,
            19,
            18,
        ]
        expected_tensor = X[:, expected_perm, :]

    ordered_batch = (X, torch.zeros(batch_size))

    common_transform_assertions(ordered_batch, transform(*ordered_batch), expected_tensor)


@pytest.mark.parametrize(
    "names, permutation, sign",
    [
        # Each electrode of a bipolar channel is mirrored: C3-A2 pairs with C4-A1.
        (["C3-A2", "C4-A1", "Fp1-F3", "Fp2-F4", "Cz-Pz"], [1, 0, 3, 2, 4], [1] * 5),
        # The TCP montage stores T3-C3's mirror reversed: T4-C4 = -(C4-T4).
        (["T3-C3", "C4-T4", "C3-C4"], [1, 0, 2], [-1, -1, -1]),
        # MNE's duplicate suffix has no side, and names match regardless of case.
        (["C3-0", "C3-1", "c4-0", "C4-1"], [2, 3, 0, 1], [1] * 4),
        # 0 and a non-ASCII digit have no side either: E0 is not mirrored to E-1.
        (["E0", "E-1", "C²", "C3", "C4"], [0, 1, 2, 4, 3], [1] * 5),
    ],
)
def test_channels_symmetry_mirrors_bipolar_channels(names, permutation, sign):
    transform = ChannelsSymmetry(1.0, names)
    assert transform.permutation == permutation
    X = torch.randn(2, len(names), 8)
    expected = X[:, permutation] * torch.tensor(sign, dtype=X.dtype)[:, None]
    torch.testing.assert_close(transform(X), expected, rtol=0, atol=0)


def test_channels_symmetry_warns_about_unmatched_channels():
    with pytest.warns(UserWarning, match=r"no mirror.*\['C3'\]"):
        transform = ChannelsSymmetry(1.0, ["C3", "Cz"])
    assert transform.permutation == [0, 1]


@pytest.mark.parametrize(
    "mask_len_samples,fail,diff",
    [
        (0.5, True, False),
        (5, False, False),
        (10, False, False),
        (10, False, True),
    ],
)
def test_smooth_time_mask_transform(
    rng_seed,
    mask_len_samples,
    fail,
    diff,
):
    if fail:
        # Check max length smaller than 1 cannot be instantiated
        with pytest.raises(AssertionError):
            transform = SmoothTimeMask(
                1.0, mask_len_samples=mask_len_samples, random_state=rng_seed
            )
    else:
        ones_batch = ones_and_zeros_batch()
        if diff:
            mask_len_samples = nn.Parameter(
                torch.empty(1).fill_(mask_len_samples).to(ones_batch[0].device)
            )
        transform = SmoothTimeMask(
            1.0, mask_len_samples=mask_len_samples, random_state=rng_seed
        )
        transformed_batch = transform(*ones_batch)
        common_transform_assertions(
            ones_batch, transformed_batch, diff_param=mask_len_samples if diff else None
        )

        # Check that masks are the same for all channels
        transformed_X = transformed_batch[0]
        for sample in transformed_X:
            first_channel_zeros = sample[0, :].detach().cpu().numpy() <= 1e-2
            for i in range(1, sample.shape[0]):
                assert all(val <= 1e-2 for val in sample[i, first_channel_zeros])
        # check that the number of zeros in the masked matrix is +- equal to
        # the mask length
        if isinstance(mask_len_samples, torch.Tensor):
            mask_len_samples = mask_len_samples.detach().cpu()
        assert np.abs(np.sum(first_channel_zeros) - mask_len_samples) <= 1


@pytest.mark.parametrize(
    "bandwidth,fail",
    [
        (2, False),
        (55, True),
        (1, False),
        (0.0, False),
    ],
)
def test_bandstop_filter_transform(rng_seed, random_batch, bandwidth, fail):
    sfreq = 100
    if fail:
        # Check Bandstopfilter with bandwdth higher than max_freq cannot be
        # instantiated
        with pytest.raises(AssertionError):
            transform = BandstopFilter(
                1.0, bandwidth=bandwidth, sfreq=sfreq, random_state=rng_seed
            )
    else:
        transform = BandstopFilter(
            1.0, bandwidth=bandwidth, sfreq=sfreq, random_state=rng_seed
        )

        transformed_batch = transform(*random_batch)
        common_transform_assertions(random_batch, transformed_batch)

        if transform.bandwidth > 0:
            # Transform white noise
            duration_s = 1000
            time = np.arange(0, duration_s, 1 / sfreq)
            rng = check_random_state(rng_seed)
            white_noise = rng.normal(size=time.shape[0])
            batch_size = 5
            n_channels = 2
            X = torch.as_tensor([np.stack([white_noise] * n_channels)] * batch_size)
            transformed_noise, _ = transform(X, torch.zeros(batch_size))
            transformed_noise = transformed_noise[0][0].detach().numpy()

            # Check that the filtered bandwidth is close to filter's bandwidth
            freq, psd = welch(white_noise, fs=sfreq)
            freq, transformed_psd = welch(transformed_noise, fs=sfreq)

            # For this we say that the filtered bandwidth is where the
            # transformed psd is below 10% of the min of the psd of the
            # original signal (after removing boundary glitches)
            filtered_bandwidth = (
                np.sum(transformed_psd < 0.1 * psd[1:-1].min()) * freq.max()
            ) / psd.size
            # We expect the observed bandwidth to be smaller than the double
            # of the filter's one, and greater than half of it
            assert filtered_bandwidth < 2 * transform.bandwidth
            assert filtered_bandwidth > 0.5 * transform.bandwidth


def test_bandstop_freq_range_matches_docstring(rng_seed):
    # notch center freqs should respect bw/2 bounds not 2*bw
    sfreq = 100
    bw = 10
    transform = BandstopFilter(1.0, bandwidth=bw, sfreq=sfreq, random_state=rng_seed)
    X = torch.randn(50, 2, 1000)
    params = transform.get_augmentation_params(X, torch.zeros(50))
    freqs = params["freqs_to_notch"]
    transition = 1
    assert freqs.min() >= transition + bw / 2
    assert freqs.max() <= sfreq / 2 - transition - bw / 2


def _get_frequency_peaks(time, signal, sfreq, min_peak_height=100):
    sp = fftshift(fft(signal))
    freq = fftshift(fftfreq(time.shape[-1], 1 / sfreq))
    peaks_idx, _ = find_peaks(sp, height=min_peak_height)
    return np.array(list(set(np.abs(freq[peaks_idx]))))


@pytest.fixture
def make_sinusoid():
    def _make_sinusoid(sfreq, freq, duration_s, batch_size=1):
        time = torch.arange(0, duration_s, 1 / sfreq)
        sinusoid = torch.cos(2 * np.pi * freq * time)
        return time, torch.stack([torch.stack([sinusoid] * 2)] * batch_size)

    return _make_sinusoid


@pytest.mark.parametrize("shift", [1, 2, 5])
def test_frequency_shift_funcion(make_sinusoid, shift):
    sfreq = 100
    _, sinusoid_epoch = make_sinusoid(sfreq=sfreq, freq=20, duration_s=30)
    transformed_sinusoid = _frequency_shift(sinusoid_epoch, sfreq, shift)[0, 0, :]
    sinusoid = sinusoid_epoch[0, 0, :]
    _, psd_orig = welch(sinusoid, sfreq, nperseg=1024)
    f, psd_shifted = welch(transformed_sinusoid, sfreq, nperseg=1024)
    shift_samples = int(shift * len(f) / f.max())

    rolled_psd = np.roll(psd_orig, shift_samples)[shift_samples:-shift_samples]
    diff = np.abs(psd_shifted[shift_samples:-shift_samples] - rolled_psd)
    assert np.max(diff) / np.max(psd_orig) < 0.4


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
)])
@pytest.mark.parametrize("kind", ["int", "float", "list", "array", "tensor", "device_tensor"])
def test_frequency_shift_places_shift_on_input_device(device, kind):
    X = torch.ones(2, 3, 128, device=device)
    y = torch.tensor([0, 1], device=device)
    shift = {
        "int": 2,
        "float": 2.0,
        "list": [2.0, 2.0],
        "array": np.array([2.0, 2.0]),
        "tensor": torch.tensor([2.0, 2.0]),
        "device_tensor": torch.tensor([2.0, 2.0], device=device),
    }[kind]

    actual, actual_y = frequency_shift(X, y, delta_freq=shift, sfreq=128)

    # The analytic signal of a constant is one, so modulation is a cosine.
    time = torch.arange(128, device=device) / 128
    expected = torch.cos(2 * torch.pi * 2 * time).expand_as(X)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert actual.device == X.device
    assert torch.equal(actual_y, y)
    assert torch.equal(X, torch.ones_like(X))


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
)])
def test_frequency_shift_keeps_gradient_to_host_shift(device):
    X = torch.ones(2, 3, 128, device=device)
    shift = torch.tensor([1.0, -2.0], dtype=torch.float64, requires_grad=True)
    actual, _ = frequency_shift(X, torch.tensor([0, 1], device=device), shift, 128)
    actual.sum().backward()

    time = torch.arange(128, dtype=shift.dtype) / 128
    phase = 2 * torch.pi * shift.detach()[:, None] * time
    expected = -3 * (2 * torch.pi * time * torch.sin(phase)).sum(dim=-1)
    torch.testing.assert_close(shift.grad, expected, rtol=1e-6, atol=1e-6)
    assert shift.grad.device == shift.device


@pytest.mark.parametrize("max_shift", [0.0, 1.0, 2])
@pytest.mark.parametrize("diff", [False, True])
def test_frequency_shift_transform(
    rng_seed,
    random_batch,
    make_sinusoid,
    max_shift,
    diff,
):
    sfreq = 100
    if diff:
        max_shift = nn.Parameter(
            torch.empty(1).fill_(max_shift).to(random_batch[0].device)
        )
    transform = FrequencyShift(
        probability=1.0, sfreq=sfreq, max_delta_freq=max_shift, random_state=rng_seed
    )

    transformed_batch = transform(*random_batch)
    common_transform_assertions(
        random_batch, transformed_batch, diff_param=max_shift if diff else None
    )

    # Transform a pure sinusoid with known frequency...
    freq = 5
    time, sinusoid_batch = make_sinusoid(
        sfreq=sfreq, freq=freq, duration_s=5, batch_size=100
    )
    transformed_sinusoid_batch, _ = transform(sinusoid_batch, torch.zeros(100))
    transformed_sinusoid_batch = transformed_sinusoid_batch[:, 0, :]
    transformed_sinusoid_batch = transformed_sinusoid_batch.detach().numpy()

    # Check that frequencies are shifted
    shifted_frequencies = np.hstack(
        [
            _get_frequency_peaks(time, transformed_sinusoid, sfreq)
            for transformed_sinusoid in transformed_sinusoid_batch
        ]
    )
    effective_frequency_shifts = shifted_frequencies - freq
    if max_shift > 0:  # Unless the allowed shift is 0...
        assert np.abs(effective_frequency_shifts).std() > 0

    # ... and that shifts are within desired range
    assert np.abs(effective_frequency_shifts).max() <= max_shift


@pytest.mark.parametrize("cuda", [False, True])
@pytest.mark.parametrize("grads_on", [False, True])
def test_torch_normalize_vectors(cuda, grads_on):
    device = "cpu"
    if torch.cuda.is_available() and cuda:
        device = "cuda"
    for rr in [
        torch.cat([torch.ones((1, 3)), torch.zeros((1, 3))], dim=0).to(device),
        torch.ones((2, 3), device=device),
        torch.zeros((2, 3), device=device),
    ]:
        if grads_on:
            rr.requires_grad = True

        new_rr = _torch_normalize_vectors(rr)
        assert new_rr.shape == rr.shape
        assert all(
            [
                r in [0, pytest.approx(1)]
                for r in torch.linalg.norm(new_rr, axis=1).cpu().detach().numpy()
            ]
        )


@pytest.mark.parametrize(
    "axis,permutation",
    [("x", [0, 4, 5, 3, 1, 2]), ("y", [3, 1, 5, 0, 4, 2]), ("z", [3, 4, 2, 0, 1, 5])],
)
def test_rbf_sensors_rotation_swaps_opposite_electrodes(axis, permutation):
    """A half turn maps the six axis-aligned electrodes onto known channels."""
    positions = torch.cat([torch.eye(3), -torch.eye(3)], dim=1)
    X = torch.arange(2 * 6 * 5).float().reshape(2, 6, 5)

    actual, _ = sensors_rotation(
        X, torch.zeros(2), positions, axis, [180, 180], spherical_splines=False
    )

    torch.testing.assert_close(actual, X[:, permutation])


def test_sensors_rotation_functional():
    channels = ["C4", "C3"]
    batch_size = 5
    positions_matrix = torch.as_tensor(
        _get_standard_10_20_positions(ordered_ch_names=channels), dtype=torch.float
    )
    signal_length = 300
    zero_one_X = torch.stack(
        [torch.zeros(signal_length), torch.ones(signal_length)]
    ).repeat(batch_size, 1, 1)
    angles = [180] * batch_size
    transformed_X, _ = sensors_rotation(
        zero_one_X,
        torch.zeros(batch_size),
        positions_matrix,
        "z",
        angles,
        spherical_splines=True,
    )
    expected_X = torch.stack(
        [torch.ones(signal_length), torch.zeros(signal_length)]
    ).repeat(batch_size, 1, 1)
    assert torch.all(torch.abs(expected_X - transformed_X) < 0.02)


def test_sensors_rotation_float32_positions():
    """Float32 positions work and match float64 positions under the same seed."""
    positions = torch.as_tensor(
        _get_standard_10_20_positions(ordered_ch_names=["C4", "C3"]),
        dtype=torch.float32,
    )
    X = torch.randn(3, 2, 50)
    y = torch.zeros(3)

    transformed_X, _ = SensorsRotation(
        probability=1.0, sensors_positions_matrix=positions, random_state=0
    )(X, y)
    expected_X, _ = SensorsRotation(
        probability=1.0, sensors_positions_matrix=positions.double(), random_state=0
    )(X, y)

    assert transformed_X.shape == X.shape
    torch.testing.assert_close(transformed_X, expected_X)


@pytest.mark.parametrize(
    "rotation", [SensorsXRotation, SensorsYRotation, SensorsZRotation]
)
def test_sensors_rotation_channel_names(rotation):
    montage = make_standard_montage(resolve_montage_name("standard_1020"))
    positions = montage.get_positions()["ch_pos"]
    expected = np.stack([positions[name] for name in ("Fp1", "Fp2", "C3")]).T
    transform = rotation(1.0, (name for name in ["FP1", "Fp2", "c3"]))
    np.testing.assert_array_equal(transform.sensors_positions_matrix, expected)


def test_standard_positions_of_raw_keep_eeg_channels():
    positions = make_standard_montage(resolve_montage_name("standard_1020"))
    positions = positions.get_positions()["ch_pos"]
    info = mne.create_info(["C3", "STI 014", "Cz"], 100.0, ["eeg", "stim", "eeg"])
    raw = mne.io.RawArray(np.zeros((3, 10)), info, verbose=False)
    expected = np.stack([positions["C3"], positions["Cz"]]).T
    np.testing.assert_array_equal(_get_standard_10_20_positions(raw), expected)


@pytest.mark.parametrize(
    "rotation", [SensorsXRotation, SensorsYRotation, SensorsZRotation]
)
def test_sensors_rotation_rejects_unknown_channels(rotation):
    with pytest.raises(ValueError, match="EOG.*AUX"):
        rotation(1.0, ["C3", "EOG", "AUX"])
    with pytest.raises(ValueError, match="repeats a channel"):
        rotation(1.0, ["Fp1", "FP1", "C3"])
    for names in ([], ["C3", None]):
        with pytest.raises(ValueError, match="non-empty list of str"):
            rotation(1.0, names)


@pytest.mark.parametrize(
    "rotation,max_degrees,fail,diff",
    [
        (SensorsXRotation, 15, False, False),
        (SensorsYRotation, 15, False, False),
        (SensorsZRotation, 15, False, False),
        (SensorsZRotation, -15, True, False),
    ],
)
def test_sensors_rotation_transforms(
    rng_seed,
    random_batch,
    rotation,
    max_degrees,
    fail,
    diff,
):
    channels = ["O2", "C4", "C3", "F4", "F3", "O1"]
    if fail:
        # Check Bandstopfilter with bandwdth higher than max_freq cannot be
        # instantiated
        with pytest.raises(AssertionError):
            transform = rotation(
                1.0,
                channels,
                max_degrees=max_degrees,
                random_state=rng_seed,
            )
    else:
        X, y = random_batch
        X = X[:, :6, :]
        cropped_random_batch = X, y
        if diff:
            max_degrees = nn.Parameter(torch.empty(1).fill_(max_degrees).to(X.device))
        transform = rotation(
            1.0,
            channels,
            max_degrees=max_degrees,
            random_state=rng_seed,
        )
        transformed_batch = transform(*cropped_random_batch)
        common_transform_assertions(
            cropped_random_batch,
            transformed_batch,
            diff_param=max_degrees if diff else None,
        )


@pytest.mark.parametrize(
    "alpha,beta_per_sample", [(0.5, False), (0.5, True), (-0.1, True)]
)
def test_mixup_transform(rng_seed, random_batch, alpha, beta_per_sample):
    transform = Mixup(alpha=alpha, beta_per_sample=beta_per_sample, random_state=rng_seed)
    batch_size = random_batch[0].shape[0]
    random_batch = (random_batch[0], torch.arange(batch_size))
    X, y = random_batch
    transformed_batch = transform(*random_batch)

    X_t, y_t = transformed_batch
    idx, idx_perm, lam = y_t

    # y_t[0] should equal y
    assert torch.equal(idx.cpu(), y)
    # basic mixup
    for i in range(batch_size):
        mixed = lam[i] * X[i] + (1 - lam[i]) * X[idx_perm[i]]
        assert torch.equal(X_t[i], mixed)
    # all lam should be equal
    if not beta_per_sample:
        assert torch.equal(lam, torch.ones_like(lam) * lam[0])
    # no mixup
    if alpha < 0:
        assert torch.equal(lam, torch.ones_like(lam))
        assert torch.equal(X_t, X)


def test_mixup_float32_batch_with_float64_default():
    X = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    y = torch.tensor([0, 1])
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        mixed, (_, _, lam) = Mixup(alpha=0.5, random_state=0)(X, y)
    finally:
        torch.set_default_dtype(original_dtype)

    assert mixed.dtype == X.dtype
    assert lam.dtype == X.dtype


@pytest.mark.parametrize("transform_cls", [Mixup, CutMix])
@pytest.mark.parametrize("beta_per_sample", [False, True])
@pytest.mark.parametrize("trailing_shape", [(), (1,), (2,)])
@pytest.mark.parametrize("target_dtype", [torch.float32, torch.float64])
def test_mixup_preserves_fractional_target_contract(
    rng_seed,
    random_batch,
    transform_cls,
    beta_per_sample,
    trailing_shape,
    target_dtype,
):
    """Mixed targets preserve every target value, dimension, dtype, and device."""
    X, _ = random_batch
    batch_size = X.shape[0]
    n_target_values = batch_size * max(1, np.prod(trailing_shape, dtype=int))
    y = (
        torch.arange(n_target_values, device=X.device, dtype=target_dtype)
        .add(0.25)
        .reshape(batch_size, *trailing_shape)
    )

    _, (y_a, y_b, lam) = transform_cls(
        alpha=0.5,
        beta_per_sample=beta_per_sample,
        random_state=rng_seed,
    )(X, y)

    assert torch.equal(y_a, y)
    assert y_a.shape == y_b.shape == y.shape
    assert y_a.dtype == y_b.dtype == target_dtype
    assert y_a.device == y_b.device == y.device

    expected_rows = y.reshape(batch_size, -1)
    actual_rows = y_b.reshape(batch_size, -1)
    expected_order = expected_rows[:, 0].argsort()
    actual_order = actual_rows[:, 0].argsort()
    assert torch.equal(actual_rows[actual_order], expected_rows[expected_order])
    assert lam.shape == (batch_size,)
    assert lam.dtype == X.dtype
    assert lam.device == X.device


@pytest.mark.parametrize("transform_cls", [Mixup, CutMix])
@pytest.mark.parametrize("beta_per_sample", [False, True])
def test_mixup_preserves_unbatched_fractional_target(transform_cls, beta_per_sample):
    """An unbatched example keeps its fractional target after internal batching."""
    X = torch.randn(3, 20)
    y = torch.tensor(1.75, dtype=torch.float64)

    transformed_X, (y_a, y_b, lam) = transform_cls(
        alpha=0.5,
        beta_per_sample=beta_per_sample,
        random_state=0,
    )(X, y)

    assert transformed_X.shape == X.shape
    assert torch.equal(y_a, y.reshape(1))
    assert torch.equal(y_b, y.reshape(1))
    assert y_a.dtype == y_b.dtype == y.dtype
    assert y_a.device == y_b.device == y.device
    assert lam.shape == (1,)


@pytest.mark.parametrize(
    "alpha,beta_per_sample", [(0.5, False), (0.5, True), (-0.1, True)]
)
def test_cutmix_transform(rng_seed, random_batch, alpha, beta_per_sample):
    transform = CutMix(alpha=alpha, beta_per_sample=beta_per_sample, random_state=rng_seed)
    batch_size = random_batch[0].shape[0]
    random_batch = (random_batch[0], torch.arange(batch_size))
    X, y = random_batch
    transformed_batch = transform(*random_batch)

    X_t, (y_a, y_b, lam) = transformed_batch

    assert torch.equal(y_a.cpu(), y)
    assert torch.sort(y_b.cpu()).values.equal(y)
    if alpha < 0:  # no cut
        assert torch.equal(lam, torch.ones_like(lam))
        assert torch.equal(X_t, X)
    for i in range(batch_size):
        if y_b[i] == i:  # paired with itself: nothing visibly changes
            assert torch.equal(X_t[i], X[i])
            continue
        cut = (X_t[i] != X[i]).any(dim=0).nonzero().flatten()
        if len(cut):  # one contiguous region...
            assert torch.equal(cut, torch.arange(cut[0], cut[-1] + 1).to(cut))
        expected = X[i].clone()  # ...taken from the paired example
        expected[:, cut] = X[y_b[i]][:, cut]
        assert torch.equal(X_t[i], expected)
        assert lam[i].item() == pytest.approx(1 - len(cut) / X.shape[2])


def test_cutmix_functional_exact_region():
    """cutmix pastes exactly the requested region and reports its lam_eff."""
    X = torch.arange(2 * 3 * 10, dtype=torch.float32).reshape(2, 3, 10)
    y = torch.tensor([0, 1])

    X_t, (y_a, y_b, lam) = cutmix(
        X,
        y,
        idx_perm=torch.tensor([1, 0]),
        cut_t_start=torch.tensor([2, 0]),
        cut_t_len=torch.tensor([3, 0]),
    )

    expected = X.clone()
    expected[0, :, 2:5] = X[1, :, 2:5]
    assert torch.equal(X_t, expected)
    assert torch.equal(y_a, y)
    assert torch.equal(y_b, torch.tensor([1, 0]))
    assert torch.allclose(lam, torch.tensor([0.7, 1.0]))


def test_cutmix_cut_ratio_is_one_minus_lam():
    """The cut covers 1 - lam of the trial (paper's area ratio, in 1-D)."""
    X = torch.randn(32, 2, 100)
    # alpha -> inf pins lam to 0.5: at most half of each trial is cut
    _, (_, _, lam) = CutMix(alpha=1e6, beta_per_sample=True, random_state=0)(
        X, torch.zeros(32)
    )
    assert lam.min() >= 0.5
    assert torch.isclose(lam.min(), torch.tensor(0.5))


MONTAGE_10_20 = [
    "Fz",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "P1",
    "Pz",
    "P2",
    "POz",
]


@pytest.fixture()
def dataset():
    return concat_windows_dataset(concat_ds_targets())


@pytest.mark.parametrize("probability", [0, 0.5, 1])
def test_segmentation_reconstruction_with_EEGClassifier(dataset, probability):

    transform = SegmentationReconstruction(probability=probability)

    model = ShallowFBCSPNet(n_times=750, n_chans=4, n_outputs=2)

    clf = EEGClassifier(
        module=model,
        optimizer=torch.optim.Adam,
        iterator_train=AugmentedDataLoader,
        iterator_train__transforms=transform,
        batch_size=5,
        max_epochs=1,
        classes=[0, 1],
        train_split=predefined_split(dataset),
        verbose=0,
    )

    _ = clf.fit(X=dataset)


def test_segmentation_reconstruction_automatic_n_segments_not_stored():
    transform = SegmentationReconstruction(probability=1.0, random_state=0)
    for n_times in (1000, 20):
        X = torch.rand(4, 2, n_times)
        y = torch.tensor([0, 1, 0, 1])
        transformed_X, _ = transform(X, y)
        assert transformed_X.shape == X.shape
        assert transform.n_segments is None


@pytest.mark.parametrize("n_segments", [1, 3, 5, 10, None, 50])
def test_segmentation_reconstruction_transform(
        time_aranged_batch,
        n_segments,
):
    X, _ = time_aranged_batch
    transform = SegmentationReconstruction(
        probability=1.0,
        n_segments=n_segments,
    )
    common_transform_assertions(
        time_aranged_batch, transform(*time_aranged_batch), X
    )


def test_segmentation_rec_with_large_n_segments(time_aranged_batch):
    X, _ = time_aranged_batch
    transform = SegmentationReconstruction(
        probability=1.0,
        n_segments=100,
    )
    with pytest.raises(ValueError):
        common_transform_assertions(
            time_aranged_batch, transform(*time_aranged_batch), X
        )


def test_segmentation_reconstruction_remainder_uses_final_donor():
    X = torch.arange(1, 21).reshape(2, 1, 10).float()
    y = torch.zeros(2, dtype=torch.long)
    transformed_X, transformed_y = SegmentationReconstruction.operation(
        X, y, n_segments=3, data_classes=[(0, X)],
        rand_indices={0: np.array([[1, 0, 1], [0, 1, 0]])},
        idx_shuffle=np.array([1, 0]),
    )
    expected = torch.tensor([
        [[1, 2, 3, 14, 15, 16, 7, 8, 9, 10]],
        [[11, 12, 13, 4, 5, 6, 17, 18, 19, 20]],
    ]).float()
    torch.testing.assert_close(transformed_X, expected, rtol=0, atol=0)
    torch.testing.assert_close(transformed_y, y)


@pytest.mark.parametrize(
    "max_mask_ratio, n_segments, fail",
    [
        (3, 1, True),
        (0, 1, True),
        (0.2, 1, False),
        (0.2, -1, True),
        (0.2, 2, False),
        (1., 3, False),
        (1., 1, False),  # full-window mask
    ],
)
def test_mask_encoding_transform(
        rng_seed,
        max_mask_ratio,
        n_segments,
        fail,
):
    if fail:
        with pytest.raises(AssertionError):
            # Check max_mask_ratio cannot be outside interval [0,1] and
            # n_segments must be a positive integer
            transform = MaskEncoding(
                1.0, max_mask_ratio=max_mask_ratio,
                n_segments=n_segments,
                random_state=rng_seed,
            )
            # Check n_segments cannot be higher than (max_mask_ratio * window_size)
            ones_batch = ones_and_zeros_batch()
            common_transform_assertions(
                ones_batch, transform(*ones_batch)
            )
    else:
        ones_batch = ones_and_zeros_batch()
        transform = MaskEncoding(
            1.0, max_mask_ratio=max_mask_ratio,
            n_segments=n_segments, random_state=rng_seed,
        )

        transformed_batch = transform(*ones_batch)
        common_transform_assertions(
            ones_batch, transformed_batch
        )

        # check that the number of zeros in the masked matrix is at least
        # segment_length
        transformed_X = transformed_batch[0]
        _, _, n_times = transformed_X.shape

        segment_length = int((n_times * max_mask_ratio) / n_segments)
        for sample in transformed_X:
            # check that the number of zeros in the masked matrix is at least
            # segment_length
            assert np.sum(sample[0, :].detach().cpu().numpy() == 0) >= segment_length


def test_amplitude_scale_transform_runs_with_default_random_state():
    # class path used to crash in torch.Generator.manual_seed
    X = torch.randn(4, 8, 50)
    y = torch.zeros(4)

    out_default, _ = AmplitudeScale(probability=1.0)(X, y)
    assert out_default.shape == X.shape

    out_seeded, _ = AmplitudeScale(probability=1.0, random_state=42)(X, y)
    assert out_seeded.shape == X.shape

    out_id, _ = AmplitudeScale(probability=1.0, interval=(1.0, 1.0), random_state=0)(
        X, y
    )
    assert torch.equal(out_id, X)


def test_band_rotation_transform_seed_reproducibility():
    """Two ``BandRotation`` instances built with the same seed produce
    bit-identical outputs on the same input."""
    X = torch.randn(4, 32, 64)
    kw = dict(
        probability=1.0, num_bands=2, electrodes_per_band=16,
        band_offsets=(-1, 0, 1), max_temporal_jitter=4,
    )
    out_a = BandRotation(**kw, random_state=123)(X)
    out_b = BandRotation(**kw, random_state=123)(X)
    assert torch.equal(out_a, out_b)
    # Probability=0 path: input passes through.
    assert torch.equal(BandRotation(**{**kw, "probability": 0.0})(X), X)


def test_trivial_augment_transform():
    X = torch.from_numpy(np.random.RandomState(31).randn(200, 8, 100)).float()
    y = torch.arange(200) % 4
    common_transform_assertions((X, y), TrivialAugment(random_state=0)(X, y))


def test_trivial_augment_pool():
    default_ops = [
        "TimeReverse",
        "SignFlip",
        "FTSurrogate",
        "ChannelsDropout",
        "ChannelsShuffle",
        "SmoothTimeMask",
        "GaussianNoise",
        "AmplitudeScale",
    ]
    assert TrivialAugment().op_names == default_ops
    assert TrivialAugment(sfreq=250).op_names == default_ops + [
        "BandstopFilter",
        "FrequencyShift",
    ]
    positions = _get_standard_10_20_positions(ordered_ch_names=MONTAGE_10_20)
    assert TrivialAugment(sensors_positions_matrix=positions).op_names == (
        default_ops + ["SensorsRotation"]
    )
    with pytest.raises(ValueError, match="too small"):
        TrivialAugment(sfreq=6)
    with pytest.raises(ValueError, match="num_bins"):
        TrivialAugment(num_bins=0)


def test_trivial_augment_per_example_strengths():
    """Strengths are sampled per example (not per batch) from the grid."""
    transform = TrivialAugment(num_bins=4, random_state=2)
    grid = [1.0, 2.0, 3.0, 4.0]
    # white-box: a single deterministic op, so each row's scale is its strength
    transform._pool = [("Scale", grid, [lambda X, y, s=s: (X * s, y) for s in grid])]
    X = torch.from_numpy(np.random.RandomState(5).randn(100, 8, 50)).float()
    y = torch.zeros(100)
    tr_X, tr_y = transform(X, y)
    row_scale = (tr_X / X).mean(dim=(1, 2))
    assert all(torch.isclose(s, torch.tensor(grid)).any() for s in row_scale)
    assert row_scale.unique().numel() > 1
    assert torch.equal(tr_y, y)


def test_trivial_augment_picklable():
    # DataLoader workers pickle the transform; the copy must keep the rng state
    transform = TrivialAugment(sfreq=250, random_state=0)
    restored = pickle.loads(pickle.dumps(transform))  # nosec B301 - own object
    # windows long enough for BandstopFilter's default filter length
    X = torch.from_numpy(np.random.RandomState(3).randn(32, 8, 2000)).float()
    y = torch.zeros(32)
    tr_a, y_a = transform(X, y)
    tr_b, y_b = restored(X, y)
    assert torch.equal(tr_a, tr_b) and torch.equal(y_a, y_b)


@pytest.mark.parametrize(
    "augmentation,kwargs",
    [
        (IdentityTransform, {"probability": 0.5}),
        (AmplitudeScale, {"probability": 0.5}),
        (
            BandRotation,
            # random_batch is 22 channels → 2 bands × 11 electrodes
            {"probability": 0.5, "num_bands": 2, "electrodes_per_band": 11},
        ),
        (BandstopFilter, {"probability": 0.5, "sfreq": 100}),
        (ChannelsDropout, {"probability": 0.5}),
        (ChannelsShuffle, {"probability": 0.5}),
        (FrequencyShift, {"probability": 0.5, "sfreq": 100}),
        (FTSurrogate, {"probability": 0.5}),
        (GaussianNoise, {"probability": 0.5}),
        (SignFlip, {"probability": 0.5}),
        (SmoothTimeMask, {"probability": 0.5}),
        (TimeReverse, {"probability": 0.5}),
        (ChannelsSymmetry, {"probability": 0.5, "ordered_ch_names": MONTAGE_10_20}),
        (SensorsXRotation, {"probability": 0.5, "ordered_ch_names": MONTAGE_10_20}),
        (SensorsYRotation, {"probability": 0.5, "ordered_ch_names": MONTAGE_10_20}),
        (SensorsZRotation, {"probability": 0.5, "ordered_ch_names": MONTAGE_10_20}),
        (SegmentationReconstruction, {"probability": 0.5}),
        (MaskEncoding, {"probability": 0.5}),
        (TrivialAugment, {"probability": 0.5, "sfreq": 100}),
    ],
)
def test_set_params(augmented_mock_clf, augmentation, kwargs, random_batch):
    """Asserts that changing the parameters of a classifier instantiated with
    the `AugmentedDataLoader` is possible. Ensures that
    `braindecode.augmentation` is consistent with `Skorch` API.
    """
    augmented_mock_clf.set_params(iterator_train__transforms=augmentation(**kwargs))
    augmented_mock_clf.set_params(train_split=predefined_split(random_batch))
    assert isinstance(
        augmented_mock_clf.train_split, type(predefined_split(random_batch))
    )


@pytest.mark.parametrize("n_times", [31, 32])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="Apple MPS not available"
    ))],
)
def test_ft_surrogate_shared_phase_preserves_cross_spectrum(n_times, device):
    x = torch.randn(2, 3, n_times, generator=torch.Generator().manual_seed(4))
    y = torch.arange(2, device=device)
    transformed, labels = FTSurrogate(1.0, random_state=2)(x.to(device), y)
    assert not torch.allclose(transformed.cpu(), x)
    torch.testing.assert_close(labels, y)
    before = torch.fft.rfft(x.double())
    after = torch.fft.rfft(transformed.cpu().double())
    torch.testing.assert_close(
        after * after[:, :1].conj(), before * before[:, :1].conj(),
        atol=5e-5, rtol=1e-5,
    )


def test_mask_encoding_reaches_last_sample():
    X = torch.ones(100, 2, 10)
    tr_X, _ = MaskEncoding(1, max_mask_ratio=0.3, random_state=0)(X, torch.arange(100))
    assert (tr_X[..., -1] == 0).any()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Apple MPS not available"
)
@pytest.mark.parametrize(
    "make_transform",
    [
        lambda: SmoothTimeMask(1.0, mask_len_samples=20, random_state=0),
        lambda: FrequencyShift(1.0, sfreq=100, max_delta_freq=2, random_state=0),
        lambda: SensorsZRotation(
            1.0, ordered_ch_names=["Fz", "Cz", "Pz", "C3", "C4", "O1"], random_state=0
        ),
        lambda: FTSurrogate(1.0, random_state=0),
    ],
    ids=["SmoothTimeMask", "FrequencyShift", "SensorsZRotation", "FTSurrogate"],
)
def test_transforms_run_on_mps(make_transform):
    # MPS has no float64: the sampled parameters must not be float64 there
    X = torch.randn(4, 6, 200, generator=torch.Generator().manual_seed(0))
    y = torch.arange(4)
    out_cpu, _ = make_transform()(X, y)
    out_mps, _ = make_transform()(X.to("mps"), y.to("mps"))
    assert out_mps.device.type == "mps" and out_mps.dtype == torch.float32
    torch.testing.assert_close(out_mps.cpu(), out_cpu, rtol=1e-4, atol=1e-4)



def test_label_smoothing_transform(rng_seed, random_batch):
    X, _ = random_batch
    batch_size = X.shape[0]
    num_classes, epsilon = 4, 0.1
    y = torch.arange(batch_size) % num_classes

    X_t, y_t = LabelSmoothing(epsilon, num_classes, random_state=rng_seed)(X, y)

    assert torch.equal(X_t, X)
    expected = (
        torch.nn.functional.one_hot(y, num_classes) * (1.0 - epsilon)
        + epsilon / num_classes
    )
    assert y_t.shape == (batch_size, num_classes)
    assert y_t.dtype == X.dtype
    assert torch.allclose(y_t, expected.to(y_t.dtype))
    assert torch.allclose(y_t.sum(-1), torch.ones(batch_size, dtype=y_t.dtype))


def test_label_smoothing_zero_epsilon_returns_one_hot():
    X = torch.randn(3, 2, 10)
    y = torch.tensor([0, 2, 1])
    _, y_t = LabelSmoothing(0.0, 3)(X, y)
    assert torch.equal(y_t, torch.nn.functional.one_hot(y, 3).float())


def test_label_smoothing_smooths_existing_distributions():
    X = torch.randn(4, 2, 10)
    y = torch.tensor([0, 1, 2, 1])
    _, y_first = LabelSmoothing(0.2, 3)(X, y)
    # smoothing an already-smoothed batch interpolates it toward uniform
    _, y_second = LabelSmoothing(0.5)(X, y_first)
    assert torch.allclose(y_second, y_first * 0.5 + 0.5 / 3, atol=1e-6)
    assert torch.allclose(y_second.sum(-1), torch.ones(4))


def test_label_smoothing_num_classes_must_match_distributions():
    X = torch.randn(2, 2, 10)
    y = torch.nn.functional.one_hot(torch.tensor([0, 1]), 3).float()
    with pytest.raises(ValueError, match="does not match"):
        LabelSmoothing(0.1, num_classes=5)(X, y)


def test_label_smoothing_rejects_invalid_params():
    X = torch.randn(2, 2, 10)
    y = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="epsilon"):
        LabelSmoothing(1.5)(X, y)
    with pytest.raises(ValueError, match="epsilon"):
        LabelSmoothing(-0.1)(X, y)
    with pytest.raises(ValueError, match="num_classes"):
        LabelSmoothing(0.1, num_classes=1)(X, y)
    with pytest.raises(ValueError, match="num_classes is required"):
        LabelSmoothing(0.1)(X, y)


def test_label_smoothing_rejects_out_of_range_class_indices():
    X = torch.randn(2, 2, 10)
    with pytest.raises(ValueError, match="outside"):
        LabelSmoothing(0.1, num_classes=2)(X, torch.tensor([0, 2]))


def test_label_smoothing_deterministic_given_seed():
    X = torch.randn(4, 2, 10)
    y = torch.tensor([0, 1, 0, 1])
    y_a = LabelSmoothing(0.3, 2, random_state=7)(X, y)[1]
    y_b = LabelSmoothing(0.3, 2, random_state=7)(X, y)[1]
    assert torch.equal(y_a, y_b)


def test_label_smoothing_unbatched_target():
    X = torch.randn(3, 20)
    _, y_t = LabelSmoothing(0.2, 3)(X, torch.tensor(1))
    assert y_t.shape == (1, 3)
    assert y_t[0, 1] == pytest.approx(0.8 + 0.2 / 3)


def test_label_smoothing_composes_before_mixup(rng_seed, random_batch):
    X, _ = random_batch
    batch_size = X.shape[0]
    num_classes = 3
    y = torch.arange(batch_size) % num_classes
    smoothing = LabelSmoothing(0.1, num_classes, random_state=rng_seed)
    _, y_smooth = smoothing(X, y)
    _, (y_a, y_b, lam) = Compose(
        [smoothing, Mixup(alpha=0.5, random_state=rng_seed)]
    )(X, y)
    assert torch.equal(y_a, y_smooth)
    assert lam.shape == (batch_size,)


def test_label_smoothing_in_augmented_loader(rng_seed):
    X = torch.randn(6, 2, 20)
    y = torch.tensor([0, 1, 2, 1, 0, 2])
    transform = LabelSmoothing(0.1, 3, random_state=rng_seed)
    # n_augmentation=0 (in place): the fixed-expansion mode cannot keep the
    # unsmoothed original targets next to the reshaped smoothed copies
    loader = AugmentedDataLoader(
        torch.utils.data.TensorDataset(X, y),
        transforms=transform,
        batch_size=6,
    )
    X_aug, y_aug = next(iter(loader))
    assert torch.equal(X_aug, X)
    _, y_expected = transform(X, y)
    assert torch.equal(y_aug, y_expected)


def test_spherical_rotation_keeps_float64():
    X = torch.randn(2, 3, 16, dtype=torch.float64)
    positions = torch.randn(3, 3, dtype=torch.float64)
    angles = torch.tensor([10.0, -20.0], dtype=torch.float64)
    args = (torch.zeros(2), positions, "z", angles, True)
    rotated, _ = sensors_rotation(X, *args)
    assert rotated.dtype == torch.float64
    in_float32, _ = sensors_rotation(X.float(), *args)
    torch.testing.assert_close(rotated.float(), in_float32, atol=1e-4, rtol=1e-4)
