# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
# License: BSD-3

import os
import tempfile
import warnings
from unittest import mock

import h5py
import mne
import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.utils import check_random_state

from braindecode.util import (
    _cov_and_var_to_corr,
    _cov_to_corr,
    channel_type_of,
    corr,
    cov,
    create_mne_dummy_raw,
    get_balanced_batches,
    np_to_th,
    read_all_file_names,
    resolve_montage_name,
    set_random_seeds,
    th_to_np,
)

# the functions deprecated in #1734 warn on each call; test_orphan_deprecations checks it
pytestmark = pytest.mark.filterwarnings(
    "ignore:.*will be removed in braindecode 2.2:FutureWarning"
)


def test_create_mne_dummy_raw(tmp_path):
    n_channels, n_times, sfreq = 2, 10000, 100
    raw, fnames = create_mne_dummy_raw(
        n_channels, n_times, sfreq, savedir=tmp_path, save_format=["fif", "hdf5"]
    )

    assert isinstance(raw, mne.io.RawArray)
    assert len(raw.ch_names) == n_channels
    assert raw.n_times == n_times
    assert raw.info["sfreq"] == sfreq
    assert isinstance(fnames, dict)
    assert os.path.isfile(fnames["fif"])
    assert os.path.isfile(fnames["hdf5"])

    _ = mne.io.read_raw_fif(fnames["fif"], preload=False, verbose=None)
    with h5py.File(fnames["hdf5"], "r") as hf:
        _ = np.array(hf["fake_raw"])


def test_set_random_seeds_raise_value_error():
    with pytest.raises(
        ValueError, match="cudnn_benchmark expected to be bool or None, got 'abc'"
    ):
        set_random_seeds(100, True, "abc")


def test_set_random_seeds_warning():
    torch.backends.cudnn.benchmark = True
    with pytest.warns(
        UserWarning,
        match="torch.backends.cudnn.benchmark was set to True which may results in "
        "lack of reproducibility. In some cases to ensure reproducibility you "
        "may need to set torch.backends.cudnn.benchmark to False.",
    ):
        set_random_seeds(100, True)


def test_set_random_seeds_with_valid_cudnn_benchmark():
    with mock.patch("torch.backends.cudnn") as mock_cudnn:
        # Test with cudnn_benchmark = True
        set_random_seeds(42, cuda=True, cudnn_benchmark=True)
        assert mock_cudnn.benchmark is True

        # Test with cudnn_benchmark = False
        set_random_seeds(42, cuda=True,
                         cudnn_benchmark=False)
        assert mock_cudnn.benchmark is False


def test_set_random_seeds_with_invalid_cudnn_benchmark():
    with pytest.raises(ValueError):
        set_random_seeds(42, cuda=True,
                         cudnn_benchmark='invalid_type')


def test_th_to_np_data_preservation():
    # Test with different data types
    for dtype in [torch.float32, torch.int32]:
        tensor = torch.tensor([1, 2, 3], dtype=dtype)
        np_array = th_to_np(tensor)
        assert np_array.dtype == tensor.numpy().dtype
        # Corrected attribute access
        assert_array_equal(np_array, tensor.numpy())


def test_th_to_np_on_cpu():
    # Create a tensor on CPU
    cpu_tensor = torch.tensor([1, 2, 3], dtype=torch.float32)
    np_array = th_to_np(cpu_tensor)
    # Check the type and data of the numpy array
    assert isinstance(np_array, np.ndarray)
    assert np_array.dtype == cpu_tensor.numpy().dtype
    # Correct way to check dtype
    assert_array_equal(np_array, cpu_tensor.numpy())


def test_cov_basic():
    # Create two simple identical arrays
    a = np.array([[1, 2, 3], [4, 5, 6]])
    b = np.array([[1, 2, 3], [4, 5, 6]])
    expected_cov = np.array([[1, 1], [1, 1]])  # Calculated expected covariance
    computed_cov = cov(a, b)
    assert_allclose(computed_cov, expected_cov, rtol=1e-5)


def test_cov_dimension_mismatch():
    # Arrays with mismatched sample size should raise an error
    a = np.array([[1, 2], [3, 4]])
    b = np.array([[1, 2, 3]])
    with pytest.raises(ValueError):
        cov(a, b)


def test_np_to_th_basic_conversion():
    # Convert a simple list to tensor
    data = [1, 2, 3]
    tensor = np_to_th(data)
    assert torch.is_tensor(tensor)
    assert_array_equal(tensor.numpy(), np.array(data))


def test_np_to_th_dtype_conversion():
    # Convert and specify dtype
    data = [1.0, 2.0, 3.0]
    tensor = np_to_th(data, dtype=np.float32)
    assert tensor.dtype == torch.float32


def test_np_to_th_requires_grad():
    # Check requires_grad attribute
    data = np.array([1.0, 2.0, 3.0])
    tensor = np_to_th(data, requires_grad=True)
    assert tensor.requires_grad is True


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="Requires CUDA support")
def test_np_to_th_pin_memory():
    # Create a numpy array
    data = np.array([1, 2, 3])

    # Convert the numpy array to a tensor with pin_memory=True
    tensor = np_to_th(data, pin_memory=True)
    # Check if the tensor is pinned in memory
    assert tensor.is_pinned() is True
    # Convert the numpy array to a tensor with pin_memory=False
    tensor = np_to_th(data, pin_memory=False)
    # Check if the tensor is not pinned in memory
    assert tensor.is_pinned() is False

def test_np_to_th_requires_grad_unsupported_dtype():
    # Attempt to set requires_grad on an unsupported dtype (integers)
    data = np.array([1, 2, 3])
    with pytest.raises(RuntimeError,
                       match="Only Tensors of floating point and complex dtype can require gradients"):
        np_to_th(data, requires_grad=True)


def test_np_to_th_tensor_options():
    # Additional tensor options like device
    data = [1, 2, 3]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tensor = np_to_th(data, device=device)
    assert tensor.device.type == device


def test_np_to_th_single_number_conversion():
    # Single number conversion to tensor
    data = 42
    tensor = np_to_th(data)
    assert torch.is_tensor(tensor)
    assert tensor.item() == 42  # Check if the value is correct


def test_cov_and_var_to_corr_zero_variance():
    # Scenario with zero variance, expecting result to handle divide by zero
    this_cov = np.array([[1, 0],
                         [0, 1]])
    var_a = np.array([0, 1])  # Zero variance in the first variable
    var_b = np.array([1, 0])  # Zero variance in the second variable
    calculated_corr = _cov_and_var_to_corr(this_cov, var_a, var_b)

    # Expected correlation matrix
    expected_corr = np.array([[np.inf, np.nan],
                               [0, np.inf]])
    assert_array_equal(calculated_corr, expected_corr)


def test_cov_and_var_to_corr_single_element():
    # Testing with single-element arrays
    this_cov = np.array([[1]])
    var_a = np.array([1])
    var_b = np.array([1])
    expected_corr = np.array([[1]])
    calculated_corr = _cov_and_var_to_corr(this_cov, var_a, var_b)
    assert_array_equal(calculated_corr, expected_corr)



def test_cov_to_corr_unbiased():
    # Create datasets a and b with known covariance and variance characteristics
    a = np.array([[1, 2, 3, 4],
                  [2, 3, 4, 5]])
    b = np.array([[1, 3, 5, 7],
                  [5, 6, 7, 8]])
    # Covariance between the features of a and b
    # Calculating covariance manually for known values
    demeaned_a = a - np.mean(a, axis=1, keepdims=True)
    demeaned_b = b - np.mean(b, axis=1, keepdims=True)
    this_cov = np.dot(demeaned_a, demeaned_b.T) / (b.shape[1] - 1)

    # Compute expected correlation using standard formulas for correlation
    var_a = np.var(a, axis=1, ddof=1)
    var_b = np.var(b, axis=1, ddof=1)
    expected_divisor = np.outer(np.sqrt(var_a), np.sqrt(var_b))
    expected_corr = this_cov / expected_divisor

    # Compute correlation using the function
    calculated_corr = _cov_to_corr(this_cov, a, b)

    # Assert that the calculated correlation matches the expected correlation
    assert_allclose(calculated_corr, expected_corr, rtol=1e-5)


def test_balanced_batches_basic():
    n_trials = 100
    seed = 42
    rng = check_random_state(seed)
    n_batches = 10
    batches = get_balanced_batches(n_trials, rng, shuffle=False,
                                   n_batches=n_batches)

    # Check correct number of batches
    assert len(batches) == n_batches

    # Check balanced batch sizes
    all_batch_sizes = [len(batch) for batch in batches]
    max_size = max(all_batch_sizes)
    min_size = min(all_batch_sizes)
    assert max_size - min_size <= 1

    # Check if all indices are unique and accounted for
    all_indices = np.concatenate(batches)
    assert np.array_equal(np.sort(all_indices), np.arange(n_trials))


def test_balanced_batches_with_batch_size():
    n_trials = 105
    seed = 42
    rng = check_random_state(seed)
    batch_size = 20
    batches = get_balanced_batches(n_trials, rng, shuffle=False,
                                   batch_size=batch_size)

    # Check the modified batch size condition
    expected_n_batches = int(np.round(n_trials / float(batch_size)))
    assert len(batches) == expected_n_batches

    # Checking the total number of indices
    all_indices = np.concatenate(batches)
    assert len(all_indices) == n_trials


def test_balanced_batches_shuffle():
    n_trials = 50
    seed = 42
    rng = check_random_state(seed)
    batches_no_shuffle = get_balanced_batches(n_trials, rng, shuffle=False,
                                              batch_size=10)
    rng = check_random_state(seed)
    batches_with_shuffle = get_balanced_batches(n_trials, rng, shuffle=True,
                                                batch_size=10)

    # Check that shuffling changes the order of indices
    assert not np.array_equal(np.concatenate(batches_no_shuffle),
                              np.concatenate(batches_with_shuffle))


def test_corr_correlation_computation():
    # Create two 2D arrays with known correlation
    a = np.array([[1, 2, 3], [4, 5, 6]])
    b = np.array([[1, 2, 3], [4, 5, 6]])

    # Call the corr function
    corr_result = corr(a, b)

    # Compute the known correlation
    known_corr = np.array([np.corrcoef(a[i], b[i]) for i in range(a.shape[0])])

    # Extract the correlation computation from the corr function
    computed_corr = _cov_to_corr(cov(a, b), a, b)

    # Assert that the computed correlation matches the known correlation
    assert np.allclose(computed_corr, known_corr)
    assert np.allclose(corr_result, computed_corr)


def test_get_balanced_batches_zero_batches():
    # Create a scenario where n_batches is 0
    n_trials = 10
    rng = check_random_state(0)
    shuffle = False
    n_batches = 0
    batch_size = None

    # Call the get_balanced_batches function
    batches = get_balanced_batches(n_trials, rng, shuffle, n_batches, batch_size)

    # Check if the function returns a single batch with all trials
    assert len(batches) == 1
    assert len(batches[0]) == n_trials


def test_get_balanced_batches_i_batch_less_than_n_batches_with_extra_trial():
    # Create a scenario where i_batch < n_batches_with_extra_trial
    n_trials = 10
    rng = check_random_state(0)
    shuffle = False
    n_batches = 6
    batch_size = None

    # Call the get_balanced_batches function
    batches = get_balanced_batches(n_trials, rng, shuffle, n_batches, batch_size)

    # Check if the first batch has one more trial than the last batch
    assert len(batches[0]) > len(batches[-1])


def test_read_all_file_names():
    # Create a temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_files = []
        try:
            # Create some temporary files with .txt extension
            for i in range(5):
                temp_file = os.path.join(tmpdir, f'temp{i}.txt')
                with open(temp_file, 'w') as f:
                    f.write('This is a temporary file.')
                temp_files.append(temp_file)

            # Call the read_all_file_names function
            file_paths = read_all_file_names(tmpdir, '.txt')

            # Check if the function found all the temporary files
            assert len(file_paths) == 5

            # Check if the paths returned by the function are correct
            for i in range(5):
                assert os.path.join(tmpdir, f'temp{i}.txt') in file_paths
        finally:
            # Delete the temporary files
            for temp_file in temp_files:
                os.remove(temp_file)


def test_read_all_file_names_error():
    with pytest.raises(AssertionError):
        # Call the read_all_file_names function with a non-existent directory
        read_all_file_names('non_existent_dir', '.txt')


def test_read_all_files_not_extension():
    with pytest.raises(AssertionError):
        # Call the read_all_file_names function with a non-existent directory
        read_all_file_names('non_existent_dir', 'txt')


class _FakeNet:
    """Minimal stand-in for a skorch net used by ThrowAwayIndexLoader."""


class _PosMaskModule(torch.nn.Module):
    def forward(self, x, pos=None, ch_mask=None):
        return x


class _ReveLike(torch.nn.Module):
    def forward(self, eeg, pos=None, return_features=False):
        return eeg


class _MaskOnly(torch.nn.Module):
    def forward(self, X, ch_mask=None):
        return X


class _AnyKwargs(torch.nn.Module):
    def forward(self, signal, **kwargs):
        return signal


def _route(batch, is_regression=False, module=None):
    from braindecode.util import ThrowAwayIndexLoader

    net = _FakeNet()
    net.module_ = _PosMaskModule() if module is None else module
    loader = ThrowAwayIndexLoader(net, iter([batch]), is_regression=is_regression)
    (x, y), = list(loader)
    return x, y, net


def test_throwaway_index_loader_backward_compat():
    """2- and 3-tuple batches keep yielding a plain tensor x (no dict)."""
    B, C, T = 4, 10, 200
    X = torch.randn(B, C, T)
    y = torch.randint(0, 2, (B,))
    crop = [torch.zeros(B), torch.zeros(B), torch.full((B,), T)]

    x, yy, net = _route((X, y))
    assert torch.is_tensor(x) and x.dtype == torch.float32
    assert yy.dtype == torch.int64

    x, yy, net = _route((X, y, crop))
    assert torch.is_tensor(x)
    assert net._last_window_inds_ is crop  # index stashed for scoring


@pytest.mark.parametrize(
    "is_regression,dtype,target_dtype,container",
    [
        (False, torch.int32, torch.int64, tuple),
        (False, torch.int32, torch.int64, list),
        # floats stay floats: EEGClassifier.get_loss reads them by shape
        (False, torch.float64, torch.float32, tuple),
        (False, torch.float64, torch.float32, list),
        (True, torch.float64, torch.float32, tuple),
        (True, torch.float64, torch.float32, list),
    ],
)
def test_throwaway_index_loader_casts_mixup_target(
    is_regression, dtype, target_dtype, container
):
    """Mixed targets follow the same dtype contract as plain targets."""
    B, C, T = 4, 10, 200
    X = torch.randn(B, C, T)
    y_a = torch.zeros(B, dtype=dtype)
    y_b = torch.ones(B, dtype=dtype)
    lam = torch.full((B,), 0.3, dtype=torch.float64)

    x, yy, _ = _route(
        (X, container((y_a, y_b, lam))), is_regression=is_regression
    )
    assert torch.is_tensor(x) and x.dtype == torch.float32
    assert isinstance(yy, tuple) and len(yy) == 3
    assert yy[0].dtype == yy[1].dtype == target_dtype
    assert yy[2].dtype == torch.float32


def test_throwaway_index_loader_preserves_composite_input_target_dtype():
    """Custom criteria keep float targets paired with composite model inputs."""
    batch_size, n_chans, n_times = 4, 2, 20
    x = (
        torch.randn(batch_size, n_chans, n_times),
        torch.randn(batch_size, n_chans, n_times),
    )
    y = torch.randint(0, 2, (batch_size,), dtype=torch.float32)

    routed_x, routed_y, _ = _route((x, y))

    assert routed_x is x
    assert routed_y.dtype == torch.float32


def test_looks_like_channel_mask_dtypes():
    from braindecode.util import _looks_like_channel_mask

    assert _looks_like_channel_mask(torch.ones(4, 10, dtype=torch.bool))
    assert _looks_like_channel_mask(np.ones((4, 10), dtype=bool))  # numpy bool
    assert not _looks_like_channel_mask(torch.randn(4, 10, 3))  # float positions
    assert not _looks_like_channel_mask(np.zeros((4, 10, 3), dtype="float32"))


def test_throwaway_index_loader_routes_pos_and_mask():
    """Extended batches route signal/pos/mask into a dict for skorch splat."""
    B, C, T = 4, 10, 200
    X = torch.randn(B, C, T)
    y = torch.randint(0, 2, (B,))
    crop = [torch.zeros(B), torch.zeros(B), torch.full((B,), T)]
    pos = torch.randn(B, C, 3)
    mask = torch.ones(B, C, dtype=torch.bool)

    # positions only (uniform + return_ch_pos via default_collate)
    x, _, _ = _route((X, y, crop, pos))
    assert isinstance(x, dict) and set(x) == {"x", "pos"}
    assert x["x"].dtype == torch.float32

    # mask only (pad_channels_collate without positions)
    x, _, _ = _route((X, y, crop, mask))
    assert isinstance(x, dict) and set(x) == {"x", "ch_mask"}

    # positions + mask (pad_channels_collate with positions)
    x, yy, net = _route((X, y, crop, pos, mask))
    assert set(x) == {"x", "pos", "ch_mask"}
    assert x["pos"].shape == (B, C, 3) and x["ch_mask"].dtype == torch.bool
    assert net._last_window_inds_ is crop

    # regression casts y to float even on the dict path
    _, yy, _ = _route((X, torch.randn(B), crop, pos, mask), is_regression=True)
    assert yy.dtype == torch.float32


def test_throwaway_index_loader_routes_by_forward_signature():
    """The signal goes to the first forward parameter; extras only by name."""
    B, C, T = 4, 10, 200
    X = torch.randn(B, C, T).double()
    y = torch.randint(0, 2, (B,))
    crop = [torch.zeros(B), torch.zeros(B), torch.full((B,), T)]
    pos = torch.randn(B, C, 3)
    mask = torch.ones(B, C, dtype=torch.bool)

    x, _, _ = _route((X, y, crop, pos), module=_ReveLike())
    assert set(x) == {"eeg", "pos"} and x["eeg"].dtype == torch.float32
    x, _, _ = _route((X, y, crop, mask), module=_MaskOnly())
    assert set(x) == {"X", "ch_mask"}
    x, _, _ = _route((X, y, crop, pos, mask), module=_AnyKwargs())
    assert set(x) == {"signal", "pos", "ch_mask"}

    with pytest.raises(ValueError, match=r"_ReveLike.forward takes no ch_mask: "
                       r"this model needs a constant channel count; do not use "
                       r"pad_channels_collate\."):
        _route((X, y, crop, pos, mask), module=_ReveLike())
    with pytest.raises(ValueError, match=r"_MaskOnly.forward takes no pos: "
                       r"disable channel positions with set_return_ch_pos\(False\)"):
        _route((X, y, crop, pos, mask), module=_MaskOnly())


def test_resolve_montage_name():
    renamed = {
        "standard_1005": "colin27_1005",
        "standard_1020": "colin27_1020",
        "standard_alphabetic": "colin27_alphabetic",
        "standard_postfixed": "colin27_postfixed",
        "standard_prefixed": "colin27_prefixed",
        "standard_primed": "colin27_primed",
    }
    for legacy, new in renamed.items():
        assert resolve_montage_name(legacy) == new
        assert resolve_montage_name(new) == new
        assert new in mne.channels.get_builtin_montages()

    # names that were not renamed pass through untouched
    assert resolve_montage_name("biosemi64") == "biosemi64"
    assert resolve_montage_name("easycap-M1") == "easycap-M1"


def test_resolve_montage_name_raises_no_future_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for name in (
            "standard_1005",
            "standard_1020",
            "standard_alphabetic",
            "standard_postfixed",
            "standard_prefixed",
            "standard_primed",
        ):
            montage = mne.channels.make_standard_montage(resolve_montage_name(name))
            assert isinstance(montage, mne.channels.DigMontage)


def test_eegpt_channel_building_raises_no_future_warning():
    # gh-1163: building EEGPT's canonical channel list used to emit MNE's
    # montage deprecation FutureWarning already at import time
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        from braindecode.models.eegpt import _get_eegpt_channels

        channels = _get_eegpt_channels()
    assert len(channels) > 0


def test_channel_type_of_reads_every_chs_info_dialect():
    # Hand-written: string ch_type, any case
    assert channel_type_of({"ch_name": "C3", "ch_type": "EEG"}) == "eeg"
    # Synthetic: string kind
    assert channel_type_of({"ch_name": "A1", "kind": "ref"}) == "ref"
    # Incomplete int kind: plain FIFF name, no MNE call needed
    assert channel_type_of({"ch_name": "C3", "kind": 2}) == "eeg"
    # Missing / unknown kinds resolve to None, never raise
    assert channel_type_of({"ch_name": "C3"}) is None
    assert channel_type_of({"ch_name": "C3", "kind": 999}) is None
    # Real MNE dicts: EOG only exists in the FIFF vocabulary
    info = mne.create_info(["C3", "EOG"], 100.0, ["eeg", "eog"])
    assert [channel_type_of(ch) for ch in info["chs"]] == ["eeg", "eog"]


@pytest.mark.parametrize("name", ["EEGClassifier", "EEGRegressor"])
def test_estimator_docstring_replaces_skorch_callbacks_and_compile(name):
    import braindecode

    doc = getattr(braindecode, name).__doc__
    # braindecode documents these two itself; skorch's entries are dropped
    assert doc.count("\n    callbacks:") == doc.count("\n    compile:") == 1
    assert "in place" in doc and "should run faster" not in doc
