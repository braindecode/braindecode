# Authors: Pierre Guetschel <pierre.guetschel@gmail.com>
#
# License: BSD (3-clause)

import subprocess  # nosec B404
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from moabb.datasets import FakeDataset
from moabb.paradigms import LeftRightImagery

from braindecode.datasets import BIDSDataset, BIDSEpochsDataset
from braindecode.datautil.hub_formats import convert_to_zarr, load_from_zarr


@pytest.fixture(scope="module")
def bids_dataset_root(tmpdir_factory):
    tmp_path = tmpdir_factory.mktemp("bids_root")
    dataset = FakeDataset(
        n_subjects=1,
        n_sessions=1,
        n_runs=1,
        stim=True,
        annotations=True,
        event_list=["left_hand", "right_hand"],
    )
    paradigm = LeftRightImagery()
    cache_config = dict(
        save_raw=True,
        save_epochs=True,
        save_array=False,
        use=False,
        overwrite_raw=False,
        overwrite_epochs=False,
        overwrite_array=False,
        path=tmp_path,
    )
    _ = paradigm.get_data(dataset, return_epochs=True, cache_config=cache_config)
    return (
        tmp_path
        / "MNE-BIDS-fake-dataset-imagery-1-1--60--120--lefthand-righthand--c3-cz-c4"
    )


def test_bids_dataset(bids_dataset_root):
    dataset = BIDSDataset(bids_dataset_root)
    assert len(dataset.datasets) == 1
    assert len(dataset.datasets[0].raw.ch_names) == 3
    assert len(dataset.datasets[0].raw.annotations) == 60
    assert set(dataset.datasets[0].raw.annotations.description) == {
        "left_hand",
        "right_hand",
    }


def test_bids_epochs_dataset(bids_dataset_root):
    dataset = BIDSEpochsDataset(bids_dataset_root)
    assert len(dataset) == 60
    x, y, _ = dataset[0]
    assert x.shape[0] == 3
    assert x.ndim == 2
    assert y in ["left_hand", "right_hand"]


def test_bids_epochs_dataset_targets_of_the_kept_epochs(tmp_path):
    """Targets are the annotations at the time zero of the kept epochs, not all
    the annotations of the recording, which also hold dropped epochs and BAD
    segments."""
    import mne
    import numpy as np

    info = mne.create_info(["C3", "C4"], 100.0, "eeg")
    raw = mne.io.RawArray(np.zeros((2, 1200)), info, verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(
            onset=[1, 3, 5, 7, 9, 11], duration=1, description=list("ababa") + ["BAD"]
        )
    )
    events, event_id = mne.events_from_annotations(
        raw, event_id={"a": 1, "b": 2}, verbose="ERROR"
    )
    epochs = mne.Epochs(
        raw, events, event_id, tmin=0, tmax=0.99, baseline=None, preload=True
    )
    epochs.drop([1], verbose="ERROR")  # the first "b"
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    epochs.save(eeg_dir / "sub-01_task-x_epo.fif", verbose="ERROR")

    dataset = BIDSEpochsDataset(tmp_path)
    assert [dataset[i][1] for i in range(len(dataset))] == ["a", "a", "b", "a"]
    # without the annotations, the targets are the event names
    epochs.set_annotations(None)
    epochs.event_id = {"x": 1, "y": 2}
    epochs.save(eeg_dir / "sub-01_task-x_epo.fif", overwrite=True, verbose="ERROR")
    dataset = BIDSEpochsDataset(tmp_path)
    assert [dataset[i][1] for i in range(len(dataset))] == ["x", "x", "y", "x"]


def test_bids_epochs_zarr_round_trip_keeps_events(tmp_path):
    """BIDS epochs, whose windows all start at 0, come back at their event samples."""
    import mne
    import numpy as np

    pytest.importorskip("zarr")
    raw = mne.io.RawArray(
        np.arange(2400).reshape(2, 1200),
        mne.create_info(["C3", "C4"], 100.0, "eeg"),
        verbose="ERROR",
    )
    events = np.array([[100, 0, 1], [300, 0, 2], [500, 0, 1], [700, 0, 2]])
    epochs = mne.Epochs(
        raw, events, {"a": 1, "b": 2}, tmin=-0.1, tmax=0.4, baseline=None, preload=True
    )
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    path = eeg_dir / "sub-01_task-x_epo.fif"
    epochs.save(path, verbose="ERROR")

    source = BIDSEpochsDataset(tmp_path)
    store = convert_to_zarr(source, tmp_path / "recordings.zarr")
    for preload in (False, True):
        restored = load_from_zarr(store, preload=preload)
        windows = restored.datasets[0].windows
        np.testing.assert_array_equal(windows.events, events)
        assert windows.event_id == epochs.event_id
        np.testing.assert_allclose(windows.times, epochs.times)
        assert restored.datasets[0].description["path"] == str(path)
        for i in range(len(source)):
            np.testing.assert_array_equal(restored[i][0], source[i][0])
            assert restored[i][1:] == source[i][1:]


@pytest.mark.parametrize(
    "onsets,tmin,transform",
    [
        ([1, 3], 0.5, None),
        ([0.295, 2.295], -0.1, None),
        ([0.295, 2.295], -0.1, "decimate"),
        ([0.295, 2.295], -0.1, "resample"),
        ([1, 3], -0.1, "crop"),
        ([1.002, 3.002], -0.1, "decimate"),
        ([1.002, 3.002], -0.1, "resample"),
    ],
)
@pytest.mark.parametrize("first_samp", [0, 1000])
@pytest.mark.parametrize("meas_date", [None, datetime(2020, 1, 1, tzinfo=timezone.utc)])
def test_bids_epochs_targets_match_original_event_samples(
    tmp_path, onsets, tmin, transform, first_samp, meas_date
):
    import mne
    import numpy as np

    raw = mne.io.RawArray(
        np.zeros((1, 600)), mne.create_info(["C3"], 100, "eeg"), first_samp=first_samp
    )
    raw.set_meas_date(meas_date)
    raw.set_annotations(mne.Annotations(onsets, 0, ["left_hand", "right_hand"]))
    events, _ = mne.events_from_annotations(
        raw, event_id={"left_hand": 1, "right_hand": 2}
    )
    epochs = mne.Epochs(
        raw, events, {"1": 1, "2": 2}, tmin=tmin, tmax=0.99, baseline=None, preload=True
    )
    if transform == "crop":
        epochs.crop(tmin=0.5)
    elif transform == "decimate":
        epochs.decimate(4)
    elif transform == "resample":
        epochs.resample(25)
    # The public loader always reads FIF, where onsets are stored as float32.
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    epochs.save(eeg_dir / "sub-01_task-x_epo.fif", verbose="ERROR")
    dataset = BIDSEpochsDataset(tmp_path)
    assert [dataset[i][1] for i in range(len(dataset))] == ["left_hand", "right_hand"]
    restored = dataset.datasets[0].windows
    np.testing.assert_array_equal(restored.events, events)
    assert restored._raw_sfreq == 100
    assert restored.info["meas_date"] == meas_date
    assert restored.annotations.orig_time == epochs.annotations.orig_time


@pytest.mark.parametrize("first_samp", [0, 1000])
@pytest.mark.parametrize("meas_date", [None, datetime(2020, 1, 1, tzinfo=timezone.utc)])
@pytest.mark.parametrize("case", ["ambiguous", "outside_bin", "shared_boundary"])
def test_bids_epochs_targets_fif_boundary_fallback(
    tmp_path, first_samp, meas_date, case
):
    import mne
    import numpy as np

    raw = mne.io.RawArray(
        np.zeros((1, 600)), mne.create_info(["C3"], 100, "eeg"), first_samp=first_samp
    )
    raw.set_meas_date(meas_date)
    if case == "ambiguous":
        # Two annotations at the same stored onset (MNE's microsecond crop
        # already merges these): neither may be chosen for the first event.
        onsets = [0.295, 0.295 + 1e-9, 2.295]
    elif case == "outside_bin":
        # Close is not enough: this is outside the boundary's float32 bin.
        onsets = [0.295 - 1e-5, 2.295]
    else:
        onsets = [0.295]
    raw.set_annotations(mne.Annotations(onsets, 0, ["cue"] * len(onsets)))
    samples = [29, 30] if case == "shared_boundary" else [30, 230]
    events = np.array(
        [[first_samp + samples[0], 0, 1], [first_samp + samples[1], 0, 2]]
    )
    epochs = mne.Epochs(
        raw, events, {"x": 1, "y": 2}, tmin=0, tmax=0.5, baseline=None, preload=True
    )
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    epochs.save(eeg_dir / "sub-01_task-x_epo.fif", verbose="ERROR")
    dataset = BIDSEpochsDataset(tmp_path)
    assert [dataset[i][1] for i in range(len(dataset))] == ["x", "y"]
    np.testing.assert_array_equal(dataset.datasets[0].windows.events, events)


@pytest.mark.parametrize("onsets", [[1, 3, 3], [1, 4], []])
def test_bids_epochs_targets_keep_event_name_fallback(onsets):
    import mne
    import numpy as np

    raw = mne.io.RawArray(np.zeros((1, 600)), mne.create_info(["C3"], 100, "eeg"))
    raw.set_annotations(mne.Annotations(onsets, 0, ["cue"] * len(onsets)))
    epochs = mne.Epochs(
        raw,
        np.array([[100, 0, 1], [300, 0, 2]]),
        {"x": 1, "y": 2},
        tmin=0,
        tmax=0.5,
        baseline=None,
        preload=True,
    )
    BIDSEpochsDataset._set_metadata(None, epochs)
    assert epochs.metadata["target"].tolist() == ["x", "y"]


@pytest.fixture(scope="module")
def emg_bids_root(tmp_path_factory):
    """One real emg2pose-style BrainVision recording + a session-level events sidecar."""
    import mne
    import numpy as np

    pytest.importorskip("pybv")  # mne's BrainVision writer

    root = tmp_path_factory.mktemp("emg2pose") / "bids"
    eeg_dir = root / "sub-893" / "ses-s1" / "emg"
    eeg_dir.mkdir(parents=True)
    info = mne.create_info(["EMG1", "EMG2", "ja0"], 100, ["emg", "emg", "misc"])
    raw = mne.io.RawArray(np.random.randn(3, 50) * 1e-6, info, verbose="ERROR")
    mne.export.export_raw(
        eeg_dir / "sub-893_ses-s1_task-fist_acq-right_emg.vhdr",
        raw,
        fmt="brainvision",
        overwrite=True,
        verbose="ERROR",
    )
    (root / "sub-893" / "sub-893_ses-s1_events.tsv").write_text(
        "onset\tduration\ttrial_type\n0.1\t0.0\tfist\n"
    )
    return root


def test_bids_dataset_plot_inlines_trio_and_inherited_sidecars(emg_bids_root):
    html = BIDSDataset(emg_bids_root, suffixes="emg", datatypes="emg").plot(0).data
    assert (
        'frame.src = "https://eegdash.github.io/eegdash-viewer/index.html?embed=1"'
        in html
    )
    for name in (
        "sub-893_ses-s1_task-fist_acq-right_emg.vhdr",  # header first
        "sub-893_ses-s1_task-fist_acq-right_emg.eeg",
        "sub-893_ses-s1_task-fist_acq-right_emg.vmrk",
        "sub-893_ses-s1_events.tsv",  # inherited from the session level
    ):
        assert name in html


def test_bids_dataset_plot_keeps_the_bids_name_of_a_symlink(tmp_path):
    """git-annex/datalad trees: the symlink's BIDS name is posted, not the target's."""
    root = tmp_path / "bids"
    eeg_dir = root / "sub-1" / "eeg"
    eeg_dir.mkdir(parents=True)
    target = tmp_path / "annex" / "MD5E-s0--abc.edf"
    target.parent.mkdir()
    target.touch()
    link = eeg_dir / "sub-1_task-a_eeg.edf"
    try:
        link.symlink_to(target)
    except OSError as error:
        pytest.skip(f"symlinks are unavailable: {error}")
    ds = object.__new__(BIDSDataset)
    ds.datasets = [SimpleNamespace(raw=SimpleNamespace(filenames=(link,)))]
    html = ds.plot(0).data
    assert link.name in html and "MD5E" not in html


def test_bids_dataset_plot_explains_missing_ipython(emg_bids_root, monkeypatch):
    ds = BIDSDataset(emg_bids_root, suffixes="emg", datatypes="emg")
    monkeypatch.setitem(sys.modules, "IPython", None)  # soft import: not declared
    with pytest.raises(
        RuntimeError, match=r"(?s)BIDSDataset.plot\(\).*IPython.*pip install IPython"
    ):
        ds.plot(0)


def test_plot_comes_with_base_concat_dataset(emg_bids_root):
    """Any BaseConcatDataset element: the raw's file (data file mapped to its header),
    the recorded provenance path, or nothing to show; split raws are refused."""
    from braindecode.datasets import BaseConcatDataset

    vhdr = (
        emg_bids_root
        / "sub-893"
        / "ses-s1"
        / "emg"
        / "sub-893_ses-s1_task-fist_acq-right_emg.vhdr"
    )

    def raw_of(*names):
        return SimpleNamespace(filenames=names)

    ds = object.__new__(BaseConcatDataset)
    ds.datasets = [
        SimpleNamespace(
            raw=raw_of(vhdr.with_suffix(".eeg"))
        ),  # mne names the .eeg data file
        SimpleNamespace(
            raw=raw_of(None), description={"path": str(vhdr)}
        ),  # recorded provenance
        SimpleNamespace(
            raw=raw_of(None), description=pd.Series({"path": float("nan")})
        ),  # MOABB
        SimpleNamespace(raw=raw_of(vhdr, vhdr)),  # split raw
    ]
    for index in (0, 1):
        assert vhdr.name in ds.plot(index).data
    with pytest.raises(ValueError, match="not backed by a recording file"):
        ds.plot(2)
    with pytest.raises(ValueError, match="split recordings"):
        ds.plot(3)


def test_plot_forwards_its_keyword_arguments(emg_bids_root):
    ds = BIDSDataset(emg_bids_root, suffixes="emg", datatypes="emg")
    html = ds.plot(0, height=333, cdn_url="https://viewer.example.org/app").data
    assert "height:333px" in html
    assert 'frame.src = "https://viewer.example.org/app/index.html?embed=1"' in html
    with pytest.raises(ValueError, match="max_bytes=0.0 MiB"):
        ds.plot(0, max_bytes=1)


@pytest.mark.parametrize(
    "paths, pool_size",
    [(["a", "b"], 1), (["a", "b", "c"], 2), ([], 4)],
)
def test_bids_iterable_dataset_small_pool_and_no_paths(paths, pool_size):
    from braindecode.datasets.bids import BIDSIterableDataset

    ds = BIDSIterableDataset(
        reader_fn=lambda p: [f"{p}-{i}" for i in range(2)],
        bids_paths=paths,
        pool_size=pool_size,
    )
    assert sorted(ds) == sorted(f"{path}-{i}" for path in paths for i in range(2))


@pytest.mark.parametrize("pool_size", [0, -1])
def test_bids_iterable_dataset_rejects_nonpositive_pool(pool_size):
    from braindecode.datasets.bids import BIDSIterableDataset

    with pytest.raises(ValueError, match="pool_size must be positive"):
        BIDSIterableDataset(reader_fn=list, bids_paths=["a"], pool_size=pool_size)


@pytest.mark.parametrize(
    "statement",
    [
        "from braindecode.datasets import BIDSDataset",
        "from braindecode.datasets.bids.hub import HubDatasetMixin",
    ],
)
def test_bids_can_be_the_first_import(statement):
    """In a fresh interpreter: this process has already imported datasets.base."""
    subprocess.run([sys.executable, "-c", statement], check=True)  # nosec B603: constant code
