# Authors: Lukas Gemein <l.gemein@gmail.com>
#
# License: BSD-3
import platform
from datetime import datetime
from pathlib import PureWindowsPath
from typing import Literal
from unittest import mock

import pandas as pd
import pytest

from braindecode.datasets.tuh import (
    _TUH_EEG_ABNORMAL_PATHS,
    _TUH_EEG_PATHS,
    TUH,
    TUHAbnormal,
    TUHEvents,
    _create_description,
    _fake_raw,
    _get_header,
    _parse_description_from_file_path,
    _sort_chronologically,
    _TUHAbnormalMock,
    _TUHMock,
)


def test_mock_header_accepts_posix_and_windows_paths():
    """All shared mock headers accept either separator on every host OS."""
    for corpus in (_TUH_EEG_PATHS, _TUH_EEG_ABNORMAL_PATHS):
        for headers in corpus.values():
            for path, expected_header in headers.items():
                assert _get_header(path) == expected_header
                assert _get_header(str(PureWindowsPath(path))) == expected_header


# Skip if OS is Windows
@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
def test_parse_from_tuh_file_path():
    file_path = (
        "v1.2.0/edf/01_tcp_ar/000/00000021/s004_2013_08_15/00000021_s004_t000.edf"
    )
    description = _parse_description_from_file_path(
        file_path, version="v1.2.0", ds_name="tuh"
    )
    assert len(description) == 8
    assert description["path"] == file_path
    assert description["year"] == 2013
    assert description["month"] == 8
    assert description["day"] == 15
    assert description["subject"] == 21
    assert description["session"] == 4
    assert description["segment"] == 0
    assert description["version"] == "v1.2.0"


@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
@pytest.mark.parametrize(
    "header_date, month_day",
    [({"year": 2003, "month": 5, "day": 17}, (5, 17)), ({}, (1, 1))],
    ids=["header_date", "no_header_date"],
)
def test_parse_from_tuh_v2_year_only_session_folder(
    monkeypatch, header_date, month_day
):
    """The v2.0.1 session folder holds only the year, not the full date."""
    monkeypatch.setattr(
        "braindecode.datasets.tuh._read_date", lambda file_path: dict(header_date)
    )
    file_path = "v2.0.1/edf/003/aaaaaalr/s001_2003/02_tcp_le/aaaaaalr_s001_t000.edf"
    description = _parse_description_from_file_path(
        file_path, version="v2.0.1", ds_name="tuh"
    )
    assert description["year"] == 2003
    assert (description["month"], description["day"]) == month_day
    assert description["session"] == 1
    assert description["segment"] == 0


# Skip if OS is Windows
@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
def test_parse_from_tuh_abnormal_file_path():
    file_path = (
        "v2.0.0/edf/eval/abnormal/01_tcp_ar/107/00010782/"
        "s002_2013_10_05/00010782_s002_t001.edf"
    )
    additional_description = TUHAbnormal._parse_additional_description_from_file_path(
        file_path
    )
    assert len(additional_description) == 2
    assert additional_description["pathological"]
    assert not additional_description["train"]

    file_path = (
        "v2.0.0/edf/train/normal/01_tcp_ar/107/00010782/"
        "s002_2013_10_05/00010782_s002_t001.edf"
    )
    additional_description = TUHAbnormal._parse_additional_description_from_file_path(
        file_path
    )
    assert len(additional_description) == 2
    assert not additional_description["pathological"]
    assert additional_description["train"]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
def test_tuh_abnormal_v3_keeps_version(tmp_path, monkeypatch, relative):
    """v3.0.1 paths are one level deep: the version must not come from a path index."""
    hdr = b"0       aaaaaaav M 01-JAN-1978 aaaaaaav Age:37".ljust(88)
    edf_dir = tmp_path / "v3.0.1" / "edf" / "train" / "normal" / "01_tcp_ar"
    edf_dir.mkdir(parents=True)
    edf = edf_dir / "aaaaaaav_s004_t000.edf"
    edf.write_bytes(hdr)
    edf.with_name(edf.stem + "_date.txt").write_text(
        '{"year": 2015, "month": 1, "day": 2}'
    )
    with mock.patch("mne.io.read_raw_edf", new=_fake_raw):
        monkeypatch.chdir(tmp_path)
        ds = TUHAbnormal("." if relative else str(tmp_path), on_missing_files="warn")
    assert ds.description["version"].tolist() == ["v3.0.1"]
    assert ds.description["train"].tolist() == [True]


# Skip if OS is Windows
@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
def test_sort_chronologically():
    file_paths = [
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010832/s001_2013_10_03/"
        "00010831_s001_t001.edf",
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000068/s009_2011_09_12/"
        "00000068_s009_t000.edf",
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000016/s004_2012_02_08/"
        "00000016_s004_t000.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010839/s001_2013_11_22/"
        "00010839_s001_t000.edf",
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000068/s008_2010_09_28/"
        "00000068_s008_t001.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010831/s001_2013_10_03/"
        "00010831_s001_t000.edf",
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000016/s005_2013_07_12/"
        "00000016_s005_t001.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010810/s001_2013_10_03/"
        "00010810_s001_t000.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010831/s001_2013_10_03/"
        "00010831_s001_t000.edf",
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000019/s002_2013_07_18/"
        "00000019_s002_t001.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010816/s001_2013_10_03/"
        "00010816_s001_t001.edf",
    ]
    description = _create_description(file_paths, version="v2.0.0", ds_name="abnormal")
    description = _sort_chronologically(description)
    expected = [
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000068/s008_2010_09_28/"
        "00000068_s008_t001.edf",
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000068/s009_2011_09_12/"
        "00000068_s009_t000.edf",
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000016/s004_2012_02_08/"
        "00000016_s004_t000.edf",
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000016/s005_2013_07_12/"
        "00000016_s005_t001.edf",
        "v2.0.0/edf/train/abnormal/01_tcp_ar/000/00000019/s002_2013_07_18/"
        "00000019_s002_t001.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010810/s001_2013_10_03/"
        "00010810_s001_t000.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010816/s001_2013_10_03/"
        "00010816_s001_t001.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010831/s001_2013_10_03/"
        "00010831_s001_t000.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010831/s001_2013_10_03/"
        "00010831_s001_t000.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010832/s001_2013_10_03/"
        "00010831_s001_t001.edf",
        "v2.0.0/edf/train/normal/01_tcp_ar/108/00010839/s001_2013_11_22/"
        "00010839_s001_t000.edf",
    ]
    assert expected == description.T.path.to_list()


# Skip if OS is Windows
@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
@pytest.mark.parametrize("version", ["v1.1.0", "v1.2.0"])
def test_tuh(version: Literal["v1.1.0"] | Literal["v1.2.0"]):
    tuh = _TUHMock(
        path="",
        n_jobs=1,  # required for test to work. mocking seems to fail otherwise
        version=version,
    )
    files_count = tuh._expected_files_count
    assert files_count is not None
    assert len(tuh.datasets) == files_count
    assert tuh.description.shape == (files_count, 10)
    assert len(tuh) == 3600 * files_count
    assert tuh.description.age.to_list() in [[0, 53, 39, 37], [83]]
    assert tuh.description.gender.to_list() in [["M", "F", "M", "M"], ["F"]]
    assert tuh.description.version.to_list() == [version] * files_count
    assert tuh.description.year.to_list() in [[2003, 2014, 2014, 2015], [2016]]
    assert tuh.description.month.to_list() in [[2, 9, 12, 12], [1]]
    assert tuh.description.day.to_list() in [[5, 30, 14, 30], [15]]
    assert tuh.description.subject.to_list() in [[58, 9932, 12331, 0], [14928]]
    assert tuh.description.session.to_list() in [[1, 4, 3, 1], [4]]
    assert tuh.description.segment.to_list() in [[0, 13, 2, 0], [7]]
    x, y = tuh[0]
    assert x.shape == (21, 1)
    assert y is None

    for ds, (_, desc) in zip(tuh.datasets, tuh.description.iterrows()):
        assert isinstance(ds.raw.info["meas_date"], datetime)
        assert ds.raw.info["meas_date"].year == desc["year"]
        assert ds.raw.info["meas_date"].month == desc["month"]
        assert ds.raw.info["meas_date"].day == desc["day"]

    tuh = _TUHMock(
        path="",
        target_name="gender",
        recording_ids=[0],
        n_jobs=1,
        version=version,
    )
    assert len(tuh.datasets) == 1
    # recording_ids follow chronological order: the first v1.1.0 recording
    # (2003, subject 58) is male
    expected = "M" if version == "v1.1.0" else "F"
    x, y = tuh[0]
    assert y == expected
    x, y = tuh[-1]
    assert y == expected


@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
@pytest.mark.parametrize("recording_ids", [[0], [0, 1], [1, 0], [3, 1], 2])
def test_tuh_recording_ids_follow_chronological_order(recording_ids):
    full = _TUHMock(path="", n_jobs=1, version="v1.1.0").description
    tuh = _TUHMock(path="", recording_ids=recording_ids, n_jobs=1, version="v1.1.0")
    ids = range(recording_ids) if isinstance(recording_ids, int) else recording_ids
    expected = full.iloc[list(ids)].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        tuh.description.reset_index(drop=True), expected, check_like=True
    )


# Skip if OS is Windows
@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
@pytest.mark.parametrize("version", ["v2.0.0"])
def test_tuh_abnormal(version):
    tuh_ab = _TUHAbnormalMock(
        path="",
        add_physician_reports=True,
        n_jobs=1,  # required for test to work. mocking seems to fail otherwise
        version="v2.0.0",
    )
    files_count = tuh_ab._expected_files_count
    assert files_count is not None
    assert len(tuh_ab.datasets) == files_count
    assert tuh_ab.description.shape == (files_count, 13)
    assert tuh_ab.description.version.to_list() == ["v2.0.0"] * files_count
    assert tuh_ab.description.pathological.to_list() == [True, False, True, False, True]
    assert tuh_ab.description.train.to_list() == [True, True, True, True, False]
    assert tuh_ab.description.report.to_list() == ["simple_test"] * files_count
    x, y = tuh_ab[0]
    assert x.shape == (21, 1)
    assert y
    x, y = tuh_ab[-1]
    assert y

    for ds, (_, desc) in zip(tuh_ab.datasets, tuh_ab.description.iterrows()):
        assert isinstance(ds.raw.info["meas_date"], datetime)
        assert ds.raw.info["meas_date"].year == desc["year"]
        assert ds.raw.info["meas_date"].month == desc["month"]
        assert ds.raw.info["meas_date"].day == desc["day"]

    tuh_ab = _TUHAbnormalMock(
        path="",
        target_name="age",
        n_jobs=1,
    )
    x, y = tuh_ab[-1]
    assert y == 50
    for ds in tuh_ab.datasets:
        ds.target_name = "gender"
    x, y = tuh_ab[0]
    assert y == "M"


# Skip if OS is Windows
@pytest.mark.skipif(
    platform.system() == "Windows", reason="Not supported on Windows"
)  # TODO: Fix this
@pytest.mark.parametrize("version", ["v2.0.1"])
def test_tuh_events(tmp_path, monkeypatch, version):
    recordings = [
        ("eval/000/bckg_000_a_.edf", 36, 6),
        ("eval/001/pled_001_a_2.edf", 68, 3),
        ("train/aaaaaaar/aaaaaaar_00000001.edf", 19, 1),
    ]
    for filename, age, event_code in recordings:
        path = tmp_path / version / "edf" / filename
        path.parent.mkdir(parents=True)
        # TUH reads age and gender from the first 88 bytes of the EDF header.
        header = f"0       synthetic F 01-JAN-0000 sample Age:{age}".encode("ascii")
        path.write_bytes(header.ljust(88))
        path.with_suffix(".rec").write_text(
            f"0,1.0,2.0,{event_code}\n", encoding="ascii"
        )
    monkeypatch.setattr("mne.io.read_raw_edf", _fake_raw)
    with pytest.warns(UserWarning, match="Expected 518 files but found 3"):
        tuh_ev = TUHEvents(path=str(tmp_path), version=version, on_missing_files="warn")
    description = tuh_ev.description
    assert len(tuh_ev.datasets) == len(recordings)
    assert set(description.columns) == {
        "path",
        "subject",
        "version",
        "session",
        "split",
        "event_prefix",
        "run",
        "age",
        "gender",
        "year",
        "month",
        "day",
    }
    assert len(tuh_ev) == 3600 * len(recordings)
    assert description.subject.to_list() == ["000", "001", "aaaaaaar"]
    assert description.version.to_list() == [version] * len(recordings)
    assert description.session.to_list() == [1, 1, 1]
    assert description.split.to_list() == ["eval", "eval", "train"]
    event_prefixes = description.event_prefix.to_list()
    assert event_prefixes[:2] == ["bckg", "pled"]
    assert pd.isna(event_prefixes[2])
    assert description.run.to_list() == [0, 2, 0]
    assert [ds.raw.annotations.description.tolist() for ds in tuh_ev.datasets] == [
        ["bckg"],
        ["pled"],
        ["spsw"],
    ]
    assert description.age.to_list() == [36, 68, 19]
    assert description.gender.to_list() == ["F", "F", "F"]


@pytest.mark.skipif(platform.system() == "Windows", reason="Not supported on Windows")
def test_tuh_shared_montage_matches_a_fresh_one():
    """Every recording gets the positions of a fresh standard_1005 montage."""
    import mne

    from braindecode.datasets.tuh import _standard_1005
    from braindecode.util import resolve_montage_name

    tuh = _TUHMock(
        path="", rename_channels=True, set_montage=True, n_jobs=1, version="v1.1.0"
    )
    fresh = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    assert _standard_1005() == fresh
    for ds in tuh.datasets:
        ref = ds.raw.copy().set_montage(fresh, on_missing="ignore")
        assert ds.raw.info["dig"] == ref.info["dig"]


@pytest.mark.parametrize(
    "rows, channel_events, merge_events, expected",
    [
        pytest.param(
            "1,6,7,1\n0,1,2,3\n",
            True,
            False,
            # .rec channel 0 is FP1-F7 and 1 is F7-T3 in the TUEV TCP montage.
            [
                (1, 1, "pled", ("EEG FP1-REF", "EEG F7-REF")),
                (6, 1, "spsw", ("EEG F7-REF", "EEG T3-REF")),
            ],
            id="unsorted-channel-events",
        ),
        pytest.param(
            "0,1,9,3\n1,2,3,3\n1,4,5,1\n0,8,10,3\n1,10,11,3\n0,15,16,3\n",
            False,
            True,
            [(1, 10, "pled", ()), (4, 1, "spsw", ()), (15, 1, "pled", ())],
            id="nested-touching-and-separate-events",
        ),
        pytest.param(
            "1,6,7,1\n0,1,2,3\n21,1,2,3\n0,2,3,3\n",
            False,
            False,
            [(1, 1, "pled", ()), (2, 1, "pled", ()), (6, 1, "spsw", ())],
            id="unmerged-global-events",
        ),
        pytest.param("", False, True, [], id="empty-sidecar"),
    ],
)
def test_tuh_events_annotations(
    tmp_path, monkeypatch, rows, channel_events, merge_events, expected
):
    edf = tmp_path / "v2.0.1" / "edf" / "eval" / "000" / "pled_000_a_0.edf"
    edf.parent.mkdir(parents=True)
    edf.write_bytes(b"0       synthetic F 01-JAN-0000 sample Age:36".ljust(88))
    edf.with_suffix(".rec").write_text(rows, encoding="ascii")
    monkeypatch.setattr("mne.io.read_raw_edf", _fake_raw)
    with pytest.warns(UserWarning, match="Expected 518 files but found 1"):
        dataset = TUHEvents(
            path=str(tmp_path),
            channel_events=channel_events,
            merge_events=merge_events,
            on_missing_files="warn",
        )
    annot = dataset.datasets[0].raw.annotations
    assert (
        list(zip(annot.onset, annot.duration, annot.description, annot.ch_names))
        == expected
    )


@pytest.mark.parametrize("date", [{"year": 2013, "month": 8, "day": 15}, {}])
def test_read_date_side_file_roundtrip(tmp_path, date):
    """_read_date returns what _read_date wrote (the `_date.txt` beside each EDF)."""
    from braindecode.datasets.tuh import _read_date

    edf = str(tmp_path / "aaaaaaav_s004_t000.edf")
    pd.Series(date).to_json(edf.replace(".edf", "_date.txt"))
    assert _read_date(edf) == date
    assert all(type(v) is int for v in _read_date(edf).values())


@pytest.mark.parametrize(
    "date,year", [({"year": 1899, "month": 12, "day": 30}, 1899), ({}, 1)]
)
def test_tuh_date_fif_cannot_store_stays_in_description(tmp_path, date, year):
    """De-identified (1899-12-30) and undated recordings save; the date stays in the description."""
    from unittest import mock

    from braindecode.datasets import BaseConcatDataset
    from braindecode.datasets.tuh import TUH, _fake_raw
    from braindecode.datautil import load_concat_dataset

    path = "tuh_abnormal_eeg/v3.0.1/edf/train/normal/01_tcp_ar/aaaaaaav_s004_t000.edf"
    header = b"0       aaaaaaav M 01-JAN-1961 aaaaaaav Age:53" + b" " * 40
    with (
        mock.patch("mne.io.read_raw_edf", new=_fake_raw),
        mock.patch("braindecode.datasets.tuh._read_edf_header", return_value=header),
    ):
        ds = TUH._create_dataset(
            pd.Series({"path": path, **date}), None, False, False, False, False
        )
    BaseConcatDataset([ds]).save(str(tmp_path))  # FIF refuses dates before 1901-12-13
    reloaded = load_concat_dataset(tmp_path, preload=False)
    assert reloaded.description["year"].tolist() == [year]
    assert reloaded.datasets[0].raw.info["meas_date"] is None


@pytest.mark.skipif(platform.system() == "Windows", reason="Not supported on Windows")
@pytest.mark.parametrize(
    "files, report",
    [
        pytest.param(
            {"00000021_s004.txt": "Session A, résumé".encode("latin-1")},
            "Session A, résumé",
            id="session-file",
        ),
        pytest.param({"00000021_s004_t000_date.txt": b"{}"}, None, id="only-date-file"),
        pytest.param({}, None, id="none"),
    ],
)
def test_tuh_report_matches_session_name(tmp_path, monkeypatch, files, report):
    """A recording takes the report named after its session, not a `_date.txt`
    side file nor the report of another session in the same directory."""
    session_dir = tmp_path / "v1.2.0/edf/01_tcp_ar/000/00000021/s004_2013_08_15"
    session_dir.mkdir(parents=True)
    # TUH reads age and gender from the first 88 bytes of the EDF header.
    edf = session_dir / "00000021_s004_t000.edf"
    edf.write_bytes(b"0       synthetic F 01-JAN-0000 sample Age:36".ljust(88))
    (session_dir / "00000022_s001.txt").write_text("Session B")
    for name, content in files.items():
        (session_dir / name).write_bytes(content)
    monkeypatch.setattr("mne.io.read_raw_edf", _fake_raw)
    with pytest.warns(UserWarning, match="Could not verify that the number of files"):
        if report is None:
            with pytest.raises(RuntimeError, match="Could not read physician report"):
                TUH(str(tmp_path), version="v1.2.0", add_physician_reports=True)
        else:
            tuh = TUH(str(tmp_path), version="v1.2.0", add_physician_reports=True)
            assert tuh.description["report"].tolist() == [report]


@pytest.mark.parametrize("parent", ["abnormal", "train", "corpus"])
def test_tuh_abnormal_labels_ignore_parent_folders(tmp_path, parent):
    """Only the folders of the corpus carry labels, not those above it."""
    folders = tmp_path / parent / "v3.0.1" / "edf" / "eval" / "normal" / "01_tcp_ar"
    parsed = TUHAbnormal._parse_additional_description_from_file_path(
        str(folders / "aaaaaaav_s004_t000.edf")
    )
    assert parsed == {"train": False, "pathological": False}
