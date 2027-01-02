"""
Dataset classes for the NMT EEG Corpus dataset.

The NMT Scalp EEG Dataset is an open-source annotated dataset of healthy and
pathological EEG recordings for predictive modeling. This dataset contains
2,417 recordings from unique participants spanning almost 625 h.

Note:
    - The signal unit may not be uV and further examination is required.
    - The spectrum shows that the signal may have been band-pass filtered from about 2 - 33Hz,
    which needs to be further determined.
"""

# Authors: Mohammad Bayazi <mj.darvishi92@gmail.com>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import glob
import os
import warnings
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.datasets import fetch_dataset

from braindecode.datasets.base import BaseConcatDataset, RawDataset
from braindecode.datasets.utils import _correct_dataset_path

NMT_URL = "https://zenodo.org/record/10909103/files/NMT.zip"
NMT_archive_name = "NMT.zip"
NMT_folder_name = "MNE-NMT-eeg-dataset"
NMT_dataset_name = "NMT-EEG-Corpus"

NMT_dataset_params = {
    "dataset_name": NMT_dataset_name,
    "url": NMT_URL,
    "archive_name": NMT_archive_name,
    "folder_name": NMT_folder_name,
    "hash": "77b3ce12bcaf6c6cce4e6690ea89cb22bed55af10c525077b430f6e1d2e3c6bf",
    "config_key": NMT_dataset_name,
}


class NMT(BaseConcatDataset):
    """The NMT Scalp EEG Dataset.

    An Open-Source Annotated Dataset of Healthy and Pathological EEG
    Recordings for Predictive Modeling.

    This dataset contains 2,417 recordings from unique participants spanning
    almost 625 h.

    Here, the dataset can be used for three tasks, brain-age, gender prediction,
    abnormality detection.

    The dataset is described in [Khan2022]_.

    .. versionadded:: 0.9

    Parameters
    ----------
    path : str
        Parent directory of the dataset.
    recording_ids : list(int) | int
        A (list of) int of recording id(s) to be read (order matters and will
        overwrite default chronological order, e.g. if recording_ids=[1,0],
        then the first recording returned by this class will be chronologically
        later than the second recording. Provide recording_ids in ascending
        order to preserve chronological order.).
    target_name : str
        Can be "pathological", "gender", or "age".
    preload : bool
        If True, preload the data of the Raw objects.

    References
    ----------
    .. [Khan2022] Khan, H.A.,Ul Ain, R., Kamboh, A.M., Butt, H.T.,Shafait,S.,
        Alamgir, W., Stricker, D. and Shafait, F., 2022. The NMT scalp EEG
        dataset: an open-source annotated dataset of healthy and pathological
        EEG recordings for predictive modeling. Frontiers in neuroscience,
        15, p.755817.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        target_name: str | Sequence[str] = "pathological",
        recording_ids: Sequence[int] | None = None,
        preload: bool = False,
        n_jobs: int = 1,
    ) -> None:
        # Convert empty string to None for consistency
        if path == "":
            path = None

        # Download dataset if not present
        if path is None:
            path = fetch_dataset(
                dataset_params=NMT_dataset_params,
                path=None,
                processor="unzip",
                force_update=False,
            )
            # First time we fetch the dataset, we need to move the files to the
            # correct directory.
            path = _correct_dataset_path(
                path, NMT_archive_name, "nmt_scalp_eeg_dataset"
            )
        else:
            # Validate that the provided path is a valid NMT dataset
            if not Path(f"{path}/Labels.csv").exists():
                raise ValueError(
                    f"The provided path {path} does not contain a valid "
                    "NMT dataset (missing Labels.csv). Please ensure the "
                    "path points directly to the NMT dataset directory."
                )
            path = _correct_dataset_path(
                path, NMT_archive_name, "nmt_scalp_eeg_dataset"
            )

        # Get all file paths
        file_paths = glob.glob(
            os.path.join(path, "**" + os.sep + "*.edf"), recursive=True
        )

        # sort by subject id
        file_paths = [
            file_path
            for file_path in file_paths
            if os.path.splitext(file_path)[1] == ".edf"
        ]

        # sort by subject id
        file_paths = sorted(
            file_paths, key=lambda p: int(os.path.splitext(p)[0].split(os.sep)[-1])
        )
        if recording_ids is not None:
            file_paths = [file_paths[rec_id] for rec_id in recording_ids]

        # read labels and rearrange them to match TUH Abnormal EEG Corpus
        description = pd.read_csv(
            os.path.join(path, "Labels.csv"), index_col="recordname"
        )
        # Match metadata by record name instead of position to fix alignment bug
        # when CSV order differs from sorted file order
        selected_recordnames = [os.path.basename(fp) for fp in file_paths]
        description = description.loc[selected_recordnames]
        description.replace(
            {
                "not specified": "X",
                "female": "F",
                "male": "M",
                "abnormal": True,
                "normal": False,
            },
            inplace=True,
        )
        description = description.rename(columns={"label": "pathological"})
        description = description.reset_index(drop=True)
        description["path"] = file_paths
        description = description[["path", "pathological", "age", "gender"]]

        if n_jobs == 1:
            base_datasets = [
                self._create_dataset(d, target_name, preload)
                for recording_id, d in description.iterrows()
            ]
        else:
            base_datasets = Parallel(n_jobs)(
                delayed(self._create_dataset)(d, target_name, preload)
                for recording_id, d in description.iterrows()
            )

        super().__init__(base_datasets)

    @staticmethod
    def _create_dataset(d, target_name, preload):
        raw = mne.io.read_raw_edf(d.path, preload=preload)
        d["n_samples"] = raw.n_times
        d["sfreq"] = raw.info["sfreq"]
        d["train"] = Path(d.path).parent.name == "train"
        base_dataset = RawDataset(raw, d, target_name)
        return base_dataset


def _get_header(*args):
    all_paths = {**_NMT_PATHS}
    return all_paths[args[0]]


def _fake_pd_read_csv(*args, **kwargs):
    # Create a list of lists to hold the data
    # Updated to match the file IDs from _NMT_PATHS (0000036-0000042)
    # to align with the mocked glob.glob return value
    data = [
        ["0000036.edf", "normal", 35, "male", "train"],
        ["0000037.edf", "abnormal", 28, "female", "test"],
        ["0000038.edf", "normal", 62, "male", "train"],
        ["0000039.edf", "abnormal", 41, "female", "test"],
        ["0000040.edf", "normal", 19, "male", "train"],
        ["0000041.edf", "abnormal", 55, "female", "test"],
        ["0000042.edf", "normal", 71, "male", "train"],
    ]

    # Create the DataFrame, specifying column names
    df = pd.DataFrame(data, columns=["recordname", "label", "age", "gender", "loc"])

    # Set recordname as index to match the real pd.read_csv behavior with index_col="recordname"
    return df.set_index("recordname")


def _fake_raw(*args, **kwargs):
    sfreq = 10
    ch_names = [
        "EEG A1-REF",
        "EEG A2-REF",
        "EEG FP1-REF",
        "EEG FP2-REF",
        "EEG F3-REF",
        "EEG F4-REF",
        "EEG C3-REF",
        "EEG C4-REF",
        "EEG P3-REF",
        "EEG P4-REF",
        "EEG O1-REF",
        "EEG O2-REF",
        "EEG F7-REF",
        "EEG F8-REF",
        "EEG T3-REF",
        "EEG T4-REF",
        "EEG T5-REF",
        "EEG T6-REF",
        "EEG FZ-REF",
        "EEG CZ-REF",
        "EEG PZ-REF",
    ]
    duration_min = 6
    data = np.random.randn(len(ch_names), duration_min * sfreq * 60)
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data=data, info=info)
    return raw


_NMT_PATHS = {
    # these are actual file paths and edf headers from NMT EEG Corpus
    "nmt_scalp_eeg_dataset/abnormal/train/0000036.edf": b"0       0000036  M 13-May-1951 0000036  Age:32                                          ",
    # noqa E501
    "nmt_scalp_eeg_dataset/abnormal/eval/0000037.edf": b"0       0000037  M 13-May-1951 0000037  Age:32                                          ",
    # noqa E501
    "nmt_scalp_eeg_dataset/abnormal/eval/0000038.edf": b"0       0000038  M 13-May-1951 0000038  Age:32                                          ",
    # noqa E501
    "nmt_scalp_eeg_dataset/normal/train/0000039.edf": b"0       0000039  M 13-May-1951 0000039  Age:32                                          ",
    # noqa E501
    "nmt_scalp_eeg_dataset/normal/eval/0000040.edf": b"0       0000040  M 13-May-1951 0000040  Age:32                                          ",
    # noqa E501
    "nmt_scalp_eeg_dataset/normal/eval/0000041.edf": b"0       0000041  M 13-May-1951 0000041  Age:32                                          ",
    # noqa E501
    "nmt_scalp_eeg_dataset/abnormal/train/0000042.edf": b"0       0000042  M 13-May-1951 0000042  Age:32                                          ",
    # noqa E501
    "Labels.csv": b"0       recordname,label,age,gender,loc       1 0000001.edf,normal,22,not specified,train                                                                      ",
    # noqa E501
}


class _NMTMock(NMT):
    """Mocked class for testing and examples."""

    @mock.patch("pathlib.Path.exists", return_value=True)
    @mock.patch("braindecode.datasets.nmt._correct_dataset_path")
    @mock.patch("mne.datasets.fetch_dataset")
    @mock.patch("pandas.read_csv", new=_fake_pd_read_csv)
    @mock.patch("mne.io.read_raw_edf", new=_fake_raw)
    @mock.patch("glob.glob", return_value=_NMT_PATHS.keys())
    def __init__(
        self,
        mock_glob,
        mock_fetch,
        mock_correct_path,
        mock_path_exists,
        path,
        recording_ids=None,
        target_name="pathological",
        preload=False,
        n_jobs=1,
    ):
        # Prevent download by providing a dummy path if empty/None
        if not path:
            path = "mocked_nmt_path"

        # Mock fetch_dataset to return a valid path without downloading
        mock_fetch.return_value = path
        # Mock _correct_dataset_path to return the path as-is
        mock_correct_path.side_effect = lambda p, *args, **kwargs: p

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Cannot save date file")
            super().__init__(
                path=path,
                recording_ids=recording_ids,
                target_name=target_name,
                preload=preload,
                n_jobs=n_jobs,
            )
