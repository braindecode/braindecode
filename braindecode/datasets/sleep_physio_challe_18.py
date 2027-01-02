"""PhysioNet Challenge 2018 dataset."""

# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
# License: BSD (3-clause)
# Code copied from the repository
# https://github.com/hubertjb/dynamic-spatial-filtering

import os
import os.path as op
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.datasets.sleep_physionet._utils import _fetch_one
from mne.datasets.utils import _get_path
from mne.utils import warn

from braindecode.datasets import BaseConcatDataset, RawDataset

PC18_DIR = op.join(op.dirname(__file__), "data", "pc18")
PC18_RECORDS = op.join(PC18_DIR, "sleep_records.csv")
PC18_INFO = op.join(PC18_DIR, "age-sex.csv")
PC18_URL = "https://physionet.org/files/challenge-2018/1.0.0/"
PC18_SHA1_TRAINING = op.join(PC18_DIR, "training_SHA1SUMS")
PC18_SHA1_TEST = op.join(PC18_DIR, "test_SHA1SUMS")
PC18_METAINFO_URL = "https://zenodo.org/records/13823458/files/"


# Function to download a file if it doesn't exist
def _download_if_missing(file_path, url):
    folder_path = op.dirname(file_path)

    # Ensure the folder exists
    if not op.exists(folder_path):
        warn(f"Directory {folder_path} not found. Creating directory.")
        os.makedirs(folder_path)

    # Check if file exists, if not download it
    if not op.exists(file_path):
        warn(f"{file_path} not found. Downloading from {url}")
        urllib.request.urlretrieve(url, file_path)


def ensure_metafiles_exist() -> None:
    files_to_check = {
        PC18_RECORDS: PC18_METAINFO_URL + "sleep_records.csv",
        PC18_INFO: PC18_METAINFO_URL + "age-sex.csv",
        PC18_SHA1_TRAINING: PC18_METAINFO_URL + "training_SHA1SUMS",
        PC18_SHA1_TEST: PC18_METAINFO_URL + "test_SHA1SUMS",
    }

    for file_path, url in files_to_check.items():
        _download_if_missing(file_path, url)


def _data_path(path=None):
    """Get path to local copy of PC18 dataset."""
    key = "PC18_DATASET_PATH"
    name = "PC18_DATASET_SLEEP"
    path = _get_path(path, key, name)
    subdirs = os.listdir(path)
    if "training" in subdirs or "test" in subdirs:  # the specified path is
        # already at the training and test folders level
        return path
    else:
        return op.join(path, "pc18-sleep-data")


def fetch_pc18_data(
    subjects: Sequence[int],
    path: str | Path | None = None,
    force_update: bool = False,
    base_url: str = PC18_URL,
) -> list[list[str | None]]:
    """Get paths to local copies of PhysioNet Challenge 2018 dataset files.

    This will fetch data from the publicly available PhysioNet Computing in
    Cardiology Challenge 2018 dataset on sleep arousal detection [1]_ [2]_.
    This corresponds to 1983 recordings from individual subjects with
    (suspected) sleep apnea. The dataset is separated into a training set with
    994 recordings for which arousal annotation are available and a test set
    with 989 recordings for which the labels have not been revealed. Across the
    entire dataset, mean age is 55 years old and 65% of recordings are from
    male subjects.

    More information can be found on the
    `physionet website <https://physionet.org/content/challenge-2018/1.0.0/>`_.

    Parameters
    ----------
    subjects : list of int
        The subjects to use. Can be in the range of 0-1982 (inclusive). Test
        recordings are 0-988, while training recordings are 989-1982.
    path : None | str
        Location of where to look for the PC18 data storing location. If None,
        the environment variable or config parameter ``PC18_DATASET_PATH``
        is used. If it doesn't exist, the "~/mne_data" directory is used. If
        the dataset is not found under the given path, the data will be
        automatically downloaded to the specified folder.
    force_update : bool
        Force update of the dataset even if a local copy exists.
    base_url : str
        The URL root.

    Returns
    -------
    paths : list of list
        One ``[psg, header, arousal]`` list of local paths per recording;
        ``arousal`` is None for the test recordings.

    References
    ----------
    .. [1] Mohammad M Ghassemi, Benjamin E Moody, Li-wei H Lehman, Christopher
      Song, Qiao Li, Haoqi Sun, Roger G Mark, M Brandon Westover, Gari D
      Clifford. You Snooze, You Win: the PhysioNet/Computing in Cardiology
      Challenge 2018.
    .. [2] Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C.,
      Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and
      PhysioNet: Components of a new research resource for complex physiologic
      signals. Circulation [Online]. 101 (23), pp. e215–e220.)
    """
    records = pd.read_csv(PC18_RECORDS)
    psg_records = records[records["Record type"] == "PSG"]
    hea_records = records[records["Record type"] == "Header"]
    arousal_records = records[records["Record type"] == "Arousal"]

    unknown = sorted(set(subjects) - set(psg_records["Subject"]))
    if unknown:
        raise ValueError(f"Unknown subjects {unknown}: use integers from 0 to 1982.")

    path = _data_path(path=path)
    params = [path, force_update, base_url]

    fnames = []
    for subject in subjects:
        for idx in np.where(psg_records["Subject"] == subject)[0]:
            psg_fname = _fetch_one(
                psg_records["fname"].iloc[idx], psg_records["sha"].iloc[idx], *params
            )
            hea_fname = _fetch_one(
                hea_records["fname"].iloc[idx], hea_records["sha"].iloc[idx], *params
            )
            if psg_records["Split"].iloc[idx] == "training":
                train_idx = np.where(arousal_records["Subject"] == subject)[0][0]
                arousal_fname = _fetch_one(
                    arousal_records["fname"].iloc[train_idx],
                    arousal_records["sha"].iloc[train_idx],
                    *params,
                )
            else:
                arousal_fname = None
            fnames.append([psg_fname, hea_fname, arousal_fname])

    return fnames


def _convert_wfdb_anns_to_mne_annotations(annots, recording_end):
    """Convert the sleep stages of a wfdb.io.Annotation to MNE annotations.

    A stage annotation marks a change: it lasts until the next stage, and the
    last one for the whole 30 s epochs left in the recording, as in the
    challenge's per-sample labels (``*-arousal.mat``). A stage with no whole
    epoch left, or starting at or after the end, is dropped. Arousal and
    respiratory events, the paired ``(event`` and ``event)`` labels, are not
    kept.

    Parameters
    ----------
    annots : wfdb.io.Annotation
        Annotation object obtained by e.g. loading an annotation file with
        wfdb.rdann().
    recording_end : float
        Duration of the recording in seconds, from its first sample.

    Returns
    -------
    mne.Annotations :
        MNE Annotations object.
    """
    ann_chs = set(annots.chan)
    onsets = annots.sample / annots.fs
    new_onset, new_duration, new_description = list(), list(), list()
    for channel_name in ann_chs:
        mask = annots.chan == channel_name
        ch_onsets = onsets[mask]
        ch_descs = np.array(annots.aux_note)[mask]

        # Events with beginning and end, defined by '(event' and 'event)'
        if all([(i.startswith("(") or i.endswith(")")) for i in ch_descs]):
            pass
        else:  # Sleep stage-like annotations
            # A stage at or after the end has no data; dropping it first keeps the
            # stage before it from running past the recording.
            inside = ch_onsets < recording_end
            if not inside.all():
                warn(
                    f"Dropping the stages at {ch_onsets[~inside]} s, at or after the "
                    f"recording end ({recording_end} s)."
                )
                ch_onsets, ch_descs = ch_onsets[inside], ch_descs[inside]
                if not len(ch_onsets):
                    continue
            # The last stage gets the whole 30 s epochs left in the recording: a
            # partial epoch is not scored, and for stages on the 30 s grid the stop
            # stays off the last sample, which resampling can round past. The time
            # left is counted in annotation samples, so float error cannot drop
            # an epoch.
            left = round((recording_end - ch_onsets[-1]) * annots.fs) / annots.fs
            last = left // 30 * 30
            ch_durations = np.diff(ch_onsets, append=ch_onsets[-1] + last)
            if last == 0:
                ch_onsets, ch_durations, ch_descs = (
                    ch_onsets[:-1],
                    ch_durations[:-1],
                    ch_descs[:-1],
                )
            bad = ch_durations <= 0
            if np.any(bad):
                raise ValueError(
                    "Stage annotations must have positive durations; got "
                    f"{ch_durations[bad]} s at onsets {ch_onsets[bad]} s."
                )
            new_onset.extend(ch_onsets)
            new_duration.extend(ch_durations)
            new_description.extend(ch_descs)

    mne_annots = mne.Annotations(
        new_onset, new_duration, new_description, orig_time=None
    )

    return mne_annots


class SleepPhysionetChallenge2018(BaseConcatDataset):
    """Physionet Challenge 2018 polysomnography dataset.

    Sleep dataset from https://physionet.org/content/challenge-2018/1.0.0/.
    Contains overnight recordings from 1983 subjects with (suspected) sleep apnea.

    The total size is 266 GB, so make sure you have enough space before
    downloading.

    See `fetch_pc18_data` for a more complete description.

    The annotations are the sleep stages, each lasting until the next stage or,
    for the last one, the last whole 30 s epoch of the recording. The arousal
    and respiratory events of the challenge are not loaded.

    Parameters
    ----------
    subject_ids : list(int) | str | None
        (list of) int of subject(s) to be loaded.
        - If `None`, loads all subjects (both training and test sets [no label associated]).
        - If `"training"`, loads only the training set subjects.
        - If `"test"`, loads only the test set subjects, no label associated!
        - Otherwise, expects an iterable of subject IDs.
    path : None | str
        Location of where to look for the PC18 data storing location. If None,
        the environment variable or config parameter ``PC18_DATASET_PATH``
        is used. If it doesn't exist, the "~/mne_data" directory is used. If
        the dataset is not found under the given path, the data will be
        automatically downloaded to the specified folder.
    load_eeg_only : bool
        If True, only load the EEG channels and discard the others (EOG, EMG,
        temperature, respiration) to avoid resampling the other signals.
    preproc : list(Preprocessor) | None
        List of preprocessors to apply to each file individually. This way the
        data can e.g., be downsampled (temporally and spatially) to limit the
        memory usage of the entire Dataset object. This also enables applying
        preprocessing in parallel over the recordings.
    n_jobs : int
        Number of parallel processes.
    """

    def __init__(
        self,
        subject_ids: Sequence[int] | str = "training",
        path: str | Path | None = None,
        load_eeg_only: bool = True,
        preproc: Sequence | None = None,
        n_jobs: int = 1,
    ) -> None:
        if subject_ids is None:
            subject_ids = range(1983)
            warn(
                """"
                You are loading the complete dataset (0 to 1982),
                which includes a portion of the test set (0 to 988)
                from the Physionet Challenge 2018. Note that the test set
                does not have associated labels, so supervised classification
                cannot be performed on these data.""",
                UserWarning,
            )
        elif subject_ids == "training":
            subject_ids = range(989, 1983)
        elif subject_ids == "test":
            subject_ids = range(989)
            warn(
                """
                This subset does not have associated labels, so supervised
                classification (sleep stage) cannot be performed on this data.
                You can also use the meta information as a label to perform
                another task.
                """
            )
        else:
            # If subject_ids is an iterable, check if it includes any test set IDs
            if any(sid < 989 for sid in subject_ids):
                warn(
                    """
                You are loading a subset of the data that includes test set
                subjects (subject IDs: 0 to 988). These subjects do not have
                associated labels, which means supervised classification
                (sleep stage) cannot be performed on this data. You can also
                use the meta information as a label to perform another task.
                """,
                    UserWarning,
                )

        ensure_metafiles_exist()

        paths = fetch_pc18_data(subject_ids, path=path)

        self.info_df = pd.read_csv(PC18_INFO)

        if n_jobs == 1:
            all_base_ds = [
                self._load_raw(
                    subj_nb=subject_id,
                    raw_fname=p[0],
                    arousal_fname=p[2],
                    load_eeg_only=load_eeg_only,
                    preproc=preproc,
                )
                for subject_id, p in zip(subject_ids, paths)
            ]
        else:
            all_base_ds = Parallel(n_jobs=n_jobs)(
                delayed(self._load_raw)(
                    subject_id,
                    p[0],
                    p[2],
                    load_eeg_only=load_eeg_only,
                    preproc=preproc,
                )
                for subject_id, p in zip(subject_ids, paths)
            )
        super().__init__(all_base_ds)

    def _load_raw(self, subj_nb, raw_fname, arousal_fname, load_eeg_only, preproc):
        # Imported here so that ``import braindecode.datasets`` does not import
        # wfdb, whose own import emits a DeprecationWarning with pandas >= 3.1.
        import wfdb

        channel_types = ["eeg"] * 7
        if load_eeg_only:
            channels = list(range(7))
        else:
            channel_types += ["emg", "misc", "misc", "misc", "misc", "ecg"]
            channels = None

        # Load raw signals and header
        record = wfdb.io.rdrecord(op.splitext(raw_fname[0])[0], channels=channels)

        # Convert to right units for MNE (EEG should be in V)
        data = record.p_signal.T
        data[np.array(record.units) == "uV"] /= 1e6
        data[np.array(record.units) == "mV"] /= 1e3
        info = mne.create_info(record.sig_name, record.fs, channel_types)
        raw_file = mne.io.RawArray(data, info)

        # Extract annotations
        if arousal_fname is not None:
            annots = wfdb.rdann(
                op.splitext(raw_fname[0])[0],
                "arousal",
                sampfrom=0,
                sampto=None,
                shift_samps=False,
                return_label_elements=["symbol"],
                summarize_labels=False,
            )
            mne_annots = _convert_wfdb_anns_to_mne_annotations(
                annots, raw_file.n_times / raw_file.info["sfreq"]
            )
            raw_file = raw_file.set_annotations(mne_annots)

        record_name = op.splitext(op.basename(raw_fname[0]))[0]
        record_info = self.info_df[self.info_df["Record"] == record_name].iloc[0]
        if record_info["Record"].startswith("tr"):
            split = "training"
        elif record_info["Record"].startswith("te"):
            split = "test"
        else:
            split = "unknown"

        desc = pd.Series(
            {
                "subject": subj_nb,
                "record": record_info["Record"],
                "split": split,
                "age": record_info["Age"],
                "sex": record_info["Sex"],
            },
            name="",
        )
        base_dataset = RawDataset(raw_file, desc)

        if preproc is not None:
            from braindecode.preprocessing.preprocess import _preprocess

            _preprocess(base_dataset, None, preproc)

        return base_dataset
