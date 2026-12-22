"""Dataset objects for some public datasets."""

# Authors: Hubert Banville <hubert.jbanville@gmail.com>
#          Lukas Gemein <l.gemein@gmail.com>
#          Simon Brandt <simonbrandt@protonmail.com>
#          David Sabbagh <dav.sabbagh@gmail.com>
#          Pierre Guetschel <pierre.guetschel@gmail.com>
#
# License: BSD (3-clause)

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import mne
import numpy as np
import pandas as pd

from braindecode.util import _update_moabb_docstring

from .base import BaseConcatDataset, RawDataset


def _find_dataset_in_moabb(dataset_name, dataset_kwargs=None):
    # soft dependency on moabb
    from moabb.datasets.utils import dataset_list

    for dataset in dataset_list:
        if dataset_name == dataset.__name__:
            # return an instance of the found dataset class
            if dataset_kwargs is None:
                return dataset()
            else:
                return dataset(**dataset_kwargs)
    raise ValueError(f"{dataset_name} not found in moabb datasets")


def _fetch_and_unpack_moabb_data(
    dataset, subject_ids=None, dataset_load_kwargs=None, keep_bad_annotations=False
):
    if dataset_load_kwargs is None:
        data = dataset.get_data(subject_ids)
    else:
        data = dataset.get_data(subjects=subject_ids, **dataset_load_kwargs)

    # MOABB's default pipeline (SetRawAnnotations) already puts each trial at
    # event + interval[0]
    pipeline = (dataset_load_kwargs or {}).get("process_pipeline")
    shifted = pipeline is None or _sets_raw_annotations(pipeline)
    raws, subject_ids, session_ids, run_ids = [], [], [], []
    for subj_id, subj_data in data.items():
        for sess_id, sess_data in subj_data.items():
            for run_id, raw in sess_data.items():
                annots = _annotations_from_moabb_stim_channel(raw, dataset, shifted)
                if keep_bad_annotations:
                    is_bad = [
                        d.upper().startswith("BAD") for d in raw.annotations.description
                    ]
                    bad = raw.annotations[np.flatnonzero(is_bad)]
                    # raw.annotations count from the acquisition start, annots from
                    # the first sample
                    annots.append(
                        bad.onset - raw.first_time, bad.duration, bad.description
                    )
                raw.set_annotations(annots)
                raws.append(raw)
                subject_ids.append(subj_id)
                session_ids.append(sess_id)
                run_ids.append(run_id)
    description = pd.DataFrame(
        {"subject": subject_ids, "session": session_ids, "run": run_ids}
    )
    return raws, description


def _sets_raw_annotations(pipeline):
    """Whether a MOABB ``process_pipeline``, or a step nested in it, is
    ``SetRawAnnotations``."""
    from moabb.datasets.preprocessing import SetRawAnnotations

    if isinstance(pipeline, SetRawAnnotations):
        return True
    return any(
        _sets_raw_annotations(step) for _, step in getattr(pipeline, "steps", [])
    )


def _annotations_from_moabb_stim_channel(raw, dataset, shifted=False):
    # find events from the stim channel
    stim_channels = mne.utils._get_stim_channel(None, raw.info, raise_error=False)
    if len(stim_channels) > 0:
        # returns an empty array if none found
        events = mne.find_events(raw, shortest_event=0, verbose=False)
        event_id = dataset.event_id
    else:
        events, event_id = mne.events_from_annotations(raw, verbose=False)

    # get annotations from events
    event_desc = {k: v for v, k in event_id.items()}
    # event samples include first_samp, annotation onsets start at the first sample
    annots = mne.annotations_from_events(
        events, raw.info["sfreq"], event_desc, first_samp=raw.first_samp
    )

    # set trial on and offset given by moabb; annotations that MOABB set (raws
    # without a stim channel, those of its raw cache included) already have the onset
    onset, offset = dataset.interval
    if len(stim_channels) > 0 or not shifted:
        annots.onset += onset
    annots.duration += offset - onset
    return annots


def fetch_data_with_moabb(
    dataset_name: str,
    subject_ids: list[int] | int | None = None,
    dataset_kwargs: dict[str, Any] | None = None,
    dataset_load_kwargs: dict[str, Any] | None = None,
    keep_bad_annotations: bool = False,
) -> tuple[list[mne.io.Raw], pd.DataFrame]:
    # ToDo: update path to where moabb downloads / looks for the data
    """Fetch data using moabb.

    Parameters
    ----------
    dataset_name : str | moabb.datasets.base.BaseDataset
        the name of a dataset included in moabb
    subject_ids : list(int) | int
        (list of) int of subject(s) to be fetched
    dataset_kwargs : dict, optional
        optional dictionary containing keyword arguments
        to pass to the moabb dataset when instantiating it.
    dataset_load_kwargs : dict, optional
        optional dictionary containing keyword arguments
        to pass to the moabb dataset's load_data method.
        Allows using the moabb cache_config=None and
        process_pipeline=None.
    keep_bad_annotations : bool, default=False
        Keep the annotations whose description starts with ``BAD``, which mark
        artifacts. With them, windows made with ``use_mne_epochs=True`` that overlap
        one are dropped. By default they are left out.

    Returns
    -------
    raws : mne.Raw
    info : pandas.DataFrame
    """
    if isinstance(dataset_name, str):
        dataset = _find_dataset_in_moabb(dataset_name, dataset_kwargs)
    else:
        from moabb.datasets.base import BaseDataset

        if isinstance(dataset_name, BaseDataset):
            dataset = dataset_name

    subject_id = [subject_ids] if isinstance(subject_ids, int) else subject_ids
    return _fetch_and_unpack_moabb_data(
        dataset,
        subject_id,
        dataset_load_kwargs=dataset_load_kwargs,
        keep_bad_annotations=keep_bad_annotations,
    )


class MOABBDataset(BaseConcatDataset):
    """A class for moabb datasets.

    Parameters
    ----------
    dataset_name : str
        name of dataset included in moabb to be fetched
    subject_ids : list(int) | int | None
        (list of) int of subject(s) to be fetched. If None, data of all
        subjects is fetched.
    dataset_kwargs : dict, optional
        optional dictionary containing keyword arguments
        to pass to the moabb dataset when instantiating it.
    dataset_load_kwargs : dict, optional
        optional dictionary containing keyword arguments
        to pass to the moabb dataset's load_data method.
        Allows using the moabb cache_config=None and
        process_pipeline=None.
    keep_bad_annotations : bool, default=False
        Keep the annotations whose description starts with ``BAD``, which mark
        artifacts. With them, windows made with ``use_mne_epochs=True`` that overlap
        one are dropped. By default they are left out.
    """

    def __init__(
        self,
        dataset_name: str,
        subject_ids: list[int] | int | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
        dataset_load_kwargs: dict[str, Any] | None = None,
        keep_bad_annotations: bool = False,
    ) -> None:
        # soft dependency on moabb
        from moabb import __version__ as moabb_version  # type: ignore

        if moabb_version == "1.0.0":
            warnings.warn(
                "moabb version 1.0.0 generates incorrect annotations. "
                "Please update to another version, version 0.5 or 1.1.0 "
            )

        raws, description = fetch_data_with_moabb(
            dataset_name,
            subject_ids,
            dataset_kwargs,
            dataset_load_kwargs=dataset_load_kwargs,
            keep_bad_annotations=keep_bad_annotations,
        )
        all_base_ds = [
            RawDataset(raw, row) for raw, (_, row) in zip(raws, description.iterrows())
        ]
        super().__init__(all_base_ds)


class BNCI2014_001(MOABBDataset):
    doc = """See moabb.datasets.bnci.BNCI2014_001

    Parameters
    ----------
    subject_ids : list(int) | int | None
        (list of) int of subject(s) to be fetched. If None, data of all
        subjects is fetched.
    """
    try:
        from moabb.datasets import BNCI2014_001 as _moabb_bnci

        __doc__ = _update_moabb_docstring(_moabb_bnci, doc)
        del _moabb_bnci
    except ModuleNotFoundError:
        __doc__ = doc  # keep moabb soft dependency, otherwise crash on loading of datasets.__init__.py

    def __init__(self, subject_ids: Sequence[int]) -> None:
        super().__init__("BNCI2014_001", subject_ids=subject_ids)


class HGD(MOABBDataset):
    doc = """See moabb.datasets.schirrmeister2017.Schirrmeister2017

    Parameters
    ----------
    subject_ids : list(int) | int | None
        (list of) int of subject(s) to be fetched. If None, data of all
        subjects is fetched.
    """
    try:
        from moabb.datasets import Schirrmeister2017 as _moabb_hgd

        __doc__ = _update_moabb_docstring(_moabb_hgd, doc)
        del _moabb_hgd
    except ModuleNotFoundError:
        __doc__ = doc  # keep moabb soft dependency, otherwise crash on loading of datasets.__init__.py

    def __init__(self, subject_ids: Sequence[int]) -> None:
        super().__init__("Schirrmeister2017", subject_ids=subject_ids)
