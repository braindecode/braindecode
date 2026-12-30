"""Text and HTML representation builders for Braindecode datasets."""

from __future__ import annotations

import html as _html
from collections import Counter

import mne
import pandas as pd


def _channel_info(mne_obj):
    """Extract (n_ch, type_str, sfreq) from an mne object or mne.Info."""
    info = mne_obj if isinstance(mne_obj, mne.Info) else mne_obj.info
    n_ch = info["nchan"]
    sfreq = info["sfreq"]
    ch_types = info.get_channel_types()
    type_counts = Counter(ch_types)
    type_str = ", ".join(f"{cnt} {t.upper()}" for t, cnt in sorted(type_counts.items()))
    return n_ch, type_str, sfreq


def _html_row(label, value):
    """Generate a single HTML table row."""
    label = _html.escape(str(label))
    value = _html.escape(str(value))
    return f"<tr><td><b>{label}</b></td><td>{value}</td></tr>"


_METADATA_INTERNAL_COLS = {
    "i_window_in_trial",
    "i_trial_in_dataset",
    "i_start_in_trial",
    "i_stop_in_trial",
    "target",
}


def _metadata_summary(metadata):
    """Summarize window metadata into a dict.

    Returns a dict with keys: n_windows, target_info, extra_columns,
    window_info, is_lazy.
    """
    is_lazy = not isinstance(metadata, pd.DataFrame)

    if is_lazy:
        n_windows = len(metadata)
        columns = list(metadata.columns) if hasattr(metadata, "columns") else []
        extra_columns = [str(c) for c in columns if c not in _METADATA_INTERNAL_COLS]
        return {
            "n_windows": n_windows,
            "target_info": None,
            "extra_columns": extra_columns,
            "window_info": None,
            "is_lazy": True,
        }

    n_windows = len(metadata)
    extra_columns = [
        str(c) for c in metadata.columns if c not in _METADATA_INTERNAL_COLS
    ]

    target_info = None
    if "target" in metadata.columns:
        targets = metadata["target"]
        n_unique = targets.nunique()
        if n_unique <= 10:
            counts = targets.value_counts().sort_index().to_dict()
            target_info = f"{n_unique} unique ({counts})"
        else:
            target_info = f"{n_unique} unique targets"

    window_info = None
    if "i_start_in_trial" in metadata.columns and "i_stop_in_trial" in metadata.columns:
        sizes = metadata["i_stop_in_trial"] - metadata["i_start_in_trial"]
        if len(sizes) == 0:
            pass
        elif (min_s := int(sizes.min())) == (max_s := int(sizes.max())):
            window_info = {"min": min_s, "max": max_s, "uniform": True}
        else:
            window_info = {"min": min_s, "max": max_s, "uniform": False}

    return {
        "n_windows": n_windows,
        "target_info": target_info,
        "extra_columns": extra_columns,
        "window_info": window_info,
        "is_lazy": False,
    }


def _concat_metadata_summary(datasets):
    """Aggregate metadata summary across datasets without full concatenation.

    Returns a dict with keys: window_info, target_info, extra_columns.
    """
    overall_min = None
    overall_max = None
    target_counts = Counter()
    extra_cols = set()

    for ds in datasets:
        if getattr(ds, "_zarr_data", None) is not None:
            md = getattr(ds, "metadata", None)
        elif hasattr(ds, "windows"):
            md = ds.windows.metadata
        elif hasattr(ds, "metadata"):
            md = ds.metadata
        else:
            continue
        if md is None or len(md) == 0:
            continue

        extra_cols.update(
            str(c) for c in md.columns if c not in _METADATA_INTERNAL_COLS
        )
        if not isinstance(md, pd.DataFrame):
            # lazy metadata (lazy_metadata=True) only supports row access, as
            # in _metadata_summary: no window sizes or target counts from it
            continue

        if "i_start_in_trial" in md.columns and "i_stop_in_trial" in md.columns:
            sizes = md["i_stop_in_trial"] - md["i_start_in_trial"]
            if len(sizes) > 0:
                ds_min, ds_max = int(sizes.min()), int(sizes.max())
                overall_min = (
                    ds_min if overall_min is None else min(overall_min, ds_min)
                )
                overall_max = (
                    ds_max if overall_max is None else max(overall_max, ds_max)
                )

        if "target" in md.columns:
            target_counts.update(md["target"].value_counts().to_dict())

    window_info = None
    if overall_min is not None:
        window_info = {
            "min": overall_min,
            "max": overall_max,
            "uniform": overall_min == overall_max,
        }

    target_info = None
    if target_counts:
        n_unique = len(target_counts)
        if n_unique <= 10:
            sorted_counts = dict(sorted(target_counts.items()))
            target_info = f"{n_unique} unique ({sorted_counts})"
        else:
            target_info = f"{n_unique} unique targets"

    return {
        "window_info": window_info,
        "target_info": target_info,
        "extra_columns": sorted(extra_cols),
    }


class _ReprBuilder:
    """Lightweight builder that renders both text and HTML from the same data."""

    def __init__(self, cls_name, type_display=None):
        self._cls_name = cls_name
        self._type_display = type_display or cls_name
        self._header_parts = []
        self._header_rows = []
        self._items = []

    def add_header(self, header_text, label, value):
        """Add to both the compact ``<ClassName | ...>`` line and an HTML row."""
        self._header_parts.append(header_text)
        self._header_rows.append((label, value))
        return self

    def add_row(self, label, value):
        """Add a detail row (text: ``  label: value``, HTML: ``<tr>``)."""
        self._items.append(("row", label, value))
        return self

    def add_footnote(self, text):
        """Add a footnote (text: ``  (text)``, HTML: italic ``<td colspan=2>``)."""
        self._items.append(("footnote", text, None))
        return self

    def to_repr(self):
        if self._header_parts:
            parts = " | ".join(self._header_parts)
            lines = [f"<{self._cls_name} | {parts}>"]
        else:
            lines = [f"<{self._cls_name}>"]
        for kind, label, value in self._items:
            if kind == "row":
                lines.append(f"  {label}: {value}")
            else:
                lines.append(f"  ({label})")
        return "\n".join(lines)

    def to_html(self):
        rows = [_html_row("Type", self._type_display)]
        for label, value in self._header_rows:
            rows.append(_html_row(label, value))
        for kind, label, value in self._items:
            if kind == "row":
                html_label = label[0].upper() + label[1:]
                rows.append(_html_row(html_label, value))
            else:
                rows.append(
                    f"<tr><td colspan='2'><i>{_html.escape(str(label))}</i></td></tr>"
                )
        table_rows = "\n".join(rows)
        esc_name = _html.escape(str(self._cls_name))
        return (
            f"<table border='1' class='dataframe'>\n"
            f"  <thead><tr><th colspan='2'>{esc_name}</th></tr></thead>\n"
            f"  <tbody>\n{table_rows}\n  </tbody>\n</table>"
        )


def _build_raw_repr(ds):
    """Build repr for RawDataset."""
    b = _ReprBuilder(type(ds).__name__)
    if ds._raw is not None:
        n_ch, type_str, sfreq = _channel_info(ds._raw)
        n_times = len(ds._raw.times)
    else:
        n_ch, type_str, sfreq = _channel_info(ds._make_mne_info())
        n_times = ds._zarr_data.shape[1]
    duration = n_times / sfreq if sfreq > 0 else 0
    b.add_header(f"{n_ch} ch ({type_str})", "Channels", f"{n_ch} ({type_str})")
    b.add_header(f"{sfreq:.1f} Hz", "Sfreq", f"{sfreq:.1f} Hz")
    b.add_header(
        f"{n_times} samples ({duration:.1f} s)",
        "Samples",
        f"{n_times} ({duration:.1f} s)",
    )
    if ds.description is not None:
        desc_items = ", ".join(f"{k}={v}" for k, v in ds.description.items())
        b.add_row("description", desc_items)
    if ds._zarr_data is not None:
        b.add_footnote("Data loaded lazily from Zarr")
    return b


def _build_windowed_repr(
    cls_name, n_windows, mne_obj, crop_inds, description, metadata
):
    """Build repr for EEGWindowsDataset and WindowsDataset."""
    b = _ReprBuilder(cls_name)
    n_ch, type_str, sfreq = _channel_info(mne_obj)
    b.add_header(f"{n_windows} windows", "Windows", n_windows)
    b.add_header(f"{n_ch} ch ({type_str})", "Channels", f"{n_ch} ({type_str})")
    if len(crop_inds) > 0:
        # list(): with lazy_metadata=True, a row of crop_inds is a pd.Series
        # labelled by column name, so first[2] would look up a label, not a position
        first = list(crop_inds[0])
        win_samples = int(first[2] - first[1])
        win_secs = win_samples / sfreq
        b.add_header(
            f"{win_samples} samples/win ({win_secs:.3f} s)",
            "Window size",
            f"{win_samples} samples ({win_secs:.3f} s)",
        )
    b.add_header(f"{sfreq:.1f} Hz", "Sfreq", f"{sfreq:.1f} Hz")
    if description is not None:
        desc_items = ", ".join(f"{k}={v}" for k, v in description.items())
        b.add_row("description", desc_items)
    if metadata is not None:
        summary = _metadata_summary(metadata)
        if summary["is_lazy"]:
            b.add_row("metadata", f"lazy ({summary['n_windows']} windows)")
        else:
            if summary["target_info"]:
                b.add_row("targets", summary["target_info"])
            if summary["extra_columns"]:
                b.add_row("extra metadata", ", ".join(summary["extra_columns"]))
    return b


def _build_concat_repr(concat_ds):
    """Build repr for BaseConcatDataset."""
    n_ds = len(concat_ds.datasets)
    b = _ReprBuilder("BaseConcatDataset")
    if n_ds == 0:
        b.add_header("0 datasets", "Recordings", 0)
        return b

    n_total = len(concat_ds)
    first_ds = concat_ds.datasets[0]
    ds_type = type(first_ds).__name__
    if getattr(first_ds, "_zarr_data", None) is not None:
        info = first_ds._make_mne_info()
    elif hasattr(first_ds, "windows"):
        info = first_ds.windows.info
    elif hasattr(first_ds, "raw"):
        info = first_ds.raw.info
    else:
        info = None
    is_windowed = info is not None and hasattr(first_ds, "crop_inds")

    b._type_display = f"BaseConcatDataset of {ds_type}"
    b.add_header(f"{n_ds} {ds_type}(s)", "Recordings", n_ds)
    b.add_header(f"{n_total} total samples", "Total samples", n_total)

    if info is not None:
        n_ch, type_str, sfreq = _channel_info(info)
        b.add_row("Sfreq*", f"{sfreq:.1f} Hz")
        b.add_row("Channels*", f"{n_ch} ({type_str})")

        ch_names = info["ch_names"]
        if len(ch_names) <= 10:
            ch_str = ", ".join(ch_names)
        else:
            ch_str = ", ".join(ch_names[:10]) + f", ... (+{len(ch_names) - 10} more)"
        b.add_row("Ch. names*", ch_str)

        montage = info.get_montage()
        if montage is not None:
            b.add_row("Montage*", montage.get_positions()["coord_frame"])

        if not is_windowed:
            duration = len(first_ds) / sfreq
            b.add_row("Duration*", f"{duration:.1f} s")

        b.add_footnote("* from first recording")

    desc = concat_ds.description
    if desc is not None and not desc.empty:
        col_str = ", ".join(str(c) for c in desc.columns)
        b.add_row(
            "Description",
            f"{desc.shape[0]} recordings × {desc.shape[1]} columns [{col_str}]",
        )

    if is_windowed:
        try:
            summary = _concat_metadata_summary(concat_ds.datasets)
            if summary["window_info"] is not None and info is not None:
                wi = summary["window_info"]
                if wi["uniform"]:
                    win_secs = wi["min"] / sfreq
                    b.add_row("Window", f"{wi['min']} samples ({win_secs:.3f} s)")
                else:
                    min_secs = wi["min"] / sfreq
                    max_secs = wi["max"] / sfreq
                    b.add_row(
                        "Window",
                        f"{wi['min']}-{wi['max']} samples ({min_secs:.3f}-{max_secs:.3f} s)",
                    )
            if summary["target_info"]:
                b.add_row("Targets", summary["target_info"])
            if summary["extra_columns"]:
                b.add_row("Extra meta", ", ".join(summary["extra_columns"]))
        except (TypeError, AttributeError):
            pass

    return b
