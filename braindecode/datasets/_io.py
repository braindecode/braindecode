"""Low-level FIF window reading and Zarr memmap helpers for Braindecode datasets."""

from __future__ import annotations

import mmap
import os
from collections.abc import Sequence
from itertools import chain
from operator import attrgetter
from pathlib import Path
from uuid import UUID, uuid4

import mne
import numpy as np
from mne.io.constants import FIFF
from mne.utils import _soft_import

from .bids.hub_io import _restore_nan_from_json

_TAG_ROW = attrgetter("kind", "type", "size", "next", "pos")
_COALESCED_MAX_BYTES = 16 << 20


def _get_zarr():
    if "zarr" in globals():
        return globals()["zarr"]
    return _soft_import("zarr", purpose="lazy loading from Zarr", strict=False)


def _tag_rows(tags):
    """(kind, type, size, next, pos) of FIF tags as an int64 array (n, 5)."""
    flat = chain.from_iterable(map(_TAG_ROW, tags))
    return np.fromiter(flat, np.int64, 5 * len(tags)).reshape(-1, 5)


class _FifTagTable(Sequence):
    """The data-buffer tags of a lazy FIF raw as one int64 array.

    mne's FIF reader keeps one ``Tag`` object per data buffer in
    ``raw._raw_extras[i]["ent"]`` (one per second of signal with mne's default
    buffers), each with its attribute dict and integers once unpickled. A lazy
    dataset of many recordings holds millions of them in RAM, and every forked
    DataLoader worker copies the memory pages of those it reads (reference
    counts). This holds the same fields in 40 bytes per buffer and returns an
    equal ``Tag`` on access, so mne's own reads are unchanged.
    """

    def __init__(self, tags):
        self.tag_class = type(tags[0])
        self.table = _tag_rows(tags)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self.tag_class(*row) for row in self.table[i].tolist()]
        return self.tag_class(*self.table[i].tolist())


_TAG_FIELDS = ("kind", "type", "size", "next", "pos", "data")


def _compact_fif_tags(inst):
    """Swap the ``Tag`` lists of a FIF raw for `_FifTagTable` (in place).

    Only gap-free lists of directory tags (no ``None``, no ``data``) with mne's
    ``Tag`` fields are swapped; anything else is left as mne built it.
    """
    for extra in getattr(inst, "_raw_extras", ()):
        tags = extra.get("ent")
        if not isinstance(tags, list) or not tags:
            continue
        cls = type(tags[0])
        if tuple(getattr(cls, "__dataclass_fields__", ())) == _TAG_FIELDS and all(
            type(t) is cls and t.data is None for t in tags
        ):
            extra["ent"] = _FifTagTable(tags)
    return inst


def _read_fif_window(raw, start, stop, willneed=False):
    """Samples ``start:stop`` of a lazy FIF raw, copied from the file in one go.

    mne reads, casts and calibrates the FIF data buffers of a range one at a
    time (60 Python steps for a 60-s window saved with 1-s buffers, each through
    a buffered file whose buffer is 4 MB on network file systems). Here one
    slice of the memory-mapped file holds the bytes of every buffer in the
    range and one multiply calibrates them, with mne's arithmetic (float64 data
    times ``raw._cals``), so the values equal ``raw._getitem``'s. Returns None
    (the caller uses mne) unless ``raw`` is a lazy, single-file, uncompressed
    FIF raw of float32 buffers without projector, compensation or gaps.

    With ``willneed=True`` nothing is read and None is returned: the OS is
    only asked to start reading the window's bytes into the page cache in the
    background (``posix_fadvise(POSIX_FADV_WILLNEED)``).
    """
    if (
        not isinstance(raw, mne.io.Raw)
        or raw.preload
        or len(raw._raw_extras) != 1
        or raw._projector is not None
        or raw._comp is not None
    ):
        return None
    extra = raw._raw_extras[0]
    fname, bounds = extra["filename"], extra["bounds"]
    if not isinstance(fname, Path) or fname.suffix == ".gz":
        return None
    start, stop = start + raw._first_samps[0], stop + raw._first_samps[0]
    first = np.searchsorted(bounds, start, side="right") - 1
    tags = extra["ent"]
    if isinstance(tags, _FifTagTable):
        rows = tags.table[first : np.searchsorted(bounds, stop)]
    else:
        tags = tags[first : np.searchsorted(bounds, stop)]
        if any(t is None for t in tags):
            return None
        rows = _tag_rows(tags)
    if not len(rows) or (rows[:, 1] != FIFF.FIFFT_FLOAT).any():
        return None
    size, pos = rows[:, 2].tolist(), rows[:, 4].tolist()
    if willneed:  # only a hint: any error is left to the read itself
        try:
            with open(fname, "rb") as f:
                os.posix_fadvise(
                    f.fileno(),
                    pos[0],
                    pos[-1] + 16 + size[-1] - pos[0],
                    os.POSIX_FADV_WILLNEED,
                )
        except OSError:
            pass
        return None
    # mmap: no copy through a 4 MB read buffer, and a cold file is read around
    # the window by the kernel (as mne's 4 MB reads did), not window by window
    with open(fname, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        buf = m[pos[0] : pos[-1] + 16 + size[-1]]
    one = np.concatenate(
        [np.frombuffer(buf, ">f4", s // 4, p + 16 - pos[0]) for s, p in zip(size, pos)]
    ).reshape(-1, extra["orig_nchan"])[start - bounds[first] : stop - bounds[first]]
    picked = one[:, raw._read_picks[0]].T
    return np.multiply(picked, raw._cals[:, np.newaxis], order="C")


_COALESCED_MAX_BYTES = 2 * 1024 * 1024


def _zarr_to_memmap(zarr_path, group_name):
    """Materialise a zarr array as a float64 ``.npy`` memmap, race-free.

    Decompress the ``group_name`` array inside ``zarr_path`` into a
    float64 ``.npy`` file inside a sibling ``.<zarr>_memmap/`` cache
    directory and return the path to that file.  The dtype is float64
    because MNE objects wrap the memmap zero-copy and MNE requires
    float64 internally.  Callers open the result with
    ``np.load(path, mmap_mode='c')`` so preprocessing writes land in
    anonymous copy-on-write pages and never mutate the on-disk file.

    Concurrency contract
    --------------------
    Safe to call from any number of threads or processes concurrently
    on the same ``(zarr_path, group_name)``, on local POSIX, NFSv3,
    Lustre and SMB.  The published ``.npy`` file is **created exactly
    once and never replaced**: subsequent callers either hit the
    already-materialised file on the fast path or lose the
    publication race and discard their own copy.

    The atomic publication step is ``os.link``, not ``rename``.
    ``os.link(tmp, dst)`` either creates ``dst`` pointing at ``tmp``'s
    inode or fails with :class:`FileExistsError` when ``dst`` already
    exists — the "create only if absent" primitive we need, available
    on every POSIX filesystem.  ``rename`` was the wrong primitive:
    it atomically *replaces* its destination, which unlinks the inode
    that concurrent readers may already have ``mmap``'d.  On NFSv3
    that produced ``.nfsXXXX`` silly-rename files and intermittent
    ``SIGBUS`` when workers page-faulted on the unlinked inode.

    Under ``N`` concurrent writers, every racer materialises the data
    into its own per-call temp file and then tries to publish it; at
    most one ``os.link`` wins, and the losers silently ``unlink``
    their temp file in a ``finally`` block.  The wasted I/O scales
    with the number of racers; for the workloads braindecode targets
    (a handful of concurrent workers per group) it is negligible.

    Crash recovery: if a writer dies mid-run the only debris is a
    ``<group>.<uuid>.tmp.npy`` file.  Such files are unique per call
    so they can never collide with a live writer, they are never
    read by the fast path, and they do not prevent subsequent
    callers from producing a correct result.  Caches written by
    earlier braindecode versions remain valid for stores without a store ID.
    New stores have a separate cache for each export, including overwrites.
    """
    zarr_p = Path(zarr_path).absolute()
    cache_dir = zarr_p.parent / f".{zarr_p.name}_memmap"
    store_stat = zarr_p.stat()
    zarr = _get_zarr()
    root = zarr.open(str(zarr_p), mode="r")
    store_id = root.attrs.get("store_id")
    if store_id is not None:
        cache_dir /= UUID(store_id).hex
    npy_path = cache_dir / f"{group_name}.npy"

    if npy_path.exists():
        return npy_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    arr = root[group_name]["data"]
    # Unique per call, not per pid: threads of one process must not share it.
    # Exclusive creation, not tempfile.mkstemp, which would make it 0600.
    tmp_path = cache_dir / f"{group_name}.{uuid4().hex}.tmp.npy"
    tmp_path.open("xb").close()
    try:
        # Write chunk-by-chunk to avoid materialising the whole zarr
        # array in RAM.
        mm = np.lib.format.open_memmap(
            tmp_path, mode="w+", dtype=np.float64, shape=arr.shape
        )
        try:
            chunk0 = arr.chunks[0] if hasattr(arr, "chunks") else arr.shape[0]
            for start in range(0, arr.shape[0], chunk0):
                end = min(start + chunk0, arr.shape[0])
                mm[start:end] = np.asarray(arr[start:end], dtype=np.float64)
            mm.flush()
        finally:
            del mm

        # A writer may replace the store while the cache is filled; never publish
        # a mixture of chunks under the previous store's ID.
        if not os.path.samestat(store_stat, zarr_p.stat()):
            raise OSError(f"Zarr store {zarr_p} changed while populating its cache.")

        # Atomic publication.  ``os.link`` never replaces an existing
        # destination, so the published inode is immutable for the
        # lifetime of the cache directory.  Concurrent readers never
        # see their mmap'd inode vanish from under them.
        try:
            os.link(tmp_path, npy_path)
        except FileExistsError:
            # Another writer beat us to it.  Their file is the
            # canonical one; ours is discarded in the finally block.
            pass
    finally:
        # Always remove our private per-call temp file.  Its name is
        # unique per call so this cannot clobber a concurrent writer's
        # in-progress tmp file.
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass

    return npy_path


class _ZarrMixin:
    """Zarr-to-memmap lazy loading with MNE compatibility.

    Decompresses zarr to float64 ``.npy`` memmaps on first access.
    MNE objects (``raw``/``windows``) are reconstructed lazily on first
    property access, backed by copy-on-write memmaps so preprocessing
    writes go to RAM while the file stays untouched. Once exposed, the MNE
    object owns the signal and is transferred with its edits to spawned workers.
    """

    _zarr_data = None
    _mne_state = None  # Older lazy pickles omit the stored recording state.

    def _open_zarr(self):
        npy_path = getattr(self, "_zarr_cache_path", None)
        if npy_path is None or not npy_path.exists():
            current = _zarr_to_memmap(self._zarr_path, self._group_name)
            if npy_path is not None and current != npy_path:
                raise FileNotFoundError(
                    f"The cache for the original Zarr store was removed: {npy_path}"
                )
            self._zarr_cache_path = npy_path = current
        # 'c' = copy-on-write: reads from file, writes to RAM
        self._zarr_data = np.load(npy_path, mmap_mode="c")

    def _make_mne_info(self):
        """Reconstruct ``mne.Info`` from stored dict (no data I/O)."""
        return mne.Info.from_json_dict(_restore_nan_from_json(self._info_dict))

    @classmethod
    def _init_zarr_base(
        cls, zarr_path, group_name, description, info_dict, transform, mne_state
    ):
        """Shared ``_from_zarr`` preamble: create instance with zarr attrs."""
        if _get_zarr() is False:
            raise ImportError("zarr is required: pip install braindecode[hub]")
        from .base import RecordDataset

        obj = object.__new__(cls)
        RecordDataset.__init__(obj, description, transform)
        obj._zarr_path = Path(zarr_path)
        obj._group_name = group_name
        obj._info_dict = info_dict
        obj._mne_state = mne_state
        return obj

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("_zarr_data", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if (
            "_zarr_path" in state
            and state.get("_raw") is None
            and state.get("_windows") is None
        ):
            self._open_zarr()
