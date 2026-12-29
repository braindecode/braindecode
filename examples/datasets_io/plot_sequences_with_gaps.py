"""Keep sequences within continuous stretches of a recording
===========================================================

After dropping a bad window, two adjacent rows of metadata can be a minute
apart. A sequence model would see a jump in time. Here we keep sleep epochs
on a regular grid with :class:`~braindecode.samplers.SequenceSampler` and
:class:`~braindecode.samplers.BalancedSequenceSampler`. The same check works
for overlapping seizure or movement windows when their stride is known.

Split by participant or recording **before** building sequences. Work on a
copy of each split's metadata so that sampling positions still refer to
that split. This example uses synthetic metadata and needs no downloads.
"""

# Authors: Braindecode contributors
# License: BSD (3-clause)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from braindecode.samplers import BalancedSequenceSampler, SequenceSampler

# %%
# Spot the jump
# -------------
#
# Consider two nights from one participant. The first night is missing the
# epoch starting at 90 seconds. The second night starts with 210 seconds
# of discarded data. Each retained row has a start sample in its
# own recording, as in the output of
# :meth:`~braindecode.datasets.BaseConcatDataset.get_metadata`.

sfreq = 100
stride = 30 * sfreq
metadata = pd.DataFrame(
    {
        "subject": 1,
        "i_dataset": [0] * 6 + [1] * 3,
        "i_start_in_trial": np.array([0, 1, 2, 4, 5, 6, 7, 8, 9]) * stride,
        "target": [0, 1, 2, 2, 2, 3, 0, 1, 2],
    }
)

# %%
# The sampler groups rows by recording. It has no way to infer how far
# apart windows should be. For example, the second sequence contains the
# epochs starting at 30, 60 and 120 seconds.

before = list(SequenceSampler(metadata, n_windows=3, n_windows_stride=1))
starts = metadata["i_start_in_trial"].to_numpy()
print("Second sequence in seconds", starts[list(before[1])] / sfreq)

# %%
# Mark each continuous stretch
# ----------------------------
#
# Start a new stretch whenever the recording changes or the difference
# between start samples differs from the expected stride. Use the stride
# between **window starts**, even when it is shorter than the window length.
# This requires rows in acquisition order and a common sample clock within
# each recording. Keep the original recording IDs for reporting results.

new_recording = metadata["i_dataset"].diff().ne(0)
off_grid = metadata["i_start_in_trial"].diff().ne(stride)
segments = metadata.assign(i_dataset=(new_recording | off_grid).cumsum())
after = list(SequenceSampler(segments, n_windows=3, n_windows_stride=1))
print("Row positions in the retained sequences", after)

# %%
# The first night now has two complete sequences. Each dot is a window
# start. The two dashed lines would have joined windows across the gap.

fig, axes = plt.subplots(2, 1, figsize=(7, 3.7), sharex=True, layout="constrained")
for ax, sequences, title in zip(
    axes, [before, after], ["Grouped by night", "Grouped by continuous stretch"]
):
    ax.axvspan(90, 120, color="0.92")
    for row, indices in enumerate(sequences):
        if metadata["i_dataset"].iloc[indices[0]] != 0:
            continue
        samples = starts[list(indices)]
        jumps = np.any(np.diff(samples) != stride)
        ax.plot(
            samples / sfreq,
            [row] * len(indices),
            "o--" if jumps else "o-",
            color="#B84A14" if jumps else "#006C75",
            linewidth=2,
        )
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_yticks([])
    ax.spines[["left", "right", "top"]].set_visible(False)
axes[0].text(105, 0, "Gap", ha="center", va="center")
axes[-1].set(xticks=np.arange(0, 181, 30), xlabel="Window start in the first night (s)")
plt.show()

# %%
# Check both sampling strategies
# ------------------------------
#
# The balanced sampler now draws a stretch first and a target class within
# it. A fragmented night can therefore receive more weight than an intact
# night. Both samplers leave out stretches shorter than three windows.
# Use the original night IDs to audit which windows contribute to a score.

balanced = BalancedSequenceSampler(
    segments, n_windows=3, n_sequences=12, random_state=42
)
for sequence in [*after, *balanced]:
    positions = list(sequence)
    assert metadata["i_dataset"].iloc[positions].nunique() == 1
    assert np.all(np.diff(starts[positions]) == stride)
