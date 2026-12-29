"""Reconstruct the speech envelope from continuous EEG
=====================================================

How much does a listener's EEG tell us about the changing intensity of
speech? Fit a linear decoder to one stretch of a recording and reconstruct
the broadband envelope on a later stretch. Time shifts help check whether the
reconstruction follows the timing of the stimulus.

The first run downloads about 58 MB through MNE. We use the speech sample
from the `mTRF Toolbox <https://doi.org/10.3389/fnhum.2016.00604>`_
(Crosse et al., 2016), recorded during continuous speech listening
(Lalor and Foxe, 2010). The sample contains about two minutes of 128-channel
EEG and a synchronized envelope at 128 Hz.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from mne.datasets import mtrf
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler

from braindecode import EEGRegressor
from braindecode.training import TimeSeriesLoss

# %%
# Align the envelope with the neural response
# --------------------------------------------
# For the envelope at sample t, use EEG from t through t + 250 ms.
# A valid convolution places its first output at the start of this interval.
# This decoder therefore needs 250 ms of future EEG.
#
# Split before fitting the scalers or constructing any input windows. Leave
# a second unused between the two parts. Drop the final 250 ms of each
# target because those samples lack a complete response interval.

data = loadmat(mtrf.data_path(update_path=False) / "speech_data.mat")
sfreq = int(data["Fs"].item())
lag = round(0.25 * sfreq)
stop, start = 90 * sfreq, 91 * sfreq

eeg, envelope = data["EEG"], data["envelope"]
x_scaler = StandardScaler().fit(eeg[:stop])
y_scaler = StandardScaler().fit(envelope[: stop - lag])


def as_batch(values, scaler):
    """Convert time by channel arrays to one batch of channel by time data."""
    return scaler.transform(values).T[None].astype(np.float32)


x_train = as_batch(eeg[:stop], x_scaler)
x_test = as_batch(eeg[start:], x_scaler)
y_train = as_batch(envelope[: stop - lag], y_scaler)
y_test = as_batch(envelope[start:-lag], y_scaler)

# %%
# Learn a filter for each electrode
# ----------------------------------
# Each filter has one weight per lag, including lag zero. The convolution
# sums the filtered signals over electrodes. Start the linear decoder at
# zero and take one full-recording gradient step per epoch.
#
# Keep every prediction with ``aggregate_predictions=False``.
# :class:`~braindecode.training.TimeSeriesLoss` aligns shorter predictions
# to the **end** of a target. Passing the trimmed target makes the lengths
# equal and keeps the start of each response aligned with its stimulus.

decoder = torch.nn.Conv1d(eeg.shape[1], 1, kernel_size=lag + 1, bias=False)
torch.nn.init.zeros_(decoder.weight)
regressor = EEGRegressor(
    decoder,
    cropped=True,
    aggregate_predictions=False,
    criterion=TimeSeriesLoss,
    criterion__loss_function=torch.nn.functional.mse_loss,
    optimizer=torch.optim.SGD,
    lr=0.0002,
    optimizer__momentum=0.9,
    batch_size=1,
    max_epochs=40,
    train_split=None,
    verbose=0,
)
regressor.fit(x_train, y_train)

# %%
# Check timing on the held-out segment
# -------------------------------------
# Score all valid samples with Pearson correlation. Compare with every
# whole-second circular shift that leaves at least one second before
# wrapping back to the original alignment. A shift can score as high as
# the aligned envelope in this short recording. The shifted scores share
# samples, so treat them as a timing check.
#
# Generalization to other stories and listeners requires separate recordings.

prediction = regressor.predict(x_test)[0, 0]
target = y_test[0, 0]
assert prediction.shape == target.shape == (len(eeg) - start - lag,)
aligned = np.corrcoef(prediction, target)[0, 1]
shifts = np.arange(1, len(target) // sfreq)
shifted = [np.corrcoef(prediction, np.roll(target, s * sfreq))[0, 1] for s in shifts]
print(f"Pearson r with aligned speech {aligned:.3f}")
print(
    f"Median over {len(shifts)} shifts {np.median(shifted):.3f}, max {max(shifted):.3f}"
)

# %%
# Show the first five seconds on the training scale. The correlations on
# the right use the full test segment.

n_show = 5 * sfreq
time = np.arange(n_show) / sfreq
fig, (ax, control) = plt.subplots(
    1, 2, figsize=(10, 3), width_ratios=(2, 1), layout="constrained"
)
ax.plot(time, target[:n_show], label="Speech envelope", color="0.45")
ax.plot(time, prediction[:n_show], label="EEG reconstruction", color="tab:blue")
ax.set(xlabel="Time from test start (s)", ylabel="Envelope (training SD)")
ax.legend()
control.scatter(shifts, shifted, color="0.45", s=16)
control.axhline(aligned, color="tab:blue", linestyle="--")
control.set(xlabel="Circular shift (s)", ylabel="Pearson r")
control.set_title(f"Aligned r = {aligned:.3f}", color="tab:blue")
plt.show()
