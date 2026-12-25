"""Average path of the population through the trial, for the graphical abstract."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import config
from .over_time import binned_rates, split_in_halves, within

BIN_WIDTH = 0.05
WINDOW = (-2.0, 2.6)
RATE_WINDOW = (-1.0, 1.7)
MIN_CONTROL_PER_SIDE = 20
SMOOTHING = 1.2


def average_rates(session, rng):
    """Scaled average rates, neurons x 3 x 2 x time, or None if the recording is too small.

    The second axis is the first half of the control trials, the second half and the silenced
    trials. The third is left and right trials.
    """
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    silenced = session.trials(config.BOTH)
    if (
        session.per_side(control) < MIN_CONTROL_PER_SIDE
        or session.per_side(silenced) < config.MIN_SILENCED_PER_SIDE
    ):
        return None
    rates, time = binned_rates(session, slice(None), WINDOW, BIN_WIDTH)
    control_rate = rates[control][:, :, within(time, RATE_WINDOW)].mean((0, 2))
    rates = rates[:, control_rate > config.MIN_RATE]
    if rates.shape[1] < config.MIN_NEURONS:
        return None
    late = rates[:, :, within(time, config.LATE_DELAY)].mean(2)
    spread = late[control].std(0) + config.RATE_OFFSET
    averages = [
        [rates[trials[side[trials] == v]].mean(0) / spread[:, None] for v in (0, 1)]
        for trials in (*split_in_halves(control, side, rng), silenced)
    ]
    return np.array(averages).transpose(2, 0, 1, 3)


def paths(rates):
    """Paths of control and silenced trials: 2 (signal, overall activity) x 2 (left, right) x time.

    The left/right axis and the direction of overall activity come from the first half of the
    control trials, the control path from the second. Both are 1 on control trials: the signal
    late in the delay, the activity on average over the delay.
    """
    time = WINDOW[0] + BIN_WIDTH * (np.arange(rates.shape[-1]) + 0.5)
    late, delay = within(time, config.LATE_DELAY), within(time, (0, config.DELAY))
    first_half = rates[:, 0]
    difference = (first_half[:, 1] - first_half[:, 0])[:, late].mean(1)
    activity = first_half.mean(1)[:, delay].mean(1)
    size = np.linalg.norm(activity)
    axis = difference - activity * (difference @ activity) / size**2
    axis /= np.linalg.norm(axis)

    smooth = gaussian_filter1d(rates[:, 1:], SMOOTHING, axis=3)
    signal = np.einsum("n,ncvt->cvt", axis, smooth)
    signal -= signal.mean(1, keepdims=True)
    half_distance = (signal[0, 1] - signal[0, 0])[late].mean() / 2
    overall = np.einsum("n,ncvt->cvt", activity / size, smooth) / size
    control, silenced = np.stack([signal / half_distance, overall], axis=1)
    return time, control, silenced
