"""The left/right signal at each time in the trial: averages and single trials."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.stats import gaussian_kde

from . import config
from .over_time import TRIAL_WINDOW, binned_rates, split_in_halves, within
from .shared_state import noise_in_squared_length, remove_slow_trends, side_difference

# Average signal, in seconds from delay onset.
WINDOW_WIDTH = 0.1
WINDOW_STARTS = np.arange(-1.6, 1.601, 0.05).round(2)
HALVES = 6

BIN_WIDTH = 0.05
MIN_SEPARATION = 0.4
"""Half the distance between left and right control trials, in standard deviations."""

# Display of the distribution over single trials.
SIGNAL_VALUES = np.linspace(-2.4, 2.4, 480)
TIMES_SHOWN = 900
KERNEL_WIDTH = 0.28
OUTLIER = 8


def average_signal(session, seed=0):
    """Sums of one recording for the average signal over time, or None if it is too small.

    "control" and "silenced" have one projection per window on the control difference late in the
    delay. "control_length" is the squared length of that difference without noise. On control
    trials the two differences come from separate halves of the trials.
    """
    if not session.is_large_enough():
        return None
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    control_correct = session.trials(config.CONTROL, correct_only=True)
    silenced = session.trials(config.BOTH)
    late_rates = session.rates(config.LATE_DELAY, session.neurons)
    spread = late_rates[control_correct].std(0) + config.RATE_OFFSET

    def scaled(rates):
        return remove_slow_trends(rates / spread, (control, silenced), side)

    rng = np.random.default_rng(seed)
    halves = [split_in_halves(control, side, rng) for _ in range(HALVES)]
    late = scaled(late_rates)
    late_difference = side_difference(late, control, side)
    late_halves = [[side_difference(late, half, side) for half in pair] for pair in halves]
    on_control, on_silenced = [], []
    for start in WINDOW_STARTS:
        activity = scaled(session.rates((start, start + WINDOW_WIDTH), session.neurons))
        on_silenced.append(side_difference(activity, silenced, side) @ late_difference)
        products = [
            side_difference(activity, first, side) @ late_second
            + side_difference(activity, second, side) @ late_first
            for (first, second), (late_first, late_second) in zip(halves, late_halves)
        ]
        on_control.append(np.mean(products) / 2)
    noise = noise_in_squared_length(late, control, side)
    return {
        "mouse": session.mouse,
        "silenced_trials": len(silenced),
        "control_length": late_difference @ late_difference - noise,
        "control": on_control,
        "silenced": on_silenced,
    }


def share_of_control(measured, condition, weights):
    """Average signal in each window, one row for each row of `weights`."""
    weights = weights * [m["silenced_trials"] for m in measured]
    signal = weights @ np.array([m[condition] for m in measured])
    return signal / (weights @ np.array([m["control_length"] for m in measured]))[:, None]


def single_trial_signal(session, seed=0):
    """Signal in both hemispheres on every trial, or None if the recording is too small.

    Returns "signal" (left, right hemisphere x trials x time), positive for right, in units in
    which correct control trials average 1 late in the delay. The average of left and right trials
    is subtracted at each time. The axis for control trials comes from the other half of them.
    """
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    correct = session.trials(config.CONTROL, correct_only=True)
    silenced = session.trials(config.BOTH)
    in_right = session.in_right_hemisphere
    hemispheres = [session.neurons[~in_right], session.neurons[in_right]]
    if (
        min(len(neurons) for neurons in hemispheres) < config.MIN_NEURONS
        or session.per_side(silenced) < config.MIN_SILENCED_PER_SIDE
        or session.per_side(correct) < config.MIN_CONTROL_CORRECT_PER_SIDE
    ):
        return None
    halves = split_in_halves(control, side, np.random.default_rng(seed))
    signals, separations = [], []
    for neurons in hemispheres:
        rates, time = binned_rates(session, neurons, TRIAL_WINDOW, BIN_WIDTH)
        late = within(time, config.LATE_DELAY)
        signal = project_on_late_axis(rates, late, side, halves, correct, silenced)
        for trials in (control, silenced):
            signal[trials] -= middle(signal, trials, side)
        distance, spread = half_distance_and_spread(signal[:, late].mean(1), correct, side)
        signals.append(signal / distance)
        separations.append(distance / spread)
    return {
        "recording": session.name,
        "mouse": session.mouse,
        "time": time,
        "signal": np.array(signals),
        "control": control,
        "silenced": silenced,
        "instructed_right": side,
        "separation": min(separations),
    }


def project_on_late_axis(rates, late, side, halves, correct, silenced):
    """Projection of each trial at each time. Weights are differences divided by the variance."""
    late_rates = rates[:, :, late].mean(2)
    variance = (late_rates[correct].std(0) + config.RATE_OFFSET) ** 2
    projection = np.zeros((rates.shape[0], rates.shape[2]))

    def fill(trials, training):
        axis = side_difference(late_rates, training, side) / variance
        projection[trials] = np.einsum("tnb,n->tb", rates[trials], axis)

    fill(silenced, correct)
    for half, other in (halves, halves[::-1]):
        fill(half, np.intersect1d(other, correct))
    return projection


def middle(signal, trials, side):
    right, left = trials[side[trials] == 1], trials[side[trials] == 0]
    return (signal[right].mean(0) + signal[left].mean(0)) / 2


def half_distance_and_spread(values, trials, side):
    right, left = values[trials[side[trials] == 1]], values[trials[side[trials] == 0]]
    return (right.mean() - left.mean()) / 2, np.sqrt((right.var() + left.var()) / 2)


def distribution(signal, is_right, time):
    """Distribution of single trials at each time, with the same weight for left and right trials.

    Returns the times shown, the density (signal values x times), the share of right trials at
    each value, and the averages of left and right trials at the original times.
    """
    smooth = gaussian_filter1d(signal, 1.5, axis=1)
    shown = np.linspace(time[0], time[-1], TIMES_SHOWN)
    densities = []
    for v in (False, True):
        density = np.array([kernel_density(values) for values in smooth[is_right == v].T]).T
        density = gaussian_filter(density, (3, 0.7))
        densities.append(np.array([np.interp(shown, time, row) for row in density]))
    left, right = densities
    averages = [gaussian_filter1d(smooth[is_right == v].mean(0), 1) for v in (False, True)]
    return {
        "times_shown": shown,
        "density": (left + right) / 2,
        "share_right": right / (left + right + 1e-9),
        "side_averages": np.array(averages),
    }


def kernel_density(values):
    return gaussian_kde(values[np.abs(values) < OUTLIER], KERNEL_WIDTH)(SIGNAL_VALUES)
