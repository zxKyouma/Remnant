"""How well left and right trials can be told apart, measured by areas under the ROC curve."""

import zlib

import numpy as np

from . import config
from .decoding import roc_area

# Seconds from delay onset. The light ends at 0.8 s and the delay at 1.7 s.
WINDOWS = {
    "before the light": (-0.3, 0.0),
    "during the light": (0.2, 0.7),
    "0-0.3 s after": (0.8, 1.1),
    "0.3-0.6 s after": (1.1, 1.4),
    "0.6-0.9 s after": (1.4, 1.7),
}
VARIANCE_OFFSET = 0.5
"""Added to the variance of each neuron, in (spikes/s) squared."""
DIVISIONS = 10


def ordered_pairs(signal, lick_right, instructed_right):
    """Pairs of a right and a left lick with the same instruction.

    Returns the number of pairs in which the signal was larger on the trial with the right lick,
    and the number of all pairs.
    """
    larger = pairs = 0
    for side in (0, 1):
        own = instructed_right == side
        right, left = signal[own & lick_right], signal[own & ~lick_right]
        larger += np.greater.outer(right, left).sum()
        pairs += len(right) * len(left)
    return np.array([larger, pairs])


def neuron_weights(activity, trials, side):
    """Difference between right and left trials divided by the variance, for each neuron."""
    right, left = (activity[trials[side[trials] == v]] for v in (1, 0))
    variance = (right.var(0) + left.var(0)) / 2 + VARIANCE_OFFSET
    return (right.mean(0) - left.mean(0)) / variance


def areas_over_time(session):
    """ROC areas in the five windows (columns) for control and silenced trials (rows).

    Weights come from the last window on a random half of the correct control trials. Control
    trials are tested on the other half. Returns None if the recording is too small.
    """
    side = session.instructed_right
    control_correct = session.trials(config.CONTROL, correct_only=True, any_delay=True)
    silenced = session.trials(config.BOTH, any_delay=True)
    if (
        len(session.neurons) < config.MIN_NEURONS
        or session.per_side(control_correct) < config.MIN_CONTROL_CORRECT_PER_SIDE
        or session.per_side(silenced) < config.MIN_SILENCED_PER_SIDE
    ):
        return None

    rates = [session.rates(window, session.neurons) for window in WINDOWS.values()]
    rng = np.random.default_rng(zlib.crc32(f"{session.name}.npz".encode()))
    areas = np.zeros((2, len(WINDOWS)))
    for _ in range(DIVISIONS):
        in_training_half = np.zeros(len(side), bool)
        for v in (1, 0):
            own = rng.permutation(control_correct[side[control_correct] == v])
            in_training_half[own[::2]] = True
        training = control_correct[in_training_half[control_correct]]
        test = control_correct[~in_training_half[control_correct]]
        weights = neuron_weights(rates[-1], training, side)
        for row, trials in enumerate((test, silenced)):
            signal = np.column_stack([activity[trials] @ weights for activity in rates])
            areas[row] += roc_area(signal, side[trials] == 1) / DIVISIONS
    return areas


def average_over_mice(areas, mice, draws=2000, seed=0):
    """Mean over the recordings of each mouse, then over mice. Only mice are redrawn.

    Row 0 holds the estimate and each other row one bootstrap draw.
    """
    mice = np.asarray(mice)
    of_mouse = np.array([np.mean(areas[mice == mouse], 0) for mouse in np.unique(mice)])
    rng = np.random.default_rng(seed)
    drawn = [rng.integers(0, len(of_mouse), len(of_mouse)) for _ in range(draws)]
    return np.array([of_mouse.mean(0), *(of_mouse[own].mean(0) for own in drawn)])
