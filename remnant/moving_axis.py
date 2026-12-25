"""Signal on single trials with an axis learned separately at each time (Figure 3H).

Positive values point to the instructed side, and the average correct control trial is 1 at every
time. Neurons of both hemispheres are used together.
"""

import numpy as np

from . import config
from .over_time import split_in_halves
from .shared_state import side_difference
from .single_trials import MIN_SEPARATION

HALF_WIDTH = 0.1
CENTERS = np.arange(-0.7, 2.45, 0.1)
"""Centers of the windows, in s from delay onset. The Go cue comes at 1.7 s."""
SEPARATION_CENTER = 1.5


def is_large_enough(session):
    right = session.in_right_hemisphere
    correct = session.trials(config.CONTROL, correct_only=True)
    return (
        min((~right).sum(), right.sum()) >= config.MIN_NEURONS
        and session.per_side(session.trials(config.BOTH)) >= config.MIN_SILENCED_PER_SIDE
        and session.per_side(correct) >= config.MIN_CONTROL_CORRECT_PER_SIDE
    )


def side_means(values, trials, side):
    return [values[trials[side[trials] == v]].mean() for v in (0, 1)]


def scaled(projection, trials, middle_of, distance_of, side):
    """Projection of `trials` with a middle of 0 and half the distance between the sides as 1."""
    middle = np.mean(side_means(projection, middle_of, side))
    left, right = side_means(projection, distance_of, side)
    return (projection[trials] - middle) / ((right - left) / 2)


def signal_over_time(session):
    """Signal of control and of silenced trials (trials x times), or None if not readable.

    Control trials are read along the axis of the other half of the control trials. The axis for
    silenced trials, and the distance that scales them, come from all correct control trials.
    """
    if not is_large_enough(session):
        return None
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    correct = session.trials(config.CONTROL, correct_only=True)
    silenced = session.trials(config.BOTH)
    halves = split_in_halves(control, side, np.random.default_rng(0))

    signal = np.full((len(side), len(CENTERS)), np.nan)
    for column, center in enumerate(CENTERS):
        window = (center - HALF_WIDTH, center + HALF_WIDTH)
        rates = session.rates(window, session.neurons)
        variance = (rates[correct].std(0) + config.RATE_OFFSET) ** 2
        for half, other in (halves, halves[::-1]):
            training, tested = (np.intersect1d(trials, correct) for trials in (other, half))
            projection = rates @ (side_difference(rates, training, side) / variance)
            signal[half, column] = scaled(projection, half, tested, tested, side)
        projection = rates @ (side_difference(rates, correct, side) / variance)
        signal[silenced, column] = scaled(projection, silenced, silenced, correct, side)
    signal *= np.where(side == 1, 1, -1)[:, None]

    late = signal[correct, np.argmin(np.abs(CENTERS - SEPARATION_CENTER))]
    if 1 / late.std() < MIN_SEPARATION:
        return None
    return {"mouse": session.mouse, "control": signal[control], "silenced": signal[silenced]}


def average_over(signal, window):
    """Average of each trial over the window centers inside `window`, ends included."""
    inside = (CENTERS > window[0] - 1e-6) & (CENTERS < window[1] + 1e-6)
    return signal[:, inside].mean(1)
