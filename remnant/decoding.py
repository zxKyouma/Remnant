"""Decoder of the instructed side trained at one time in the trial and tested at another."""

import numpy as np
from scipy.stats import rankdata

from . import config
from .over_time import binned_rates, split_in_halves
from .shared_state import side_difference

BIN_WIDTH = 0.1
WINDOW = (-1.6, 2.5)
SPREAD_OFFSET = 2.0

TRAINED_EARLY = (-0.5, 0.0)
TESTED_IN_LIGHT = (0.1, 0.7)


def roc_area(values, is_right):
    """Area under the ROC curve for each column of `values` (trials x ...). Chance is 0.5."""
    right, left = is_right.sum(), (~is_right).sum()
    rank_sum = rankdata(values, axis=0)[is_right].sum(0)
    return (rank_sum - right * (right + 1) / 2) / (right * left)


def decode_over_time(session, seed=0):
    """ROC area on control and silenced trials x time trained x time tested, or None if too small.

    The decoder is trained on correct trials of one half of the control trials, tested on the
    other half and on all silenced trials, and averaged over the exchange of the halves.
    """
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    correct = session.trials(config.CONTROL, correct_only=True)
    silenced = session.trials(config.BOTH)
    in_right = session.in_right_hemisphere
    if (
        min((~in_right).sum(), in_right.sum()) < config.MIN_NEURONS
        or session.per_side(silenced) < config.MIN_SILENCED_PER_SIDE
        or session.per_side(correct) < config.MIN_CONTROL_CORRECT_PER_SIDE
    ):
        return None

    rates, time = binned_rates(session, session.neurons, WINDOW, BIN_WIDTH)
    halves = split_in_halves(control, side, np.random.default_rng(seed))
    area = np.zeros((2, len(time), len(time)))
    for half, other in (halves, halves[::-1]):
        train = np.intersect1d(half, correct)
        spread = rates[train].std(0) + SPREAD_OFFSET
        weights = side_difference(rates, train, side) / spread**2
        for i, tested in enumerate((other, silenced)):
            projection = np.einsum("nct,cs->nst", rates[tested], weights, optimize=True)
            area[i] += roc_area(projection, side[tested] == 1) / 2
    return {
        "mouse": session.mouse,
        "silenced_trials": len(silenced),
        "time": time,
        "area": area,
    }
