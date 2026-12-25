"""Log likelihood differences added up over recordings, with intervals and simulated values.

Differences are always a full-state model minus the graded model, so that negative values favor
the graded model.
"""

import numpy as np

from .resampling import summary

INTERVAL_DRAWS = 3000


def random_totals(simulated, draws, rng):
    """Totals over recordings, taking one random simulation of each recording in every draw.

    `simulated` is recordings x simulations x models. Returns draws x models.
    """
    recordings, simulations = simulated.shape[:2]
    chosen = rng.integers(0, simulations, (draws, recordings))
    return simulated[np.arange(recordings), chosen].sum(1)


def summary_of_totals(totals, value=None):
    """Mean of the totals, or the given value, with the interval that holds 95% of them."""
    return summary(np.r_[totals.mean() if value is None else value, totals])


def mice_favoring_graded(differences, mice):
    """Number of mice whose summed difference is negative, and number of all mice."""
    names = np.unique(mice)
    totals = [differences[mice == mouse].sum() for mouse in names]
    return [int(np.sum(np.array(totals) < 0)), len(names)]


def p_value(value, totals):
    """One-sided probability of a value this low among simulated ones."""
    return float((1 + np.sum(totals <= value)) / (1 + len(totals)))
