"""Percent correct against the size of the signal on the same trials (Figures 4A and 4B)."""

import numpy as np

from . import single_trials

FIFTHS = 5
LATE_SIGNAL = single_trials.CONTROL_AXIS + single_trials.LATE


def signal_toward_instructed(scores):
    """Signal of every trial, averaged over hemispheres and positive toward the instructed side."""
    signal = single_trials.scale(scores, LATE_SIGNAL).mean(0)
    return signal * single_trials.toward_instructed(scores)


def fifth_of_each_trial(signal, side):
    """0 for the fifth of trials with the lowest signal to 4 for the highest, within each side."""
    fifth = np.zeros(len(signal), int)
    for v in (0, 1):
        own = np.flatnonzero(side == v)
        rank = np.argsort(np.argsort(signal[own]))
        fifth[own] = np.floor((rank + 0.5) / len(own) * FIFTHS)
    return fifth


def counts(scores, light):
    """Correct and all trials (rows) in each fifth of the trials with one kind of light."""
    own = scores["light"] == light
    correct = scores["correct"][own]
    fifth = fifth_of_each_trial(
        signal_toward_instructed(scores)[own], scores["instructed_right"][own]
    )
    return np.array([np.bincount(fifth, w, FIFTHS) for w in (correct, np.ones(len(fifth)))])


def percent(counts_of_recordings, weights):
    """Percent correct in each fifth, for each row of `weights` over recordings."""
    correct, trials = np.moveaxis(np.tensordot(weights, counts_of_recordings, 1), 1, 0)
    return 100 * correct / trials
