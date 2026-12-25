"""Firing rates in time bins and random halves of the trials, used by the analyses over time."""

import numpy as np

from . import config

TRIAL_WINDOW = (-1.6, 1.7)


def binned_rates(session, neurons, window, width):
    """Rates in spikes/s, trials x neurons x bins, and the centers of the bins in s."""
    size = round(width / config.BIN)
    start, stop = (round((edge - config.FIRST_BIN) / config.BIN) for edge in window)
    counts = session.counts[:, neurons, start:stop]
    counts = counts.reshape(*counts.shape[:2], -1, size).sum(3)
    centers = window[0] + width * (np.arange(counts.shape[2]) + 0.5)
    return counts / width, centers


def within(time, window):
    return (time > window[0]) & (time < window[1])


def split_in_halves(trials, side, rng):
    """Two random halves of the trials, each with half of the left and half of the right trials."""
    chosen = [rng.permutation(trials[side[trials] == v])[::2] for v in (0, 1)]
    first = np.sort(np.concatenate(chosen))
    return first, np.setdiff1d(trials, first)
