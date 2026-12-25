"""Order of the instructed sides, in which one side rarely comes more than twice (Note S7)."""

import numpy as np


def after_two_same_sides(instructed):
    """Trials on which the order gave the side away: the two trials before had the same side."""
    mask = np.zeros(len(instructed), bool)
    mask[2:] = instructed[1:-1] == instructed[:-2]
    return mask


def after_two_different_sides(instructed):
    """Trials on which the order gave no clue."""
    mask = ~after_two_same_sides(instructed)
    mask[:2] = False
    return mask


def share_of_repeats(instructed):
    """Share of trials with the same side as the trial before."""
    return np.mean(instructed[1:] == instructed[:-1])


def run_lengths(instructed):
    """Numbers of successive trials with the same side."""
    changes = np.flatnonzero(instructed[1:] != instructed[:-1]) + 1
    return np.diff(np.r_[0, changes, len(instructed)])
