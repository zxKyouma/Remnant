"""Strength of the state in successive windows, from the signals of the two hemispheres."""

import numpy as np

from . import config, single_trials

WINDOWS = ("0.2-0.5", "0.5-0.7", "0.7-0.9")
CENTERS = (0.35, 0.6, 0.8)
"""Middle of each window, in s after the end of the light."""
DRAWS = 3000


def moments(scores, window):
    """Mean signal toward the instructed side in the left and in the right hemisphere, and their
    covariance among trials with the same instruction, for control and silenced trials (rows)."""
    signal = single_trials.scale(scores, single_trials.CONTROL_AXIS + window)
    sign = single_trials.toward_instructed(scores)
    rows = []
    for light in (config.CONTROL, config.BOTH):
        own = scores["light"] == light
        left, right = signal[:, own]
        covariance = single_trials.shared_covariance(left, right, scores["instructed_right"][own])
        rows.append([(left * sign[own]).mean(), (right * sign[own]).mean(), covariance])
    return np.array(rows)


def recording_weight(scores):
    """Number of silenced trials times the product of the squared separations late in the delay."""
    late = single_trials.CONTROL_AXIS + single_trials.LATE
    separation = np.clip(single_trials.separation(scores, late), 0, None)
    return (scores["light"] == config.BOTH).sum() * np.prod(separation) ** 2


def strength(moments_of_recordings, weights, draws):
    """Strength on silenced trials as a share of control, one value for each row of `draws`."""
    total = draws * weights
    pooled = np.einsum("dr,rcm->dcm", total, moments_of_recordings)
    left, right, covariance = np.moveaxis(pooled / total.sum(1)[:, None, None], 2, 0)
    squared = np.maximum(left * right + covariance, 0)
    return np.sqrt(squared[:, 1] / squared[:, 0])
