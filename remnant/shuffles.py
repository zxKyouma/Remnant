"""Values expected without an effect, from shuffled data (P values of the paper).

Every test returns the observed value and an array of values from shuffled data.
"""

import numpy as np

from . import config, readout, single_trials

SHUFFLES = 1000
SEED = 5
LATE_SIGNAL = single_trials.CONTROL_AXIS + single_trials.LATE


def p_value(observed, shuffled):
    """One-sided P value. The observed value counts as one of the shuffles."""
    return float((1 + (shuffled >= observed).sum()) / (1 + len(shuffled)))


def silenced_signal(scores):
    """Signal of both hemispheres and instructed side of the silenced trials."""
    silenced = scores["light"] == config.BOTH
    return single_trials.scale(scores, LATE_SIGNAL)[:, silenced], (
        scores["instructed_right"][silenced]
    )


def recording_weight(scores):
    """Number of silenced trials times the squared separations of the two hemispheres."""
    separation = np.clip(single_trials.separation(scores, LATE_SIGNAL), 0, None)
    return np.prod(separation) ** 2 * (scores["light"] == config.BOTH).sum()


def shuffle_instructed_sides(recordings, rng, shuffles=SHUFFLES):
    """Returned signal as a share of control, with the sides of silenced trials exchanged.

    `recordings` are the scores of single_trials.load_scores.
    """
    weights = [recording_weight(scores) for scores in recordings]
    silenced = [silenced_signal(scores) for scores in recordings]
    control = 0
    for weight, scores in zip(weights, recordings):
        own = scores["light"] == config.CONTROL
        signal = single_trials.scale(scores, LATE_SIGNAL)[:, own]
        toward_instructed = signal * single_trials.toward_instructed(scores)[own]
        control += weight * toward_instructed.mean(1).sum()

    def returned(sides):
        total = 0
        for weight, (signal, _), side in zip(weights, silenced, sides):
            distance = signal[:, side == 1].mean(1) - signal[:, side == 0].mean(1)
            total += weight * distance.sum() / 2
        return total / control

    observed = returned([side for _, side in silenced])
    return observed, np.array(
        [returned([rng.permutation(side) for _, side in silenced]) for _ in range(shuffles)]
    )


def permutation_within_sides(side, rng):
    order = np.arange(len(side))
    for v in (0, 1):
        own = side == v
        order[own] = rng.permutation(np.flatnonzero(own))
    return order


def shuffle_right_hemisphere(recordings, rng, shuffles=SHUFFLES):
    """Covariance between hemispheres, with the right one taken from other silenced trials.

    Trials are exchanged only among those with the same instruction.
    """
    weights = np.array([recording_weight(scores) for scores in recordings])
    silenced = [silenced_signal(scores) for scores in recordings]

    def covariance(orders):
        values = [
            single_trials.shared_covariance(signal[0], signal[1][order], side)
            for (signal, side), order in zip(silenced, orders)
        ]
        return (weights * values).sum() / weights.sum()

    observed = covariance([slice(None)] * len(silenced))
    return observed, np.array(
        [
            covariance([permutation_within_sides(side, rng) for _, side in silenced])
            for _ in range(shuffles)
        ]
    )


def shuffle_performance_between_mice(predicted, actual, trials, orders):
    """Correlation across mice, with the actual performance handed to other mice."""
    observed = readout.weighted_correlation(predicted, actual, trials)
    return observed, np.array(
        [readout.weighted_correlation(predicted, actual[order], trials) for order in orders]
    )
