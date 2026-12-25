"""Correlation of the two hemispheres over all trials, as recorded and without neuronal noise.

This follows the measure of Chen et al. (2021). The signals include the difference between left and
right trials, unlike those of `shared_state`.
"""

import numpy as np
from scipy.stats import spearmanr

from . import config
from .shared_state import FOLDS, assign_folds, side_difference

WHOLE_DELAY = (0.0, 1.7)
DIVISIONS = 8
SEED = 7
MAX_WEIGHT = 60
"""Recordings count by their number of silenced trials, up to this number."""


def _projections(late, delay, neurons, halves, control_correct, scored, folds, side):
    """Late activity of two halves of one hemisphere (rows) along the axis of the whole delay."""
    projections = np.zeros((2, len(side)))
    for fold in range(FOLDS):
        train = control_correct[folds[control_correct] != fold]
        axis = side_difference(delay, train, side)
        axis = axis / np.linalg.norm(axis[neurons])
        test = scored[folds[scored] == fold]
        for row, half in enumerate(halves):
            projections[row, test] = late[np.ix_(test, half)] @ axis[half]
    return projections


def _correlation_and_covariances(left, right):
    """Rank correlation between hemispheres, covariance between them and within each of them."""
    left, right = (halves - halves.mean(1, keepdims=True) for halves in (left, right))
    freedom = left.shape[1] - 1
    return np.array(
        [
            spearmanr(left.mean(0), right.mean(0)).statistic,
            left.mean(0) @ right.mean(0) / freedom,
            left[0] @ left[1] / freedom,
            right[0] @ right[1] / freedom,
        ]
    )


def measure(session):
    """Correlation and covariances for control and silenced trials (rows), or None if too small."""
    if not session.is_large_enough():
        return None
    rng = np.random.default_rng(SEED)
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    control_correct = session.trials(config.CONTROL, correct_only=True)
    silenced = session.trials(config.BOTH)
    late = session.rates(config.LATE_DELAY, session.neurons)
    delay = session.rates(WHOLE_DELAY, session.neurons)
    folds = assign_folds((control, silenced), side, rng)
    scored = np.r_[control, silenced]

    values = np.zeros((2, 4))
    for _ in range(DIVISIONS):
        hemispheres = []
        for hemisphere in (0, 1):
            neurons = np.flatnonzero(session.in_right_hemisphere == hemisphere)
            shuffled = rng.permutation(neurons)
            halves = (shuffled[::2], shuffled[1::2])
            signal = _projections(
                late, delay, neurons, halves, control_correct, scored, folds, side
            )
            hemispheres.append(signal / signal.sum(0)[control].std())
        for row, trials in enumerate((control, silenced)):
            left, right = (signal[:, trials] for signal in hemispheres)
            values[row] += _correlation_and_covariances(left, right) / DIVISIONS
    return {
        "mouse": session.mouse,
        "weight": min(len(silenced), MAX_WEIGHT),
        "values": values,
    }


def pool(measured, draws):
    """Correlations of all recordings, one value for each row of `draws`.

    The rank correlation is averaged over recordings. For the correlation without noise, the
    covariances are added up first, because their ratio is unstable in single recordings.
    """
    values = np.array([m["values"] for m in measured])
    weights = draws * np.array([m["weight"] for m in measured], float)
    results = {}
    for row, trials in enumerate(("control", "silenced")):
        rank = draws @ values[:, row, 0] / draws.sum(1)
        between, left, right = (weights @ values[:, row, 1:]).T
        results[f"rank correlation, {trials}"] = rank
        results[f"without noise, {trials}"] = between / np.sqrt(np.maximum(left * right, 1e-12))
    for name in ("rank correlation", "without noise"):
        results[f"{name}, change"] = results[f"{name}, silenced"] - results[f"{name}, control"]
    return results
