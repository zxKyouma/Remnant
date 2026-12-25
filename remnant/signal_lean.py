"""Lean of the ALM signal toward the side of the previous lick (Figure 5F).

The signal of each trial is averaged over the two hemispheres. It is positive toward right and 1 is
the control average, so the weight of the instructed side is close to 1 on control trials and the
lean, which is the weight of the previous lick, is a share of the control difference.
"""

from dataclasses import dataclass

import numpy as np

from . import config, single_trials

LATE = single_trials.CONTROL_AXIS + single_trials.LATE
BEFORE = single_trials.CONTROL_AXIS + "before the light"

INSTRUCTED_SIDE, PREVIOUS_LICK, LATER_LICKS, TREND = range(4)
CONTROL, SILENCED = 0, 1

LARGEST_SIGNAL = 4
MIN_SILENCED = 10
RIDGE = 1e-9


@dataclass(frozen=True)
class SignalTrials:
    """Control and silenced trials of one recording that have a previous lick and later trials.

    `regressors` is trials x (instructed side, previous lick, mean of the licks two to six trials
    ahead, position in the recording).
    """

    mouse: str
    silenced: np.ndarray
    regressors: np.ndarray
    before: np.ndarray
    late: np.ndarray
    lick: np.ndarray


def signal_trials(recording, scores):
    """Joins choices and signals, or None if the sides are poorly separated or trials are few."""
    if single_trials.separation(scores, LATE).min() < single_trials.MIN_SEPARATION:
        return None
    unit = single_trials.half_distance_and_spread(scores, LATE)[0][:, None]
    late = (single_trials.center(scores[LATE], scores) / unit).mean(0)
    before = (single_trials.center(scores[BEFORE], scores) / unit).mean(0)

    trials = scores["trial"]
    count = len(recording.lick)
    keep = (trials < count - 7) & (recording.previous_lick[trials] != 0)
    trials = trials[keep]
    silenced = recording.light[trials] == config.BOTH
    if silenced.sum() < MIN_SILENCED:
        return None
    regressors = np.column_stack(
        [
            recording.instructed[trials],
            recording.previous_lick[trials],
            np.mean([recording.lick[trials + ahead] for ahead in range(2, 7)], axis=0),
            (trials - count / 2) / count,
        ]
    )
    return SignalTrials(
        mouse=recording.mouse,
        silenced=silenced,
        regressors=regressors,
        before=np.clip(before[keep], -LARGEST_SIGNAL, LARGEST_SIGNAL),
        late=np.clip(late[keep], -LARGEST_SIGNAL, LARGEST_SIGNAL),
        lick=recording.lick[trials].astype(float),
    )


def regression_sums(regressors, outcome, silenced):
    """Sums of products around the mean, for control and for silenced trials."""
    products, with_outcome = [], []
    for own in (~silenced, silenced):
        x = regressors[own] - regressors[own].mean(0)
        y = outcome[own] - outcome[own].mean()
        products.append(x.T @ x)
        with_outcome.append(x.T @ y)
    return np.array(products), np.array(with_outcome)


def weights(sums, draws):
    """Regression pooled over recordings, control/silenced x draws x regressors.

    `sums` has one result of `regression_sums` for each recording.
    """
    products = np.einsum("dr,rcjk->cdjk", draws, np.array([s[0] for s in sums]))
    with_outcome = np.einsum("dr,rcj->cdj", draws, np.array([s[1] for s in sums]))
    ridge = RIDGE * np.eye(products.shape[-1])
    return np.linalg.solve(products + ridge, with_outcome[..., None])[..., 0]


def lean(recordings, window, draws):
    """Weights of the regression of the signal "before" or "late"."""
    sums = [regression_sums(r.regressors, getattr(r, window), r.silenced) for r in recordings]
    return weights(sums, draws)


def shift(result):
    """Lean on silenced trials minus lean on control trials."""
    return result[SILENCED, :, PREVIOUS_LICK] - result[CONTROL, :, PREVIOUS_LICK]


def shift_beyond_weakening(result):
    """Lean on silenced trials beyond a control lean that shrinks together with the signal."""
    kept = result[SILENCED, :, INSTRUCTED_SIDE] / result[CONTROL, :, INSTRUCTED_SIDE]
    return result[SILENCED, :, PREVIOUS_LICK] - result[CONTROL, :, PREVIOUS_LICK] * kept


def shuffled_shifts(recordings, window, shuffles, rng):
    """Shifts after exchanging control and silenced trials within recordings."""
    everything = np.ones((1, len(recordings)))
    shifts = []
    for _ in range(shuffles):
        sums = [
            regression_sums(r.regressors, getattr(r, window), rng.permutation(r.silenced))
            for r in recordings
        ]
        shifts.append(shift(weights(sums, everything))[0])
    return np.array(shifts)


def weights_on_lick(recordings, draws, with_signal):
    """Regression of the licks in percentage points, with or without the late ALM signal."""
    sums = []
    for r in recordings:
        regressors = np.column_stack([r.regressors, r.late]) if with_signal else r.regressors
        sums.append(regression_sums(regressors, r.lick, r.silenced))
    return 100 * weights(sums, draws)
