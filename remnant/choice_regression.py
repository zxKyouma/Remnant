"""Influence of the previous lick on the current one (Figure 5, Notes S3 and S5).

Licks and instructed sides are +1 for right and -1 for left. A regression weight times 100 is
therefore the difference in the probability of licking right, in percentage points, between a right
and a left value of the regressor.
"""

from dataclasses import replace

import numpy as np
from scipy.special import expit, ndtr, ndtri

from . import config

INSTRUCTED_SIDE, PREVIOUS_LICK, TWO_BACK, THREE_BACK, FOUR_TO_EIGHT_BACK, LATER_LICKS = range(6)

SKIPPED_FIRST = 8
SKIPPED_LAST = 6
MIN_TRIALS = 12
RIDGE = 1e-6
INTERCEPT_RIDGE = 0.1
NEWTON_STEPS = 12

CONTROL_AND_SILENCED = ((config.CONTROL,), (config.BOTH,))


def straight_line(position):
    return position[:, None]


def slow_waves(position):
    """Eight cosines over the recording, the slowest with half a period."""
    return np.cos(np.pi * np.arange(1, 9) * (position[:, None] + 0.5))


def usable_trials(recording):
    """Included trials with a previous lick, eight earlier trials and six later ones."""
    trials = np.arange(SKIPPED_FIRST, len(recording.lick) - SKIPPED_LAST)
    keep = recording.included[trials] & (recording.previous_lick[trials] != 0)
    return trials[keep]


def all_trials_with_previous_lick(recording):
    return np.flatnonzero(recording.included & (recording.previous_lick != 0))


def regressors(recording, trials, trend=straight_line, later_licks=None):
    """Trials x regressors, in the order of the constants above and with the trend at the end.

    `trend` takes the position in the recording, from -0.5 to 0.5. Trials without an answer count
    as 0 in the averages of earlier and later licks. `later_licks` takes a recording and returns
    one value per trial, to be used in place of the lick in the average of later licks.
    """
    lick = recording.lick.astype(float)
    later = lick if later_licks is None else later_licks(recording)
    position = (trials - len(lick) / 2) / len(lick)
    return np.column_stack(
        [
            recording.instructed[trials],
            lick[trials - 1],
            lick[trials - 2],
            lick[trials - 3],
            np.mean([lick[trials - back] for back in range(4, 9)], axis=0),
            np.mean([later[trials + ahead] for ahead in range(2, 7)], axis=0),
            trend(position),
        ]
    )


def regression_sums(
    recordings,
    conditions=CONTROL_AND_SILENCED,
    among=None,
    trend=straight_line,
    later_licks=None,
):
    """Sums of products of each recording around its own mean, which can be added up.

    A condition is a tuple of types of light, each with its own mean. `among` takes a recording and
    returns a mask over its trials. Returns regressors with regressors (recordings x conditions x
    regressors x regressors) and regressors with the lick (recordings x conditions x regressors).
    """
    size = 6 + trend(np.zeros(1)).shape[1]
    products = np.zeros((len(recordings), len(conditions), size, size))
    with_lick = np.zeros((len(recordings), len(conditions), size))
    for i, recording in enumerate(recordings):
        trials = usable_trials(recording)
        if among is not None:
            trials = trials[among(recording)[trials]]
        table = regressors(recording, trials, trend, later_licks)
        lick = recording.lick[trials].astype(float)
        for j, lights in enumerate(conditions):
            for light in lights:
                own = recording.light[trials] == light
                if own.sum() < MIN_TRIALS:
                    continue
                x = table[own] - table[own].mean(0)
                y = lick[own] - lick[own].mean()
                products[i, j] += x.T @ x
                with_lick[i, j] += x.T @ y
    return products, with_lick


def regression_weights(sums, draws):
    """Weights in percentage points, draws x conditions x regressors."""
    products = np.einsum("dr,rcjk->dcjk", draws, sums[0])
    with_lick = np.einsum("dr,rcj->dcj", draws, sums[1])
    ridge = RIDGE * np.eye(products.shape[-1])
    return 100 * np.linalg.solve(products + ridge, with_lick[..., None])[..., 0]


def increase(weights):
    """Weight of the previous lick in the last condition minus that in the first."""
    return weights[:, -1, PREVIOUS_LICK] - weights[:, 0, PREVIOUS_LICK]


def weight_of_later_licks(weights):
    return weights[:, :, LATER_LICKS].mean(1)


def shuffled_increases(recordings, shuffles, rng):
    """Increase in the weight after exchanging control and silenced trials within recordings."""
    everything = np.ones((1, len(recordings)))
    increases = []
    for _ in range(shuffles):
        shuffled = [_shuffle_light(recording, rng) for recording in recordings]
        weights = regression_weights(regression_sums(shuffled), everything)
        increases.append(increase(weights)[0])
    return np.array(increases)


def _shuffle_light(recording, rng):
    trials = np.flatnonzero(np.isin(recording.light, (config.CONTROL, config.BOTH)))
    light = recording.light.copy()
    light[trials] = light[rng.permutation(trials)]
    return replace(recording, light=light)


def log_odds_weights(recordings, light, draws):
    """Weights of a logistic regression of the licks with one type of light, draws x regressors.

    Each recording has its own intercept, which is pulled weakly toward zero so that recordings
    with licks to one side only stay finite.
    """
    tables, right, recording_of_trial = [], [], []
    for i, recording in enumerate(recordings):
        trials = usable_trials(recording)
        trials = trials[recording.light[trials] == light]
        if len(trials) >= MIN_TRIALS:
            tables.append(regressors(recording, trials))
            right.append(recording.lick[trials] > 0)
            recording_of_trial.append(np.full(len(trials), i))
    data = np.concatenate(tables), np.concatenate(right), np.concatenate(recording_of_trial)
    return np.array([_logistic_regression(*data, draw) for draw in draws])


def _logistic_regression(x, right, recording, draw):
    drawn = draw[recording] > 0
    x, right, recording = x[drawn], right[drawn], recording[drawn]
    names, recording = np.unique(recording, return_inverse=True)
    copies = draw[names]
    slopes, intercepts = np.zeros(x.shape[1]), np.zeros(len(names))

    def per_recording(values):
        return np.bincount(recording, values * copies[recording], len(names))

    for _ in range(NEWTON_STEPS):
        probability = expit(x @ slopes + intercepts[recording])
        information = probability * (1 - probability)
        residual = right - probability
        own_information = per_recording(information) + INTERCEPT_RIDGE * copies
        own_residual = per_recording(residual) - INTERCEPT_RIDGE * copies * intercepts
        cross = np.column_stack([per_recording(information * column) for column in x.T])
        scaled = cross / own_information[:, None]
        weighted = x * copies[recording][:, None]
        curvature = (weighted * information[:, None]).T @ x - scaled.T @ cross
        step = np.linalg.solve(curvature, weighted.T @ residual - scaled.T @ own_residual)
        slopes = slopes + step
        intercepts = intercepts + (own_residual - cross @ step) / own_information
    return slopes


def counts_by_previous_lick(recordings, trials_of=usable_trials):
    """Correct and all trials: recordings x 2 x control/silenced x right/left x other/same side.

    "Same" means that the previous lick was to the instructed side.
    """
    counts = np.zeros((len(recordings), 2, 2, 2, 2))
    for i, recording in enumerate(recordings):
        trials = trials_of(recording)
        instructed = recording.instructed[trials]
        same = recording.previous_lick[trials] == instructed
        for j, light in enumerate((config.CONTROL, config.BOTH)):
            for k, side in enumerate((1, -1)):
                for m in (0, 1):
                    own = trials[
                        (recording.light[trials] == light) & (instructed == side) & (same == m)
                    ]
                    counts[i, :, j, k, m] = recording.correct[own].sum(), len(own)
    return counts


def correct_by_previous_lick(counts, draws):
    """Share of correct trials, draws x control/silenced x other/same, sides weighted equally."""
    correct, trials = np.moveaxis(np.einsum("dr,rnjkm->dnjkm", draws, counts), 1, 0)
    return (correct / trials).mean(2)


def gap_from_unchanged_pull(shares):
    """Gap between same and other side expected on silenced trials if only performance changed.

    The pull is a constant shift of a normally distributed decision variable. It is read from
    control trials and applied around the average performance on silenced trials. `shares` comes
    from `correct_by_previous_lick`.
    """
    z = ndtri(np.clip(shares, 0.5, 0.995))
    pull = (z[:, 0, 1] - z[:, 0, 0]) / 2
    silenced = z[:, 1].mean(1)
    return ndtr(silenced + pull) - ndtr(silenced - pull)
