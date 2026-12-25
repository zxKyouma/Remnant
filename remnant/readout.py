"""Prediction of performance from the size of the returned signal (Figures 4C and 4D).

A readout fitted to control trials turns the signal into a probability of a correct choice. It is
then applied, unchanged, to the silenced trials of each mouse.
"""

import numpy as np
from scipy.special import ndtr

from . import config, resampling, shared_state

DIVISIONS = 8
NOISE = np.linspace(0.02, 4, 400)
"""Values tried for the noise of the readout, in units of half the control distance."""
MAX_RANDOM_FRACTION = 0.9
MIN_VARIANCE = 1e-3


def late_rates(session):
    """Rates late in the delay, divided by the standard deviation over correct control trials."""
    rates = session.rates(config.LATE_DELAY, session.neurons)
    control_correct = session.trials(config.CONTROL, correct_only=True)
    return rates / (rates[control_correct].std(0) + config.RATE_OFFSET)


def remove_trends_of_control(activity, control, side):
    """Linear and quadratic trends over the recording, fitted to control trials, taken from all."""
    order = np.arange(len(activity))
    time = (order - order[control].mean()) / order[control].std()
    design = np.c_[time, time**2, side == 0, side == 1].astype(float)
    weights = np.linalg.lstsq(design[control], activity[control], rcond=None)[0]
    return activity - design[:, :2] @ weights[:2]


def signal_and_choices(readings, trials, side, correct):
    """Mean signal, shared variance, covariance of signal and correct choice, fraction correct.

    `readings` holds the four readings of every trial. The signal is positive toward the
    instructed side and both sides have the same weight.
    """
    values = readings[:, trials]
    is_right = side[trials] == 1
    outcome = correct[trials].astype(float)

    mean = np.mean(values[:, is_right].mean(1) - values[:, ~is_right].mean(1)) / 2
    fraction_correct = (outcome[is_right].mean() + outcome[~is_right].mean()) / 2
    shared_variance = shared_state.agreement(readings, trials, side)[0]

    for own in (is_right, ~is_right):
        values[:, own] -= values[:, own].mean(1, keepdims=True)
        outcome[own] -= outcome[own].mean()
    toward_instructed = values * np.where(is_right, 1, -1)
    covariance = np.mean(toward_instructed @ outcome) / (len(trials) - 2)
    return np.array([mean, shared_variance, covariance, fraction_correct])


def read_with_divided_neurons(session, activity, divisions, rng, light_effect=None):
    """Four readings of every trial and their weight, for each random division of the neurons.

    The weight is the product of the separations of left and right control trials.
    """
    side = session.instructed_right
    control_correct = session.trials(config.CONTROL, correct_only=True)
    trial_sets = session.trials(config.CONTROL), session.trials(config.BOTH)
    folds = shared_state.assign_folds(trial_sets, side, rng)
    for _ in range(divisions):
        result = shared_state.four_readings(
            activity,
            side,
            session.in_right_hemisphere,
            control_correct,
            np.concatenate(trial_sets),
            folds,
            rng,
            light_effect,
        )
        if result is not None:
            yield np.array(result[0]), result[1]


def measure(session, seed=2):
    """Signal and choices of one recording on control and silenced trials, or None if too small."""
    if not session.is_large_enough():
        return None
    side = session.instructed_right
    trial_sets = session.trials(config.CONTROL), session.trials(config.BOTH)
    activity = remove_trends_of_control(late_rates(session), trial_sets[0], side)
    rng = np.random.default_rng(seed)
    values, separations = [], []
    for readings, separation in read_with_divided_neurons(session, activity, DIVISIONS, rng):
        values.append([signal_and_choices(readings, t, side, session.correct) for t in trial_sets])
        separations.append(separation)
    if not values:
        return None
    return {
        "mouse": session.mouse,
        "recording": session.name,
        "silenced_trials": len(trial_sets[1]),
        "weight": float(np.mean(separations)),
        "values": np.average(values, axis=0, weights=separations),
    }


def predict(mean, variance, noise, random_fraction):
    """Fraction correct, and covariance of signal and correct choice for a varying state."""
    spread = np.sqrt(variance + noise**2)
    density = np.exp(-((mean / spread) ** 2) / 2) / np.sqrt(2 * np.pi)
    fraction_correct = (1 - random_fraction) * ndtr(mean / spread) + random_fraction / 2
    return fraction_correct, (1 - random_fraction) * variance / spread * density


def fit_readout(mean, variance, covariance, fraction_correct):
    """Noise and fraction of random choices that reproduce the last two arguments."""
    variance = max(variance, MIN_VARIANCE)
    without_random = ndtr(mean / np.sqrt(variance + NOISE**2))
    random_fraction = np.zeros(len(NOISE))
    if mean > 0:
        excess_correct = (without_random - fraction_correct) / np.maximum(
            without_random - 0.5, 1e-6
        )
        random_fraction = np.clip(excess_correct, 0, MAX_RANDOM_FRACTION)
    miss = predict(mean, variance, NOISE, random_fraction)[1] - covariance
    miss[1:][without_random[1:] < fraction_correct] = np.nan

    crossings = np.flatnonzero(miss[:-1] * miss[1:] <= 0)
    if len(crossings) == 0:
        best = np.nanargmin(np.abs(miss))
        return NOISE[best], random_fraction[best]
    k = crossings[0]
    step = miss[k] / (miss[k] - miss[k + 1])
    return tuple(v[k] + step * (v[k + 1] - v[k]) for v in (NOISE, random_fraction))


class Recordings:
    """Values of all recordings, with weights from trial number and separation on control trials."""

    def __init__(self, measured):
        self.mice = np.array([m["mouse"] for m in measured])
        self.silenced_trials = np.array([m["silenced_trials"] for m in measured], float)
        self.weights = np.array([m["weight"] for m in measured]) * self.silenced_trials
        self.values = np.array([m["values"] for m in measured])

    def pool(self, recordings, repeats=1):
        """Weighted average of the values: control and silenced (rows) by four values."""
        weights = self.weights[recordings] * repeats
        return np.tensordot(weights, self.values[recordings], 1) / weights.sum()

    def of_each_mouse(self):
        return [np.flatnonzero(self.mice == mouse) for mouse in np.unique(self.mice)]


def predicted_correct(pooled, readout):
    """Fraction correct that the readout predicts for the pooled silenced trials."""
    mean, variance = pooled[1, :2]
    return predict(mean, max(variance, MIN_VARIANCE), *readout)[0]


def performance_of_mice(recordings, mice):
    """Performance of each mouse. `mice` lists the recordings of each mouse, as made or redrawn."""
    readout = fit_readout(*recordings.pool(np.concatenate(mice))[0])
    pooled = [recordings.pool(own) for own in mice]
    return {
        "silenced trials": np.array([recordings.silenced_trials[own].sum() for own in mice]),
        "predicted": np.array([predicted_correct(p, readout) for p in pooled]),
        "actual": np.array([p[1, 3] for p in pooled]),
        "control": np.array([p[0, 3] for p in pooled]),
    }


def standard_error(recordings, own):
    """Binomial standard error of the weighted fraction correct of one mouse."""
    weights = recordings.weights[own]
    fraction = recordings.pool(own)[1, 3]
    variance = fraction * (1 - fraction) / recordings.silenced_trials[own]
    return np.sqrt((weights**2 * variance).sum()) / weights.sum()


def weighted_correlation(x, y, weights):
    x = x - np.average(x, weights=weights)
    y = y - np.average(y, weights=weights)
    return (weights * x * y).sum() / np.sqrt((weights * x**2).sum() * (weights * y**2).sum())


def weighted_slope(x, y, weights):
    """Slope of a weighted linear regression of y on x."""
    x = x - np.average(x, weights=weights)
    return (weights * x * y).sum() / (weights * x**2).sum()


def without_linear_effect(y, x, weights):
    """What is left of y after a weighted linear regression on x."""
    centered = x - np.average(x, weights=weights)
    return y - np.average(y, weights=weights) - weighted_slope(x, y, weights) * centered


def beyond_control(mice):
    """Predicted and actual performance after performance on control trials was taken out."""
    return [
        without_linear_effect(mice[name], mice["control"], mice["silenced trials"])
        for name in ("predicted", "actual")
    ]


def correlations(mice):
    """Correlation of predicted and actual performance, as it is and beyond control performance."""
    weights = mice["silenced trials"]
    return [
        weighted_correlation(mice["predicted"], mice["actual"], weights),
        weighted_correlation(*beyond_control(mice), weights),
    ]


def redrawn_mice(mice, draws, seed=0):
    """Yields the recordings of each drawn mouse, a mouse drawn twice being listed twice.

    The draws are those of resampling.bootstrap_weights with the same seed.
    """
    rng = np.random.default_rng(seed)
    recordings = [np.flatnonzero(mice == mouse) for mouse in np.unique(mice)]
    for _ in range(draws):
        drawn = rng.integers(0, len(recordings), len(recordings))
        yield [
            recordings[mouse][rng.integers(0, len(recordings[mouse]), len(recordings[mouse]))]
            for mouse in drawn
        ]


def correlation_draws(recordings, draws=config.BOOTSTRAPS):
    """Both correlations (columns) as recorded (row 0) and in each bootstrap draw."""
    samples = [recordings.of_each_mouse(), *redrawn_mice(recordings.mice, draws)]
    return np.array([correlations(performance_of_mice(recordings, mice)) for mice in samples])


def average_performance(recordings, draws=2000):
    """Percent correct over all mice, one value for each bootstrap draw."""
    everything = np.arange(len(recordings.mice))
    rows = []
    for repeats in resampling.bootstrap_weights(recordings.mice, draws):
        pooled = recordings.pool(everything, repeats)
        predicted = predicted_correct(pooled, fit_readout(*pooled[0]))
        rows.append([pooled[0, 3], pooled[1, 3], predicted])
    control, actual, predicted = 100 * np.array(rows).T
    return {
        "percent correct, control": control,
        "percent correct, silenced": actual,
        "percent correct, predicted": predicted,
        "actual minus predicted": actual - predicted,
    }
