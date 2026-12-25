"""The correlation of Figure 4C in a second version of the analysis, written separately (Note S2).

It follows the same description but not the same code. The main differences are: hemispheres are
separated by the sign of the effect of the light, silenced trials are read with the average axis of
the five folds, trends are removed around their mean, and the readout is fitted on a grid of noise
values. Recordings are weighted by silenced trials times separation, as in readout.py.
"""

import numpy as np
from scipy.stats import norm

from . import config
from .readout import redrawn_mice, weighted_correlation
from .shared_state import FOLDS

LEFT, RIGHT = -1, 1
SIDES = (LEFT, RIGHT)
NOISE = np.geomspace(0.05, 20, 2000)

EARLY = (config.LIGHT_END + 0.2, config.LIGHT_END + 0.5)
SEED = 1


def first_right_neuron(session):
    """Neurons are listed left first. Light on one side lowers the rates of that side."""
    counts = session.counts[:, :, 210:260].sum(2)
    left_silenced = counts[session.light == config.LEFT].mean(0) / 0.5
    right_silenced = counts[session.light == config.RIGHT].mean(0) / 0.5
    leftness = (right_silenced - left_silenced) / (right_silenced + left_silenced + 1)
    before = np.r_[0, np.cumsum(leftness)]
    return int(np.argmax(2 * before - before[-1]))


class Recording:
    """Rates and labels of the control and silenced trials that enter this analysis."""

    def __init__(self, session, window):
        session.first_right_neuron = first_right_neuron(session)
        self.large_enough = session.is_large_enough()
        self.mouse = session.mouse
        self.trials = np.flatnonzero(
            session.answered
            & session.standard_delay
            & np.isin(session.light, (config.CONTROL, config.BOTH))
        )
        self.rates = session.rates(window, session.neurons)[self.trials]
        self.instructed = np.where(session.instructed_right[self.trials] == 1, RIGHT, LEFT)
        self.correct = session.correct[self.trials]
        self.silenced = session.light[self.trials] == config.BOTH
        self.right_neurons = np.flatnonzero(session.in_right_hemisphere)
        self.left_neurons = np.flatnonzero(~session.in_right_hemisphere)

    def without(self, dropped):
        """The same recording without some of its trials (a mask)."""
        part = object.__new__(Recording)
        part.__dict__.update(self.__dict__)
        for name in ("trials", "rates", "instructed", "correct", "silenced"):
            setattr(part, name, getattr(self, name)[~dropped])
        return part


def normalized_activity(recording):
    """Rates in units of their spread on correct control trials, without slow trends."""
    control = ~recording.silenced
    spread = recording.rates[control & recording.correct].std(0, ddof=1)
    activity = recording.rates / (spread + config.RATE_OFFSET)

    time = recording.trials.astype(float)
    time = (time - time[control].mean()) / time[control].std()
    trend = np.column_stack([time, time**2])
    trend -= trend[control].mean(0)
    design = np.column_stack([np.ones(len(time)), recording.instructed, trend])
    weights = np.linalg.lstsq(design[control], activity[control], rcond=None)[0]
    return activity - trend @ weights[2:]


def assign_folds(recording, rng):
    """Folds of control trials, balanced over side and outcome. Silenced trials get -1."""
    folds = np.full(len(recording.trials), -1)
    for side in SIDES:
        for correct in (True, False):
            own = np.flatnonzero(
                ~recording.silenced
                & (recording.instructed == side)
                & (recording.correct == correct)
            )
            folds[rng.permutation(own)] = np.arange(len(own)) % FOLDS
    return folds


def axis(activity, instructed):
    """Right minus left, without the mean over neurons and the average activity."""
    difference = activity[instructed == RIGHT].mean(0) - activity[instructed == LEFT].mean(0)
    unwanted = np.column_stack([np.ones(activity.shape[1]), activity.mean(0)])
    basis = np.linalg.qr(unwanted)[0]
    return difference - basis @ (basis.T @ difference)


def read_trials(activity, recording, folds):
    """Control trials are read with the axis of the other folds, silenced ones with the average."""
    learned_from = ~recording.silenced & recording.correct
    signal = np.full(len(folds), np.nan)
    axes = []
    for fold in range(FOLDS):
        train = learned_from & (folds != fold)
        axes.append(axis(activity[train], recording.instructed[train]))
        signal[folds == fold] = activity[folds == fold] @ axes[-1]
    signal[recording.silenced] = activity[recording.silenced] @ np.mean(axes, 0)
    return signal


def half_distance_and_separation(signal, recording):
    values = [
        signal[~recording.silenced & recording.correct & (recording.instructed == side)]
        for side in SIDES
    ]
    distance = (values[1].mean() - values[0].mean()) / 2
    return distance, distance / np.sqrt(np.mean([v.var(ddof=1) for v in values]))


def covariance_within_sides(first, second, sides):
    return np.mean([np.cov(first[own], second[own], ddof=1)[0, 1] for own in sides])


def signal_and_choices(readings, recording, silenced):
    """Mean signal, shared variance, fraction correct, and covariance of signal and outcome."""
    correct = recording.correct.astype(float)
    sides = [
        np.flatnonzero((recording.silenced == silenced) & (recording.instructed == side))
        for side in SIDES
    ]
    toward_instructed = [reading * recording.instructed for reading in readings]
    left, right = toward_instructed[:2], toward_instructed[2:]
    return [
        np.mean([[reading[own].mean() for own in sides] for reading in toward_instructed]),
        np.mean([covariance_within_sides(a, b, sides) for a in left for b in right]),
        np.mean([correct[own].mean() for own in sides]),
        np.mean([covariance_within_sides(r, correct, sides) for r in toward_instructed]),
    ]


def measure(recording, divisions, rng):
    """Values on control and silenced trials (rows), averaged over divisions of the neurons."""
    activity = normalized_activity(recording)
    values, separations = [], []
    for _ in range(divisions):
        folds = assign_folds(recording, rng)
        halves = []
        for neurons in (recording.left_neurons, recording.right_neurons):
            shuffled = rng.permutation(neurons)
            middle = len(shuffled) // 2
            halves += [np.sort(shuffled[:middle]), np.sort(shuffled[middle:])]
        readings, product = [], 1.0
        for neurons in halves:
            signal = read_trials(activity[:, neurons], recording, folds)
            distance, separation = half_distance_and_separation(signal, recording)
            readings.append(signal / distance)
            product *= separation
        values.append([signal_and_choices(readings, recording, s) for s in (False, True)])
        separations.append(product)
    separations = np.array(separations)
    return {
        "mouse": recording.mouse,
        "silenced_trials": int(recording.silenced.sum()),
        "weight": separations.mean(),
        "values": np.tensordot(separations, np.array(values), 1) / separations.sum(),
    }


def predict(mean, variance, noise, random_fraction):
    spread = np.sqrt(np.maximum(variance, 0) + noise**2)
    return random_fraction / 2 + (1 - random_fraction) * norm.cdf(mean / spread)


def fit_readout(mean, variance, fraction_correct, covariance):
    """Grid value of the noise, with its fraction of random choices, closest to the covariance."""
    spread = np.sqrt(max(variance, 0) + NOISE**2)
    random_fraction = 1 - (fraction_correct - 0.5) / (norm.cdf(mean / spread) - 0.5)
    expected = (1 - random_fraction) * variance / spread * norm.pdf(mean / spread)
    possible = (random_fraction >= 0) & (random_fraction < 1)
    best = np.argmin(np.where(possible, np.abs(expected - covariance), np.inf))
    return NOISE[best], random_fraction[best]


def performance_of_mice(measured, mice):
    """Signal, predicted, actual and control performance of each mouse, and its silenced trials."""
    silenced_trials = np.array([m["silenced_trials"] for m in measured])
    weights = silenced_trials * np.maximum([m["weight"] for m in measured], 0)
    values = np.array([m["values"] for m in measured])
    mice = [own for own in mice if weights[own].sum() > 0]
    everything = np.concatenate(mice)
    readout = fit_readout(*np.average(values[everything, 0], axis=0, weights=weights[everything]))
    pooled = np.array([np.average(values[own], axis=0, weights=weights[own]) for own in mice])
    return {
        "silenced trials": np.array([silenced_trials[own].sum() for own in mice], float),
        "signal": pooled[:, 1, 0],
        "predicted": predict(pooled[:, 1, 0], pooled[:, 1, 1], *readout),
        "actual": pooled[:, 1, 2],
        "control": pooled[:, 0, 2],
    }


def recordings_of_each_mouse(measured):
    names = np.array([m["mouse"] for m in measured])
    return [np.flatnonzero(names == name) for name in np.unique(names)]


def correlation(measured, mice, signal="predicted"):
    table = performance_of_mice(measured, mice)
    return weighted_correlation(table[signal], table["actual"], table["silenced trials"])


def correlation_draws(measured, draws):
    """Correlation of predicted and actual performance as recorded, then in each bootstrap draw."""
    names = np.array([m["mouse"] for m in measured])
    samples = [recordings_of_each_mouse(measured), *redrawn_mice(names, draws, SEED)]
    return np.array([correlation(measured, mice) for mice in samples])


def split_silenced_trials(recording, rng):
    """Two copies of the recording, each with one half of the silenced trials of each side."""
    in_first = np.zeros(len(recording.trials), bool)
    for side in SIDES:
        own = rng.permutation(np.flatnonzero(recording.silenced & (recording.instructed == side)))
        in_first[own[::2]] = True
    return (
        recording.without(recording.silenced & ~in_first),
        recording.without(in_first),
    )


def correlations_of_halves(measured):
    """Correlations across mice between the two halves of the silenced trials.

    Returns signal of one half with choices of the other, signal with signal, choices with choices.
    """
    first, second = (performance_of_mice(m, recordings_of_each_mouse(m)) for m in measured)
    trials = first["silenced trials"] + second["silenced trials"]

    def across(x, y):
        return weighted_correlation(x, y, trials)

    return [
        np.mean(
            [across(a["predicted"], b["actual"]) for a, b in ((first, second), (second, first))]
        ),
        across(first["predicted"], second["predicted"]),
        across(first["actual"], second["actual"]),
    ]


def corrected_for_trial_number(between, signal, choices):
    """Correlation expected if each half had as many trials as the whole recording."""

    def twice_as_long(r):
        return 2 * r / (1 + r)

    without_noise = between / np.sqrt(signal * choices)
    return without_noise * np.sqrt(twice_as_long(signal) * twice_as_long(choices))
