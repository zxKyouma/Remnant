"""Simulated silenced trials in which one model of the state is true.

Full states are the signals of control trials of the same recording. Noise is taken from its
silenced trials, read along axes with shuffled weights that carry no signal.
"""

from dataclasses import dataclass

import numpy as np

from . import config, single_trials

MIN_NOISE = 0.15
MIN_CONTROL_NOISE = 0.05
MIN_FULL_VARIANCE = 1e-3
MEAN_RANGE = (0.03, 0.9)
FRACTION_RANGE = (0.02, 0.98)


@dataclass
class ReadableRecording:
    """Signals toward the instructed side, hemispheres x trials, and what the simulations need."""

    name: str
    mouse: str
    control: np.ndarray
    silenced: np.ndarray
    noise: np.ndarray
    full_variance: float
    mean: float
    squared_error: float
    shared_variance: float
    variance: np.ndarray
    control_noise: np.ndarray
    typical_mean: float = np.nan
    typical_shared_variance: float = np.nan

    @property
    def trials(self):
        return self.silenced.shape[1]


def _standardize(noise):
    noise = noise - noise.mean(1, keepdims=True)
    return noise / noise.std(1, keepdims=True)


def full_state_variance(signal, scores):
    """Variance of the shared state on correct control trials with the same instruction."""
    trials = (scores["light"] == config.CONTROL) & scores["correct"]
    side = scores["instructed_right"][trials]
    covariance = single_trials.shared_covariance(*signal[:, trials], side)
    return max(covariance, MIN_FULL_VARIANCE)


def is_readable(scores, name):
    return min(single_trials.separation(scores, name)) >= single_trials.MIN_SEPARATION


def _readable_recording(name, scores):
    axis = single_trials.CONTROL_AXIS + single_trials.LATE
    signal = single_trials.scale(scores, axis)
    sign = single_trials.toward_instructed(scores)
    silenced = scores["light"] == config.BOTH
    control = scores["light"] == config.CONTROL
    side = scores["instructed_right"]
    own = signal[:, silenced] * sign[silenced]
    noise = [
        _standardize(single_trials.center(shuffled, scores)[:, silenced] * sign[silenced])
        for shuffled in scores[single_trials.SHUFFLED_AXIS + single_trials.LATE]
    ]
    own_control = signal[:, control] * sign[control]
    control_noise = own_control.var(1) - np.cov(own_control)[0, 1]
    variance = [[signal[h, silenced & (side == v)].var(ddof=1) for v in (0, 1)] for h in (0, 1)]
    return ReadableRecording(
        name=name,
        mouse=scores["mouse"],
        control=own_control,
        silenced=own,
        noise=np.array(noise),
        full_variance=full_state_variance(signal, scores),
        mean=own.mean(),
        squared_error=own.mean(0).var() / own.shape[1],
        shared_variance=single_trials.shared_covariance(*signal[:, silenced], side[silenced]),
        variance=np.mean(variance, axis=1),
        control_noise=np.clip(control_noise, MIN_CONTROL_NOISE, None),
    )


def _add_typical_values(recordings):
    """Means drawn toward the group average by their uncertainty, and one shared variance."""
    trials = np.array([r.trials for r in recordings])
    means = np.array([r.mean for r in recordings])
    errors = np.array([r.squared_error for r in recordings])
    average = (means * trials).sum() / trials.sum()
    between = max((((means - average) ** 2 - errors) * trials).sum() / trials.sum(), 0)
    typical = np.clip(average + between / (between + errors) * (means - average), *MEAN_RANGE)
    shared_variance = sum(r.shared_variance * r.trials for r in recordings) / trials.sum()
    for recording, mean in zip(recordings, typical):
        recording.typical_mean = float(mean)
        recording.typical_shared_variance = float(shared_variance)


def readable_recordings(loaded):
    """Recordings in which both hemispheres separate left and right control trials well enough."""
    axis = single_trials.CONTROL_AXIS + single_trials.LATE
    recordings = [
        _readable_recording(name, scores)
        for name, scores in loaded.items()
        if is_readable(scores, axis)
    ]
    _add_typical_values(recordings)
    return recordings


def _noise_source(recording, rng):
    """Function that draws noise of variance 1 for every trial, all from one shuffled axis."""
    noise = recording.noise[rng.integers(len(recording.noise))]
    return lambda: noise[:, rng.integers(0, noise.shape[1], recording.trials)]


def _graded(recording, rng, mean, shared_variance):
    draw_noise = _noise_source(recording, rng)
    state = mean + rng.normal(0, np.sqrt(shared_variance), recording.trials)
    noise = np.sqrt(np.clip(recording.variance - shared_variance, MIN_NOISE, None))
    return state + draw_noise() * noise[:, None]


def graded(recording, rng):
    """A weaker state on every trial, with the typical mean and shared variance."""
    return _graded(recording, rng, recording.typical_mean, recording.typical_shared_variance)


def graded_as_measured(recording, rng):
    """The same with the mean and shared variance measured in this recording."""
    return _graded(recording, rng, recording.mean, max(recording.shared_variance, 0))


def _full_states(recording, rng, draw_noise):
    """Control trials with noise added up to the variance of silenced trials, and that variance."""
    variance = recording.variance - recording.typical_shared_variance
    variance = np.clip(variance, MIN_NOISE, None)
    control = recording.control
    states = control[:, rng.integers(0, control.shape[1], recording.trials)]
    missing = np.sqrt(np.clip(variance - recording.control_noise, 0, None))
    return states + draw_noise() * missing[:, None], np.sqrt(variance)[:, None]


def full_or_absent(recording, rng):
    """Full on the fraction of trials that gives the typical mean, absent on the others."""
    draw_noise = _noise_source(recording, rng)
    full, spread = _full_states(recording, rng, draw_noise)
    fraction = np.clip(recording.typical_mean / recording.control.mean(), *FRACTION_RANGE)
    is_full = rng.random(recording.trials) < fraction
    return np.where(is_full, full, draw_noise() * spread)


def full_wrong_or_absent(recording, rng):
    """Full correct or full wrong on the fractions that give the typical mean and strength."""
    draw_noise = _noise_source(recording, rng)
    full, spread = _full_states(recording, rng, draw_noise)
    left, right = recording.control
    mean_square = recording.typical_shared_variance + recording.typical_mean**2
    correct_minus_wrong = np.clip(recording.typical_mean / recording.control.mean(), 0, 0.98)
    present = np.clip(mean_square / (left * right).mean(), correct_minus_wrong, 1.0)
    correct = (present + correct_minus_wrong) / 2
    position = rng.random(recording.trials)
    sign = np.where(position < correct, 1, np.where(position < present, -1, 0))
    return sign * full + (position >= present) * draw_noise() * spread


MODELS = {
    "graded": graded,
    "graded, as measured": graded_as_measured,
    "full or absent": full_or_absent,
    "full, wrong or absent": full_wrong_or_absent,
}
