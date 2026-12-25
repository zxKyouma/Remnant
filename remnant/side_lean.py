"""Simulated mice that lean to one side but are not influenced by their previous choice.

They keep the instructed sides, the light and the trials with an answer of the recorded mice. Only
the side of each lick is simulated.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit, ndtri

from . import choice_regression as regression
from . import choices, config, resampling

MAX_WEIGHT_OF_LATER_LICKS = 10

# Drifts in trials, each with its own stream of random numbers.
DRIFTS = {15: 6, 40: 7, 120: 5}
DRIFT_SIZE = 0.8
DRIFT_GAIN_SILENCED = 1.6
OWN_LEAN = 0.25
OWN_LEAN_SILENCED = 1.0
# Log-odds of a correct lick without any lean, for control, left, right and both silenced.
STRENGTH_OF_INSTRUCTION = np.array([1.75, 1.35, 1.35, 0.95])


@dataclass(frozen=True)
class Lean:
    """Side lean in units of the noise in each choice (standard deviations).

    `drift` is the time in trials over which the slow part changes and `size` its standard
    deviation. When both hemispheres are silenced the slow part is multiplied by `gain`, and a
    steady lean with standard deviation `steady` between recordings is added.
    """

    drift: float
    size: float
    gain: float
    steady: float


@dataclass(frozen=True)
class Outcome:
    """Result of one simulated study, in percentage points, and whether it met the criterion."""

    increase: float
    later_licks: float
    met: bool


def slow_drift(noise, drift, size):
    """Preference with standard deviation `size` that forgets its past over `drift` trials."""
    kept = np.exp(-1 / drift)
    steps = size * np.sqrt(1 - kept**2) * noise
    steps[0] = size * noise[0]
    return lfilter([1], [1, -kept], steps)


def _strength_of_instruction(recording, light, spread_of_lean):
    """Strength at which a mouse with this lean has the recorded percent correct."""
    percent_correct = []
    for side in (1, -1):
        own = recording.answered & (recording.light == light) & (recording.instructed == side)
        percent_correct.append(recording.correct[own].mean() if own.any() else 0.8)
    z = ndtri(np.clip(np.mean(percent_correct), 0.55, 0.97))
    return z * np.sqrt(1 + spread_of_lean**2)


def mice_with_lean(recordings, lean, seed):
    """One simulated study (Figure S1B)."""
    rng = np.random.default_rng(seed)
    simulated = []
    for recording in recordings:
        steady = lean.steady * rng.standard_normal()
        slow = slow_drift(rng.standard_normal(len(recording.light)), lean.drift, lean.size)
        noise = rng.standard_normal(len(recording.light))
        strength = np.zeros(4)
        for light in range(4):
            spread = lean.size
            if light == config.BOTH:
                spread = np.hypot(lean.size * lean.gain, lean.steady)
            strength[light] = _strength_of_instruction(recording, light, spread)
        silenced = recording.light == config.BOTH
        preference = np.where(silenced, slow * lean.gain + steady, slow)
        evidence = strength[recording.light] * recording.instructed + preference + noise
        simulated.append(recording.with_licks(np.where(evidence > 0, 1, -1)))
    return simulated


def mice_with_drift(recordings, drift, seed):
    """One simulated study with a larger drift, on the log-odds scale (Note S3)."""
    rng = np.random.default_rng([seed, DRIFTS[drift]])
    simulated = []
    for recording in recordings:
        slow = slow_drift(rng.standard_normal(len(recording.light)), drift, DRIFT_SIZE)
        steady = OWN_LEAN * rng.standard_normal()
        steady_silenced = OWN_LEAN_SILENCED * rng.standard_normal()
        silenced = recording.light == config.BOTH
        log_odds = (
            STRENGTH_OF_INSTRUCTION[recording.light] * recording.instructed
            + steady
            + slow * np.where(silenced, DRIFT_GAIN_SILENCED, 1)
            + np.where(silenced, steady_silenced, 0)
        )
        right = rng.random(len(recording.light)) < expit(log_odds)
        simulated.append(recording.with_licks(np.where(right, 1, -1)))
    return simulated


def outcome(simulated, draws):
    """Main regression on simulated mice, with the criterion used for the recorded mice."""
    weights = regression.regression_weights(
        regression.regression_sums(simulated),
        resampling.bootstrap_weights(choices.mice(simulated), draws),
    )
    increase = resampling.summary(regression.increase(weights))
    later_licks = float(regression.weight_of_later_licks(weights)[0])
    met = increase["low"] > 0 and later_licks < MAX_WEIGHT_OF_LATER_LICKS
    return Outcome(increase["value"], later_licks, bool(met))
