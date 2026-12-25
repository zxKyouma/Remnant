"""Simulated trials in which the state of every trial is known."""

import numpy as np
import pytest

from remnant import config, mixtures, model_comparison, simulated_states, single_trials
from remnant import state_models as models

FULL_VARIANCE = 0.05
NOISE = 0.5
MEAN = 0.4


def two_hemispheres(state, rng):
    return state + rng.normal(0, NOISE, (2, len(state)))


def simulated(kind, trials, rng):
    full = rng.normal(1, np.sqrt(FULL_VARIANCE), trials)
    if kind == "graded":
        state = rng.normal(MEAN, 0.4, trials)
    elif kind == "full or absent":
        state = np.where(rng.random(trials) < MEAN, full, 0)
    else:
        state = rng.choice([1, 0, -1], trials, p=[0.5, 0.4, 0.1]) * full
    return two_hemispheres(state, rng)


@pytest.mark.parametrize("kind", ["graded", "full or absent", "full, wrong or absent"])
def test_the_true_model_wins(kind):
    rng = np.random.default_rng(0)
    full_or_absent, full_wrong_or_absent = models.compare(simulated(kind, 2000, rng), FULL_VARIANCE)
    if kind == "graded":
        assert max(full_or_absent, full_wrong_or_absent) < -10
    elif kind == "full or absent":
        assert full_or_absent > 10
    else:
        assert full_wrong_or_absent > max(full_or_absent, 0) + 10


def test_graded_and_mixture_with_common_values():
    rng = np.random.default_rng(1)
    signals = simulated("full or absent", 1500, rng)
    graded = max(models.graded_with_common_spread(signals, s) for s in mixtures.GRADED_SPREADS)
    at_strength = [
        models.mixture_with_common_strength(signals, strength, FULL_VARIANCE, 0.02)
        for strength in mixtures.STRENGTHS
    ]
    assert mixtures.STRENGTHS[int(np.argmax(at_strength))] == pytest.approx(1, abs=0.11)
    assert max(at_strength) > graded + 10


def scores_of_one_recording(kind, seed):
    """Single-trial scores whose silenced trials follow one model, both sides equally often."""
    rng = np.random.default_rng(seed)
    light = np.repeat([config.CONTROL, config.BOTH], [500, 300])
    right = rng.permutation(len(light)) % 2 == 1
    control = two_hemispheres(rng.normal(1, np.sqrt(FULL_VARIANCE), 500), rng)
    toward_instructed = np.column_stack([control, simulated(kind, 300, rng)])
    axis = single_trials.CONTROL_AXIS + single_trials.LATE
    shuffled = single_trials.SHUFFLED_AXIS + single_trials.LATE
    return {
        "mouse": f"mouse {seed}",
        "trial": np.arange(len(light)),
        "instructed_right": right,
        "correct": np.ones(len(light), bool),
        "light": light,
        axis: toward_instructed * np.where(right, 1, -1),
        shuffled: rng.normal(0, 1, (20, 2, len(light))),
    }


def test_simulations_have_the_mean_of_the_recording():
    loaded = {str(seed): scores_of_one_recording("graded", seed) for seed in range(4)}
    recordings = simulated_states.readable_recordings(loaded)
    assert len(recordings) == 4
    for simulate in simulated_states.MODELS.values():
        rng = np.random.default_rng(2)
        average = np.mean([simulate(r, rng).mean() for r in recordings for _ in range(30)])
        assert average == pytest.approx(MEAN, abs=0.06)


def test_totals_and_mice():
    simulated_differences = np.ones((5, 7, 2)) * [1, -2]
    totals = model_comparison.random_totals(simulated_differences, 10, np.random.default_rng(0))
    assert np.allclose(totals, [5, -10])
    assert model_comparison.p_value(4, totals[:, 0]) == pytest.approx(1 / 11)
    mice = np.array(["a", "a", "b"])
    assert model_comparison.mice_favoring_graded(np.array([3, -4, 1]), mice) == [1, 2]
