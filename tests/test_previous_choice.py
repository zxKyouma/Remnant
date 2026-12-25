"""Previous choice, trial order, side lean and signal lean on simulated data."""

import numpy as np
import pytest
from scipy.special import expit, ndtr

from remnant import choice_regression as regression
from remnant import config, resampling, side_lean, signal_lean, trial_order
from remnant.choices import Choices, mice
from remnant.drifting_preference import polya_gamma


def simulated_recordings(probability_of_right, count=30, trials=500, seed=1):
    """Recordings of 10 mice. `probability_of_right` takes instructed side, last lick and light."""
    rng = np.random.default_rng(seed)
    recordings = []
    for i in range(count):
        instructed = rng.choice([-1, 1], trials)
        light = rng.choice([config.CONTROL, config.BOTH], trials)
        chance = rng.random(trials)
        lick = np.zeros(trials, int)
        for t in range(trials):
            previous = lick[t - 1] if t else 0
            right = chance[t] < probability_of_right(instructed[t], previous, light[t])
            lick[t] = 1 if right else -1
        correct = lick == instructed
        early = np.zeros(trials, bool)
        mouse = f"mouse{i % 10}"
        recordings.append(
            Choices(f"{mouse}_{i}", mouse, instructed, correct, ~correct, early, light)
        )
    return recordings


def linear(control_pull, silenced_pull):
    def probability_of_right(instructed, previous, light):
        silenced = light == config.BOTH
        pull = silenced_pull if silenced else control_pull
        return 0.5 + 0.5 * ((0.3 if silenced else 0.6) * instructed + pull * previous)

    return probability_of_right


def fitted(recordings):
    draws = resampling.bootstrap_weights(mice(recordings), 200)
    return regression.regression_weights(regression.regression_sums(recordings), draws)


def test_regression_recovers_the_weights():
    weights = fitted(simulated_recordings(linear(0.05, 0.25)))[0]
    assert weights[0, regression.INSTRUCTED_SIDE] == pytest.approx(60, abs=4)
    assert weights[1, regression.INSTRUCTED_SIDE] == pytest.approx(30, abs=4)
    assert weights[0, regression.PREVIOUS_LICK] == pytest.approx(5, abs=4)
    assert weights[1, regression.PREVIOUS_LICK] == pytest.approx(25, abs=4)


def test_equal_weights_give_no_increase():
    increase = resampling.summary(
        regression.increase(fitted(simulated_recordings(linear(0.1, 0.1))))
    )
    assert increase["low"] < 0 < increase["high"]


def test_shuffled_light_removes_the_increase():
    recordings = simulated_recordings(linear(0.05, 0.25))
    shuffled = regression.shuffled_increases(recordings, 20, np.random.default_rng(0))
    assert abs(shuffled.mean()) < 3
    assert shuffled.max() < regression.increase(fitted(recordings))[0]


def test_other_values_can_replace_the_later_licks():
    recordings = simulated_recordings(linear(0.05, 0.25), count=2)
    usual = regression.regression_sums(recordings)
    same = regression.regression_sums(recordings, later_licks=lambda r: r.lick)
    doubled = regression.regression_sums(recordings, later_licks=lambda r: 2 * r.lick)
    later = regression.LATER_LICKS
    others = np.arange(7) != later
    assert np.array_equal(usual[0], same[0]) and np.array_equal(usual[1], same[1])
    assert doubled[1][..., later] == pytest.approx(2 * usual[1][..., later])
    assert np.array_equal(doubled[1][..., others], usual[1][..., others])


def test_log_odds_regression_recovers_the_pull():
    recordings = simulated_recordings(
        lambda instructed, previous, light: expit(1.2 * instructed + 0.4 * previous)
    )
    weights = regression.log_odds_weights(recordings, config.CONTROL, np.ones((1, len(recordings))))
    assert weights[0, regression.INSTRUCTED_SIDE] == pytest.approx(1.2, abs=0.15)
    assert weights[0, regression.PREVIOUS_LICK] == pytest.approx(0.4, abs=0.12)


def test_unchanged_pull_explains_the_gap_of_an_unchanged_pull():
    pull, control, silenced = 0.2, 1.1, 0.4
    shares = np.array([[[ndtr(z - pull), ndtr(z + pull)] for z in (control, silenced)]])
    gap = shares[0, 1, 1] - shares[0, 1, 0]
    assert regression.gap_from_unchanged_pull(shares)[0] == pytest.approx(gap)


def test_trial_order():
    instructed = np.array([1, 1, -1, 1, -1, -1, -1, 1])
    assert np.flatnonzero(trial_order.after_two_same_sides(instructed)).tolist() == [2, 6, 7]
    assert np.flatnonzero(trial_order.after_two_different_sides(instructed)).tolist() == [3, 4, 5]
    assert trial_order.run_lengths(instructed).tolist() == [2, 1, 1, 3, 1]
    assert trial_order.share_of_repeats(instructed) == pytest.approx(3 / 7)


def test_slow_drift_has_the_requested_size_and_duration():
    noise = np.random.default_rng(3).standard_normal(200_000)
    drift = side_lean.slow_drift(noise, drift=15, size=0.8)
    assert drift.std() == pytest.approx(0.8, abs=0.02)
    assert np.corrcoef(drift[:-15], drift[15:])[0, 1] == pytest.approx(np.exp(-1), abs=0.03)


def test_mice_with_a_lean_keep_their_performance_and_have_no_pull():
    recordings = simulated_recordings(linear(0, 0))
    lean = side_lean.Lean(drift=50, size=0.2, gain=1, steady=0.7)
    simulated = side_lean.mice_with_lean(recordings, lean, seed=4)
    recorded = np.mean([r.correct.mean() for r in recordings])
    assert np.mean([r.correct.mean() for r in simulated]) == pytest.approx(recorded, abs=0.02)
    assert abs(side_lean.outcome(simulated, 50).increase) < 6


def test_polya_gamma_draws_have_the_known_mean():
    draws = np.array([polya_gamma(2.0) for _ in range(40_000)])
    assert draws.mean() == pytest.approx(np.tanh(1.0) / 4, abs=0.005)


def test_lean_of_the_signal_is_recovered():
    rng = np.random.default_rng(6)
    recordings = []
    for i in range(20):
        silenced = rng.random(400) < 0.3
        x = np.column_stack([rng.choice([-1, 1], (400, 3)), np.linspace(-0.5, 0.5, 400)])
        x = x.astype(float)
        weight = np.where(silenced, 0.3, 1)
        lean = np.where(silenced, 0.1, -0.05)
        late = weight * x[:, 0] + lean * x[:, 1] + 0.5 * rng.standard_normal(400)
        before = 0.5 * rng.standard_normal(400)
        recordings.append(
            signal_lean.SignalTrials(f"mouse{i % 7}", silenced, x, before, late, x[:, 0])
        )
    draws = resampling.bootstrap_weights([r.mouse for r in recordings], 200)
    late = signal_lean.lean(recordings, "late", draws)
    assert signal_lean.shift(late)[0] == pytest.approx(0.15, abs=0.04)
    assert signal_lean.shift_beyond_weakening(late)[0] == pytest.approx(0.115, abs=0.04)
    before = resampling.summary(signal_lean.shift(signal_lean.lean(recordings, "before", draws)))
    assert before["low"] < 0 < before["high"]
