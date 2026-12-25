"""Simulated recordings and mice in which the size of every effect is known."""

import numpy as np
import pytest

from remnant import (
    config,
    correct_by_signal,
    early_control,
    readout,
    resampling,
    second_implementation,
    sessions,
    shuffles,
    single_trials,
    unchanged_pull,
)

RETURNED = 0.5
EARLY_SHARE = 0.7


@pytest.fixture(scope="module")
def session():
    """Rates (spikes/s) differ between sides by a fixed pattern.

    The pattern has its full size late in the delay on control trials, EARLY_SHARE of it early in
    the delay and RETURNED of it late on silenced trials. Light removes the spikes of its side.
    """
    rng = np.random.default_rng(1)
    trials, neurons = 600, 80
    side = np.arange(trials) % 2
    light = np.repeat(rng.permutation(np.r_[np.zeros(210), np.ones(15), [2] * 15, [3] * 60]), 2)
    correct = rng.random(trials) < 0.85
    pattern = rng.normal(0, 3, neurons)
    in_right = np.arange(neurons) >= neurons // 2

    size = np.zeros((trials, 460))
    size[:, 250:290] = EARLY_SHARE
    size[:, 330:370] = np.where(light == config.BOTH, RETURNED, 1)[:, None]
    rates = 20 + (2 * side - 1)[:, None, None] * pattern[:, None] * size[:, None]
    for hemisphere, one_side in ((~in_right, config.LEFT), (in_right, config.RIGHT)):
        silenced = np.flatnonzero((light == one_side) | (light == config.BOTH))
        rates[np.ix_(silenced, np.flatnonzero(hemisphere), np.arange(200, 280))] = 0.1
    return sessions.Session(
        name="simulated_1",
        counts=rng.poisson(rates * config.BIN),
        instructed_right=side,
        correct=correct,
        error=~correct,
        early=np.zeros(trials, bool),
        light=light,
        delay=np.full(trials, config.DELAY),
        delay_onset=np.arange(trials) * 10.0,
        first_spike=np.zeros(neurons),
        last_spike=np.full(neurons, trials * 10.0),
    )


def test_readout_measures_the_share_that_returned(session):
    control, silenced = readout.measure(session)["values"]
    assert control[0] == pytest.approx(1, abs=0.05)
    assert silenced[0] == pytest.approx(RETURNED, abs=0.08)
    assert control[3] == pytest.approx(0.85, abs=0.05)


def test_second_implementation_agrees(session):
    recording = second_implementation.Recording(session, config.LATE_DELAY)
    values = second_implementation.measure(recording, 5, np.random.default_rng(0))["values"]
    assert values[:, 0] == pytest.approx([1, RETURNED], abs=0.08)
    halves = second_implementation.split_silenced_trials(recording, np.random.default_rng(0))
    kept = [set(half.trials[half.silenced]) for half in halves]
    assert not kept[0] & kept[1]
    assert kept[0] | kept[1] == set(recording.trials[recording.silenced])


def test_strength_and_control_memory_of_the_same_age(session):
    pooled = early_control.pool([early_control.measure(session)], np.ones((1, 1)))
    assert pooled["strength"][0] == pytest.approx(RETURNED, abs=0.08)
    same_age = pooled["strength of a control memory of the same age"][0]
    assert same_age == pytest.approx(EARLY_SHARE, abs=0.08)
    assert pooled["size of the difference over all neurons"][0] == pytest.approx(RETURNED, abs=0.1)


@pytest.mark.parametrize("noise, random_fraction", [(0.5, 0.05), (1.2, 0.2)])
def test_fit_recovers_the_readout(noise, random_fraction):
    mean, variance = 1.0, 0.4
    correct, covariance = readout.predict(mean, variance, noise, random_fraction)
    fitted = readout.fit_readout(mean, variance, covariance, correct)
    assert fitted == pytest.approx((noise, random_fraction), abs=0.01)


def test_redrawn_mice_are_those_of_the_bootstrap_weights():
    mice = np.array(["a", "a", "a", "b", "c", "c"])
    weights = resampling.bootstrap_weights(mice, 20)[1:]
    for expected, drawn in zip(weights, readout.redrawn_mice(mice, 20)):
        assert np.array_equal(expected, np.bincount(np.concatenate(drawn), minlength=len(mice)))


def test_pull_is_recovered_and_explains_the_choices():
    fitted = (0.6, 0.05)

    def part(mean, shift):
        correct, covariance = readout.predict(mean + shift, 0.3, *fitted)
        return [mean, 0.3, covariance, correct]

    control, silenced = (
        np.array([part(mean, 0), part(mean, 0.2), part(mean, -0.2)]) for mean in (1.0, 0.4)
    )
    pull, observed, expected = unchanged_pull.observed_and_expected(control, silenced)
    assert pull == pytest.approx(0.2, abs=0.01)
    assert observed == pytest.approx(expected, abs=0.01)
    assert observed > control[1, 3] - control[2, 3]


def simulated_scores(returned, seed):
    rng = np.random.default_rng(seed)
    side = np.arange(400) % 2
    light = np.where(np.arange(400) < 300, config.CONTROL, config.BOTH)
    size = np.where(light == config.BOTH, returned, 1)
    signal = (2 * side - 1) * size + rng.normal(0, 1, (2, 400))
    return {
        "instructed_right": side,
        "correct": (2 * side - 1) * signal.mean(0) > 0,
        "light": light,
        single_trials.CONTROL_AXIS + single_trials.LATE: signal,
    }


def test_shuffled_sides_give_no_returned_signal():
    recordings = [simulated_scores(RETURNED, seed) for seed in range(5)]
    observed, shuffled = shuffles.shuffle_instructed_sides(
        recordings, np.random.default_rng(0), 200
    )
    assert observed == pytest.approx(RETURNED, abs=0.1)
    assert abs(shuffled.mean()) < 0.02
    assert shuffles.p_value(observed, shuffled) == pytest.approx(1 / 201)


def test_independent_hemispheres_share_nothing():
    recordings = [simulated_scores(RETURNED, seed) for seed in range(5)]
    observed, shuffled = shuffles.shuffle_right_hemisphere(
        recordings, np.random.default_rng(0), 200
    )
    assert 0.005 < shuffles.p_value(observed, shuffled) < 0.995


def test_performance_rises_with_the_signal():
    scores = simulated_scores(RETURNED, 0)
    counts = correct_by_signal.counts(scores, config.BOTH)
    assert counts[1].tolist() == [20] * 5
    percent = correct_by_signal.percent(counts[None], np.ones((1, 1)))[0]
    assert percent[0] == 0 and percent[-1] == 100
