"""Signals on single trials of simulated recordings with a known share of the signal."""

import numpy as np
import pytest

from remnant import (
    config,
    firing_during_light,
    hemisphere_agreement,
    moving_axis,
    separation,
    sessions,
    single_trials,
    strength_over_time,
)

RETURNED = 0.5
TRIALS = 600
NEURONS = 80


def simulated_session(seed, returned=RETURNED, shared_noise=0.0):
    """The sides differ by a fixed pattern in the delay, `returned` of it after the light.

    `shared_noise` is the standard deviation, over trials, of a state shared by all neurons.
    """
    rng = np.random.default_rng(seed)
    side = np.arange(TRIALS) % 2
    light = np.repeat(rng.permutation(np.r_[np.zeros(210), np.ones(15), [2] * 15, [3] * 60]), 2)
    pattern = rng.normal(0, 3, NEURONS)
    in_right = np.arange(NEURONS) >= NEURONS // 2

    size = np.zeros((TRIALS, 460))
    size[:, 200:] = 1
    size[light == config.BOTH, 280:] = returned
    state = 2 * side - 1 + rng.normal(0, shared_noise, TRIALS)
    rates = 20 + state[:, None, None] * pattern[:, None] * size[:, None]
    for hemisphere, one_side in ((~in_right, config.LEFT), (in_right, config.RIGHT)):
        silenced = np.flatnonzero((light == one_side) | (light == config.BOTH))
        rates[np.ix_(silenced, np.flatnonzero(hemisphere), np.arange(200, 280))] = 2
    return sessions.Session(
        name=f"simulated_{seed}",
        counts=rng.poisson(np.clip(rates, 0, None) * config.BIN),
        instructed_right=side,
        correct=np.ones(TRIALS, bool),
        error=np.zeros(TRIALS, bool),
        early=np.zeros(TRIALS, bool),
        light=light,
        delay=np.full(TRIALS, config.DELAY),
        delay_onset=np.arange(TRIALS) * 10.0,
        first_spike=np.zeros(NEURONS),
        last_spike=np.full(NEURONS, TRIALS * 10.0),
    )


@pytest.fixture(scope="module")
def session():
    return simulated_session(0, shared_noise=0.4)


@pytest.fixture(scope="module")
def scores(session):
    return single_trials.score(session)


def test_scores_have_the_returned_share(scores):
    axis = single_trials.CONTROL_AXIS + single_trials.LATE
    signal = single_trials.scale(scores, axis) * single_trials.toward_instructed(scores)
    control, silenced = (scores["light"] == light for light in (config.CONTROL, config.BOTH))
    assert signal[:, control].mean() == pytest.approx(1, abs=0.05)
    assert signal[:, silenced].mean() == pytest.approx(RETURNED, abs=0.1)


def test_shuffled_axes_carry_no_signal(scores):
    shuffled = scores[single_trials.SHUFFLED_AXIS + single_trials.LATE]
    right = scores["instructed_right"].astype(bool)
    difference = shuffled[:, :, right].mean(2) - shuffled[:, :, ~right].mean(2)
    axis = scores[single_trials.CONTROL_AXIS + single_trials.LATE]
    signal = axis[:, right].mean(1) - axis[:, ~right].mean(1)
    assert np.all(np.abs(difference.mean(0)) < 0.3 * signal)


def test_strength_over_time_is_flat_at_the_returned_share(scores):
    late = [strength_over_time.moments(scores, window) for window in strength_over_time.WINDOWS]
    draws = np.ones((1, 1))
    for moments in late:
        value = strength_over_time.strength(moments[None], np.ones(1), draws)[0]
        assert value == pytest.approx(RETURNED, abs=0.12)


def test_sides_can_be_told_apart_only_when_there_is_a_signal(session):
    control, silenced = separation.areas_over_time(session)
    before, during = 0, 1
    assert control[before] == pytest.approx(0.5, abs=0.1)
    assert control[-1] > 0.9
    assert silenced[during] < silenced[-1] < control[-1]


def test_ordered_pairs():
    signal = np.array([2.0, 1.0, 5.0, 6.0])
    lick_right = np.array([True, False, True, False])
    instructed_right = np.array([0, 0, 1, 1])
    larger, pairs = separation.ordered_pairs(signal, lick_right, instructed_right)
    assert (larger, pairs) == (1, 2)


def test_hemispheres_agree_only_when_a_state_returns(session):
    nothing_returned = simulated_session(1, returned=0)
    for recording, low, high in ((session, 0.2, 1), (nothing_returned, -0.2, 0.2)):
        measured = [hemisphere_agreement.measure(recording)]
        results = hemisphere_agreement.pool(measured, np.ones((1, 1)))
        assert results["rank correlation, control"][0] > 0.5
        assert low < results["rank correlation, silenced"][0] < high


def test_firing_left_during_the_light(session):
    silenced, control = firing_during_light.summed_rates(session)
    assert silenced / control == pytest.approx(0.1, abs=0.02)


def test_moving_axis_follows_the_signal(session):
    measured = moving_axis.signal_over_time(session)
    after_light = (1.2, 1.6)
    for trials, expected in (("control", 1), ("silenced", RETURNED)):
        signal = moving_axis.average_over(measured[trials], after_light)
        assert signal.mean() == pytest.approx(expected, abs=0.12)
