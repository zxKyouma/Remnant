"""Recovery of known values from simulated recordings."""

import numpy as np
import pytest

from remnant import config, resampling, shared_state
from remnant.sessions import Session


def simulated_session(returned, seed=0, trials=400, neurons=40):
    """A recording in which the late signal of silenced trials is `returned` of the control one."""
    rng = np.random.default_rng(seed)
    side = rng.integers(0, 2, trials)
    light = rng.choice([config.CONTROL, config.LEFT, config.RIGHT, config.BOTH], trials)
    right_hemisphere = np.arange(neurons) >= neurons // 2
    preference = rng.normal(0, 4, neurons)
    counts = np.zeros((trials, neurons, 460), np.uint8)
    bins = config.FIRST_BIN + config.BIN * (np.arange(460) + 0.5)
    for trial in range(trials):
        rate = np.full((neurons, 460), 15.0)
        size = np.where(bins > 0.8, returned, 0.0) if light[trial] == config.BOTH else 1.0
        rate += preference[:, None] * (2 * side[trial] - 1) * size * (bins > -1)
        during = (bins > 0) & (bins < 0.8)
        for hemisphere, code in (
            (~right_hemisphere, config.LEFT),
            (right_hemisphere, config.RIGHT),
        ):
            if light[trial] in (code, config.BOTH):
                rate[np.ix_(hemisphere, during)] = 1
        counts[trial] = rng.poisson(np.clip(rate, 0, None) * config.BIN)
    correct = rng.random(trials) < 0.9
    return Session(
        name="GC0_1",
        counts=counts,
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


@pytest.mark.parametrize("returned", [0.0, 0.5, 1.0])
def test_returned_signal_is_recovered(returned):
    measured = [shared_state.measure(simulated_session(returned, seed)) for seed in range(4)]
    pooled = shared_state.pool(measured, np.ones((1, len(measured))))
    assert pooled["returned signal"][0] == pytest.approx(returned, abs=0.12)
    assert pooled["signal during the light"][0] == pytest.approx(0, abs=0.1)


def test_hemispheres_are_found_from_the_light():
    session = simulated_session(0.5)
    assert abs(session.first_right_neuron - 20) <= 1


def test_small_recordings_are_left_out():
    session = simulated_session(0.5)
    few = np.arange(len(session.light)) < 40
    assert shared_state.measure(session, among=few) is None


def test_bootstrap_draws_whole_mice():
    mice = np.array(["a", "a", "a", "b", "c"])
    weights = resampling.bootstrap_weights(mice, draws=200)
    assert (weights[0] == 1).all()
    drawn = weights[1:]
    assert (drawn[:, :3].sum(1) % 3 == 0).all()
    assert drawn[:, 3].max() >= 2


def test_summary_is_the_estimate_with_its_interval():
    values = np.r_[5.0, np.arange(101.0)]
    assert resampling.summary(values) == {"value": 5.0, "low": 2.5, "high": 97.5}
