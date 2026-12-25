"""Single neurons, firing, decoder and signal over time on a simulated recording."""

import numpy as np
import pytest
from test_core import simulated_session

from remnant import (
    author_labels,
    config,
    decoding,
    firing,
    neurons,
    published_selectivity,
    signal_over_time,
)
from remnant.over_time import within

RETURNED = 0.5


@pytest.fixture(scope="module")
def session():
    return simulated_session(RETURNED)


def test_side_preference_is_lost_and_partly_returns(session):
    measured = neurons.side_preference(session)
    selective = np.abs(measured["late_t"]) > neurons.SELECTIVE
    late = within(measured["time"], config.LATE_DELAY)
    light = within(measured["time"], neurons.LIGHT_WINDOW)
    control = measured["control"][selective][:, late].mean()
    silenced = measured["silenced"][selective]
    assert control > 0.3
    assert silenced[:, late].mean() / control == pytest.approx(RETURNED, abs=0.15)
    assert silenced[:, light].mean() == pytest.approx(0, abs=0.05)


def test_published_selectivity_gives_the_same_share(session):
    measured = published_selectivity.selectivity(session)
    control, silenced = (measured[name].sum(0) for name in ("control", "silenced"))
    during, late = silenced / control
    assert during == pytest.approx(0, abs=0.1)
    assert late == pytest.approx(RETURNED, abs=0.15)


def test_firing_returns_in_full(session):
    rates = firing.control_and_silenced(session, session.neurons)
    ratios = {
        name: firing.silenced_over_control([values], [1], np.ones((1, 1)))[0]
        for name, values in rates.items()
    }
    assert ratios["late"] == pytest.approx(1, abs=0.03)
    assert ratios["light"] == pytest.approx(1 / 15, abs=0.03)


def test_roc_area():
    is_right = np.array([True, True, False, False])
    values = np.array([[3, 0, 1], [2, 0, 4], [1, 0, 2], [0, 0, 3]])
    assert decoding.roc_area(values, is_right).tolist() == [1, 0.5, 0.5]


def test_decoder_fails_only_during_the_light(session):
    measured = decoding.decode_over_time(session)
    late = within(measured["time"], config.LATE_DELAY)
    light = within(measured["time"], decoding.TESTED_IN_LIGHT)
    control, silenced = (area[late] for area in measured["area"])
    assert control[:, late].mean() > 0.9
    assert silenced[:, light].mean() == pytest.approx(0.5, abs=0.05)
    assert 0.6 < silenced[:, late].mean() < control[:, late].mean()


def test_average_signal_over_time(session):
    measured = [signal_over_time.average_signal(session)]
    late = signal_over_time.WINDOW_STARTS > 1.25
    light = within(signal_over_time.WINDOW_STARTS, (0, 0.7))
    control, silenced = (
        signal_over_time.share_of_control(measured, name, np.ones((1, 1)))[0]
        for name in ("control", "silenced")
    )
    assert control[late].mean() == pytest.approx(1, abs=0.1)
    assert silenced[late].mean() == pytest.approx(RETURNED, abs=0.15)
    assert silenced[light].mean() == pytest.approx(0, abs=0.1)


def test_signal_on_single_trials(session):
    measured = signal_over_time.single_trial_signal(session)
    late = within(measured["time"], config.LATE_DELAY)
    toward = 2 * measured["instructed_right"] - 1
    signal = measured["signal"][:, :, late].mean((0, 2)) * toward
    assert signal[measured["control"]].mean() == pytest.approx(1, abs=0.1)
    assert signal[measured["silenced"]].mean() == pytest.approx(RETURNED, abs=0.15)


def test_labels_follow_the_order_of_the_neurons(session, tmp_path, monkeypatch):
    count = session.counts.shape[1]
    rows = []
    for i in reversed(range(count)):
        hemisphere = "left" if i < 20 else "right"
        cell_type = "pyramidal" if i % 4 else "FS"
        rows.append(f"{session.name},{i},{hemisphere},{cell_type},{i % 3}")
    file = tmp_path / "labels.csv"
    file.write_text("\n".join(["recording,neuron,hemisphere,cell_type,quality", *rows]))
    monkeypatch.setattr(author_labels, "FILE", file)
    author_labels.rows_by_recording.cache_clear()
    labels = author_labels.load_labels(session)
    author_labels.rows_by_recording.cache_clear()
    neuron = np.arange(count)
    assert (labels["right_hemisphere"] == (neuron >= 20)).all()
    assert (labels["pyramidal"] == (neuron % 4 > 0)).all()
    assert (labels["good_quality"] == (neuron % 3 == 1)).all()


def test_missing_labels_raise_an_error(session):
    with pytest.raises(ValueError, match="No labels for GC0_1"):
        author_labels.load_labels(session)
