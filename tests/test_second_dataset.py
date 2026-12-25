"""Second dataset: areas, kept signal and reading of the trial table."""

import numpy as np
import pytest

from remnant import areas, config, kept_signal, second_dataset


def simulated_recording(kept, seed=0, trials=300, neurons=60):
    """Midbrain neurons whose left/right signal falls to `kept` on bilaterally silenced trials."""
    rng = np.random.default_rng(seed)
    side = rng.integers(0, 2, trials)
    light = np.where(rng.random(trials) < 0.3, config.BOTH, config.CONTROL)
    edges = np.arange(-3.0, 4.0 + 1e-9, 0.05)
    preference = rng.choice([-1, 1], neurons) * 0.25
    size = np.where(light == config.BOTH, kept, 1.0) * (2 * side - 1)
    rate = 1 + size[:, None, None] * preference[None, :, None] * np.ones(len(edges) - 1)
    return second_dataset.Recording(
        name="sub-0_1",
        instructed_right=side,
        outcome=np.where(rng.random(trials) < 0.9, "hit", "miss"),
        excluded=np.zeros(trials, bool),
        light=light,
        light_onset=np.where(light > 0, -0.5, np.nan),
        light_duration=np.where(light > 0, 0.5, np.nan),
        counts=rng.poisson(rate).astype(np.uint8),
        edges=edges,
        area=np.full(neurons, "Midbrain"),
    )


@pytest.mark.parametrize("kept", [0.0, 0.4, 1.0])
def test_kept_share_is_recovered(kept):
    measured = [kept_signal.measure(simulated_recording(kept, seed)) for seed in range(4)]
    values = np.mean([m["areas"]["Midbrain"] for m in measured], 0)
    assert values[1] / values[0] == pytest.approx(kept, abs=0.12)


def test_too_few_silenced_trials():
    recording = simulated_recording(0.4)
    recording.light[:] = config.CONTROL
    assert kept_signal.measure(recording) is None


@pytest.mark.parametrize(
    "annotation, target, group",
    [
        ("Secondary motor area, layer 5", "left ALM", "ALM"),
        ("Secondary motor area, layer 5", "left Striatum", None),
        ("Midbrain reticular nucleus", "left Midbrain", "Midbrain"),
        ("Ventral anterior-lateral complex of the thalamus", "left Thalamus", "Thalamus"),
        ("Hypothalamus", "left Thalamus", None),
        ("fiber tracts", "left ALM", None),
    ],
)
def test_groups_of_areas(annotation, target, group):
    assert areas.group_of(annotation, target) == group


def test_later_licks_are_corrected_for_the_instruction():
    recording = simulated_recording(0.4)
    choices = second_dataset.choices(recording)
    corrected = second_dataset.lick_beyond_instruction(choices)
    for side in (-1, 1):
        assert corrected[choices.instructed == side].mean() == pytest.approx(0, abs=1e-9)
