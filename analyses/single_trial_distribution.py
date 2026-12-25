"""Signals on single trials late in the delay, and the distribution expected under each model.

Gives the values of Figures 2B, 2E, 3C and 3D.
"""

import argparse

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from remnant import config, report, sessions, simulated_states, single_trials

EDGES = np.linspace(-3, 4, 57)
SIMULATIONS = 150
SEED = 1
SMOOTHING = 1.5
"""Of the difference between recorded and expected densities, in bins."""

MAP_EDGES = np.linspace(-2.75, 2.75, 112)
MAP_LIMIT = 1.75
MAP_SMOOTHING = 2.6

MODELS = ("graded", "full or absent", "full, wrong or absent")

EXAMPLES = 3
EXAMPLE_MIN_SILENCED = 40


def density(signal):
    """Density of trials in each bin. Values beyond the first and last bin are counted there."""
    inside = np.clip(signal, EDGES[0] + 1e-6, EDGES[-1] - 1e-6)
    return np.histogram(inside, EDGES, density=True)[0]


def density_map(signal):
    """Smoothed number of trials by signal in the left (columns) and right (rows) ALM."""
    counts = np.histogram2d(signal[1], signal[0], bins=MAP_EDGES)[0]
    centers = (MAP_EDGES[1:] + MAP_EDGES[:-1]) / 2
    shown = np.abs(centers) <= MAP_LIMIT
    return gaussian_filter(counts, MAP_SMOOTHING)[np.ix_(shown, shown)]


def expected_densities(recordings):
    """Density of the average of the two hemispheres in trials simulated from each model."""
    rng = np.random.default_rng(SEED)
    densities = []
    for model in MODELS:
        simulate = simulated_states.MODELS[model]
        simulated = [simulate(r, rng).mean(0) for _ in range(SIMULATIONS) for r in recordings]
        densities.append(density(np.concatenate(simulated)))
    return np.array(densities)


def example_recordings(loaded):
    """Scores of the recordings that separate control trials best, one from each mouse."""
    axis = single_trials.CONTROL_AXIS + single_trials.LATE
    enough = [
        scores
        for scores in loaded.values()
        if np.sum(scores["light"] == config.BOTH) >= EXAMPLE_MIN_SILENCED
    ]
    best_first = sorted(enough, key=lambda s: -min(single_trials.separation(s, axis)))
    chosen = {}
    for scores in best_first:
        chosen.setdefault(scores["mouse"], scores)
    return list(chosen.values())[:EXAMPLES]


def main(group):
    loaded = single_trials.load_group(sessions.recordings(group))
    recordings = simulated_states.readable_recordings(loaded)
    mice = np.unique([r.mouse for r in recordings])
    arrays = {"edges": EDGES, "expected": expected_densities(recordings)}
    signals = {}
    for trials in ("control", "silenced"):
        signals[trials] = np.concatenate([getattr(r, trials) for r in recordings], axis=1)
        counts = [getattr(r, trials).shape[1] for r in recordings]
        arrays[trials] = signals[trials]
        arrays[f"{trials}_map"] = density_map(signals[trials])
        arrays[f"{trials}_mouse"] = np.repeat([r.mouse for r in recordings], counts)
    arrays["recorded"] = density(signals["silenced"].mean(0))
    arrays["recorded_minus_expected"] = gaussian_filter1d(
        arrays["recorded"], SMOOTHING
    ) - gaussian_filter1d(arrays["expected"], SMOOTHING, axis=1)

    axis = single_trials.CONTROL_AXIS + single_trials.LATE
    for i, scores in enumerate(example_recordings(loaded)):
        arrays[f"example{i}_signal"] = single_trials.scale(scores, axis)
        arrays[f"example{i}_light"] = scores["light"]
        arrays[f"example{i}_instructed_right"] = scores["instructed_right"]

    weaker = [
        signals["silenced"].mean(0)[arrays["silenced_mouse"] == mouse].mean()
        < signals["control"].mean(0)[arrays["control_mouse"] == mouse].mean()
        for mouse in mice
    ]
    results = {
        "recordings and mice": [len(recordings), len(mice)],
        "silenced trials": signals["silenced"].shape[1],
        "mice with a weaker average after silencing": [int(sum(weaker)), len(mice)],
    }
    report.save("single_trial_distribution", group, results)
    np.savez(config.RESULTS / f"single_trial_distribution_{group}.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
