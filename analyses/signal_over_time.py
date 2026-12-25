"""Left/right signal over time: averages (Figure 1F) and single trials (Figures 1E, 2C and 2D)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, example_trials, report, resampling, sessions, signal_over_time

CONDITIONS = ("control", "silenced")


def measure(path):
    session = sessions.load(path)
    return signal_over_time.average_signal(session), signal_over_time.single_trial_signal(session)


def recordings_and_mice(measured):
    return [len(measured), len({m["mouse"] for m in measured})]


def average_signals(measured):
    """Average signal over time with its interval, and the signal of each mouse."""
    mice = np.array([m["mouse"] for m in measured])
    weights = resampling.bootstrap_weights(mice)
    own = np.array([mice == mouse for mouse in np.unique(mice)], float)
    centers = signal_over_time.WINDOW_STARTS + signal_over_time.WINDOW_WIDTH / 2
    arrays = {"window_centers": centers}
    for condition in CONDITIONS:
        draws = signal_over_time.share_of_control(measured, condition, weights)
        arrays[f"average_{condition}"] = draws[0]
        arrays[f"interval_{condition}"] = np.percentile(draws[1:], [2.5, 97.5], axis=0)
        arrays[f"mice_{condition}"] = signal_over_time.share_of_control(measured, condition, own)
    return arrays


def single_trials(measured):
    """Signal on all trials of all recordings, and whether the instructed side was right."""
    arrays = {"time": measured[0]["time"]}
    for condition in CONDITIONS:
        signal = np.concatenate([m["signal"][:, m[condition]] for m in measured], axis=1)
        right = np.concatenate([m["instructed_right"][m[condition]] for m in measured])
        arrays[condition] = signal.astype(np.float32)
        arrays[f"{condition}_right"] = right == 1
    return arrays


def distributions(trials):
    """Distribution of the signal averaged over the hemispheres."""
    arrays = {}
    for condition in CONDITIONS:
        shown = signal_over_time.distribution(
            trials[condition].mean(0), trials[f"{condition}_right"], trials["time"]
        )
        arrays |= {f"{name}_{condition}": values for name, values in shown.items()}
    return arrays


def save_example(trials, group):
    """Saves the spikes of Figure 2C. Returns the numbers of neurons in all, left and right."""
    clearest = example_trials.clearest_recording(trials)
    path = next(p for p in sessions.recordings(group) if p.stem == clearest["recording"])
    session = sessions.load(path)
    chosen = example_trials.median_right_trials(session, clearest)
    neurons, in_right = example_trials.neurons_by_preference(session)
    np.savez_compressed(
        config.RESULTS / f"example_trials_{group}.npz",
        spikes=session.counts[chosen][:, neurons],
        in_right_hemisphere=in_right,
    )
    return [len(neurons), int((~in_right).sum()), int(in_right.sum())]


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        averages, trials = zip(*pool.map(measure, sessions.recordings(group)))
    averages = [m for m in averages if m is not None]
    clear = signal_over_time.MIN_SEPARATION
    trials = [m for m in trials if m is not None and m["separation"] >= clear]
    arrays = single_trials(trials)
    results = {
        "average signal, recordings and mice": recordings_and_mice(averages),
        "single trials, recordings and mice": recordings_and_mice(trials),
        "single trials, control": len(arrays["control_right"]),
        "single trials, silenced": len(arrays["silenced_right"]),
        "example trials, neurons in all, left and right": save_example(trials, group),
    }
    report.save("signal_over_time", group, results)
    arrays |= average_signals(averages) | distributions(arrays)
    np.savez_compressed(config.RESULTS / f"signal_over_time_{group}.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
