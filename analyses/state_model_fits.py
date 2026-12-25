"""Fits the three models of the state to recorded and simulated trials of each recording.

This is the slowest analysis (about 2 s for each recording and core). `--share 2/8` runs the second
of eight parts.
"""

import argparse
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, sessions, simulated_states, single_trials, state_models

FOLDER = config.RESULTS / "state_model_fits"

SIMULATIONS = 80
"""Datasets simulated from each model in each recording. The random numbers depend on it."""


def signals_along_joint_axis(scores):
    """Silenced trials and variance of a full state along the axis from both kinds of trials."""
    axis = single_trials.JOINT_AXIS + single_trials.LATE
    if not simulated_states.is_readable(scores, axis):
        return None
    signal = single_trials.scale(scores, axis)
    toward_instructed = signal * single_trials.toward_instructed(scores)
    silenced = scores["light"] == config.BOTH
    return toward_instructed[:, silenced], simulated_states.full_state_variance(signal, scores)


def fit(recording):
    """Saves log likelihoods relative to the graded model: full or absent; full, wrong or absent."""
    variance = recording.full_variance
    fits = {
        "mouse": recording.mouse,
        "trials": recording.trials,
        "silenced": state_models.compare(recording.silenced, variance),
        "control": state_models.compare(recording.control, variance),
    }
    joint = signals_along_joint_axis(single_trials.load_scores(recording.name))
    fits["joint axis"] = [np.nan, np.nan] if joint is None else state_models.compare(*joint)
    rng = np.random.default_rng(zlib.crc32(recording.name.encode()))
    for model, simulate in simulated_states.MODELS.items():
        fits[f"simulated {model}"] = [
            state_models.compare(simulate(recording, rng), variance) for _ in range(SIMULATIONS)
        ]
    np.savez(FOLDER / f"{recording.name}.npz", **fits)
    print(recording.name, flush=True)


def main(group, share):
    part, parts = (int(number) for number in share.split("/"))
    loaded = single_trials.load_group(sessions.recordings(group))
    recordings = simulated_states.readable_recordings(loaded)[part - 1 :: parts]
    FOLDER.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(config.WORKERS) as pool:
        list(pool.map(fit, recordings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    parser.add_argument("--share", default="1/1", help="part of the recordings, for example 2/8")
    arguments = parser.parse_args()
    main(arguments.group, arguments.share)
