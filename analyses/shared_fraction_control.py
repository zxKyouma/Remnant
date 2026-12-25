"""Shared fraction on control and silenced trials, both calculated in the same way (Figure 2F).

Both kinds of trials are read along the same axes, and each recording has the same weight for both,
its number of silenced trials.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, early_control, report, resampling, sessions


def measure(path):
    return early_control.measure(sessions.load(path))


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    mice = [m["mouse"] for m in measured]
    draws = resampling.bootstrap_weights(mice)
    draws = draws * np.array([m["silenced_trials"] for m in measured])
    state = np.einsum("dr,rtc->dtc", draws, np.array([m["state"] for m in measured]))
    between, within = state[:, :, 0], state[:, :, 2]
    control, _, silenced = (between / np.maximum(within, 1e-9)).T
    results = {
        "recordings and mice": [len(measured), len(set(mice))],
        "control": resampling.summary(control),
        "silenced": resampling.summary(silenced),
    }
    report.save("shared_fraction_control", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
