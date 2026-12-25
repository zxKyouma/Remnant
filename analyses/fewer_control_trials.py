"""Strength of the state when the axis is learned from fewer control trials."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from remnant import config, report, resampling, sessions, shared_state

FRACTIONS = (1.0, 0.62, 0.38)


def measure(path, fraction):
    session = sessions.load(path)
    count = len(session.light)
    chosen = np.random.default_rng(count).random(count) < fraction
    return shared_state.measure(session, among=(session.light != config.CONTROL) | chosen)


def strength(group, fraction):
    paths = sessions.recordings(group)
    with ProcessPoolExecutor(config.WORKERS) as pool:
        results = pool.map(partial(measure, fraction=fraction), paths)
        measured = [m for m in results if m is not None]
    mice = [m["mouse"] for m in measured]
    pooled = shared_state.pool(measured, resampling.bootstrap_weights(mice))
    return len(measured), resampling.summary(pooled["strength"])


def main(group):
    recordings, summaries = zip(*[strength(group, fraction) for fraction in FRACTIONS])
    results = {
        "fractions": list(FRACTIONS),
        "recordings": list(recordings),
        "strength": [summary["value"] for summary in summaries],
        "low": [summary["low"] for summary in summaries],
        "high": [summary["high"] for summary in summaries],
    }
    report.save("fewer_control_trials", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
