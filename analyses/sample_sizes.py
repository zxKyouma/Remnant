"""Samples of the analyses of single-trial signals (Table S4) and the signal of single mice.

Needs the results of analyses/single_trial_scores.py.
"""

import argparse

import numpy as np

from remnant import config, report, sessions, single_trials

SIGNAL = single_trials.CONTROL_AXIS + single_trials.LATE


def recordings_and_mice(scores):
    return [len(scores), len({s["mouse"] for s in scores})]


def average_signals(scores):
    """Average signal toward the instructed side on control and silenced trials of each mouse."""
    averages = {}
    for mouse in sorted({s["mouse"] for s in scores}):
        own = [s for s in scores if s["mouse"] == mouse]
        signal = np.concatenate(
            [
                single_trials.scale(s, SIGNAL).mean(0) * single_trials.toward_instructed(s)
                for s in own
            ]
        )
        light = np.concatenate([s["light"] for s in own])
        averages[mouse] = [
            float(signal[light == condition].mean()) for condition in (config.CONTROL, config.BOTH)
        ]
    return averages


def main(group):
    scores = list(single_trials.load_group(sessions.recordings(group)).values())
    separation = np.array([single_trials.separation(s, SIGNAL).min() for s in scores])
    any_signal = [s for s, d in zip(scores, separation) if d > 0]
    clear = [s for s, d in zip(scores, separation) if d >= single_trials.MIN_SEPARATION]
    averages = average_signals(clear)
    lower = sum(silenced < control for control, silenced in averages.values())
    report.save(
        "sample_sizes",
        group,
        {
            "strength over time, recordings and mice": recordings_and_mice(any_signal),
            "graded and full states, recordings and mice": recordings_and_mice(clear),
            "mice with a lower average signal after silencing": [lower, len(averages)],
            "average signal of each mouse, control and silenced": averages,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
