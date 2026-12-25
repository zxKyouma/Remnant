"""Strength of the state at three times after the light (Figure 3G)."""

import argparse

import numpy as np

from remnant import report, resampling, sessions, single_trials, strength_over_time


def main(group):
    loaded = list(single_trials.load_group(sessions.recordings(group)).values())
    mice = [scores["mouse"] for scores in loaded]
    draws = resampling.bootstrap_weights(mice, strength_over_time.DRAWS)
    weights = np.array([strength_over_time.recording_weight(scores) for scores in loaded])
    strength = {}
    for window in strength_over_time.WINDOWS:
        moments = np.array([strength_over_time.moments(scores, window) for scores in loaded])
        strength[window] = strength_over_time.strength(moments, weights, draws)
    first, _, last = strength_over_time.WINDOWS
    results = {
        "recordings and mice": [len(loaded), len(set(mice))],
        "window centers": list(strength_over_time.CENTERS),
        "strength": [resampling.summary(values) for values in strength.values()],
        "rise": resampling.summary(strength[last] - strength[first]),
    }
    report.save("strength_over_time", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
