"""Relation of the signal to the side of the lick among trials with the same instruction."""

import argparse

import numpy as np

from remnant import config, report, resampling, separation, sessions, single_trials

DRAWS = 3000


def pairs(scores, light):
    signal = single_trials.scale(scores, single_trials.CONTROL_AXIS + single_trials.LATE).mean(0)
    instructed_right = scores["instructed_right"]
    lick_right = np.where(scores["correct"], instructed_right, 1 - instructed_right) == 1
    own = scores["light"] == light
    return separation.ordered_pairs(signal[own], lick_right[own], instructed_right[own])


def main(group):
    loaded = list(single_trials.load_group(sessions.recordings(group)).values())
    mice = [scores["mouse"] for scores in loaded]
    draws = resampling.bootstrap_weights(mice, DRAWS)
    results = {"recordings and mice": [len(loaded), len(set(mice))]}
    for trials, light in (("control", config.CONTROL), ("silenced", config.BOTH)):
        larger, all_pairs = (draws @ np.array([pairs(scores, light) for scores in loaded])).T
        results[f"area, {trials}"] = resampling.summary(larger / all_pairs)
    report.save("signal_and_lick", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
