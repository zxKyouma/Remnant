"""Influence of the previous choice in the second dataset (Figure 5E).

"first" and "second" are the 14 mice used first and the 14 mice used for the test, "all" is both.
"""

import argparse

import numpy as np

from remnant import choice_regression, choices, report, resampling, second_dataset

CONTROL, SILENCED = 0, 1


def load(group):
    groups = ("first", "second") if group == "all" else (group,)
    paths = [path for name in groups for path in second_dataset.recordings(name, "trials")]
    return [second_dataset.choices(second_dataset.load(path)) for path in paths]


def silenced_trials(recording, lights):
    trials = choice_regression.usable_trials(recording)
    sizes = [(recording.light[trials] == light).sum() for light in lights]
    return sum(size for size in sizes if size >= choice_regression.MIN_TRIALS)


def percent_correct(recordings, lights):
    """Average of the recordings, with left and right trials weighted equally."""
    shares = []
    for recording in recordings:
        own = recording.included & np.isin(recording.light, lights)
        sides = [recording.correct[own & (recording.instructed == s)].mean() for s in (-1, 1)]
        shares.append(np.mean(sides))
    return 100 * float(np.mean(shares))


def compare(recordings, conditions):
    enough = [min(silenced_trials(r, lights) for lights in conditions) > 0 for r in recordings]
    recordings = [recording for recording, keep in zip(recordings, enough) if keep]
    sums = choice_regression.regression_sums(
        recordings, conditions, later_licks=second_dataset.lick_beyond_instruction
    )
    mice = choices.mice(recordings)
    weights = choice_regression.regression_weights(sums, resampling.bootstrap_weights(mice))
    previous = weights[:, :, choice_regression.PREVIOUS_LICK]
    return {
        "increase": resampling.summary(choice_regression.increase(weights)),
        "control weight": resampling.summary(previous[:, CONTROL]),
        "silenced weight": resampling.summary(previous[:, SILENCED]),
        "weight of later licks, control": float(weights[0, CONTROL, choice_regression.LATER_LICKS]),
        "recordings, mice, silenced trials": [
            len(recordings),
            len(set(mice)),
            int(sum(silenced_trials(r, conditions[SILENCED]) for r in recordings)),
        ],
        "percent correct, control and silenced": [
            percent_correct(recordings, lights) for lights in conditions
        ],
    }


def main(group):
    recordings = load(group)
    late, any_time = second_dataset.CONDITIONS.values()
    results = compare(recordings, late)
    results["any light on both hemispheres"] = compare(recordings, any_time)
    report.save("second_dataset_choices", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second", "all"])
    main(parser.parse_args().group)
