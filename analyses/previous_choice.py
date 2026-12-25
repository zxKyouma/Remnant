"""Influence of the previous lick on the choice (Figures 5B to 5D, Table S2, Note S5)."""

import argparse

import numpy as np

from remnant import choice_regression as regression
from remnant import choices, config, report, resampling

SHUFFLES = 300
SHUFFLE_SEED = 5
LOG_ODDS_DRAWS = 400
LOG_ODDS_SEED = 1
EXAMPLE_RECORDING = "GC90_20191120"
EXAMPLE_FIRST_TRIAL = 327
EXAMPLE_LENGTH = 70
CONTROL_ONE_AND_BOTH = ((config.CONTROL,), (config.LEFT, config.RIGHT), (config.BOTH,))


def previous_trial_silenced(recording):
    return np.r_[False, recording.light[:-1] > 0]


def previous_trial_control(recording):
    return np.r_[False, recording.light[:-1] == config.CONTROL]


def previous_lick_to_instructed_side(recording):
    return recording.previous_lick == recording.instructed


def previous_lick_rewarded(recording):
    return np.r_[False, recording.correct[:-1]]


def with_previous_lick(recording):
    return recording.included & (recording.previous_lick != 0)


def silenced_with_previous_lick(recording):
    return with_previous_lick(recording) & (recording.light == config.BOTH)


def weights_of_the_regression(recordings, draws):
    """Weights of all regressors (Figures 5C and 5D), and their increase after silencing."""
    weights = regression.regression_weights(regression.regression_sums(recordings), draws)
    names = {
        "instructed side": regression.INSTRUCTED_SIDE,
        "licks 4 to 8 back": regression.FOUR_TO_EIGHT_BACK,
        "lick 3 back": regression.THREE_BACK,
        "lick 2 back": regression.TWO_BACK,
        "previous lick": regression.PREVIOUS_LICK,
        "licks 2 to 6 ahead": regression.LATER_LICKS,
    }
    results = {}
    for j, condition in enumerate(("control", "both silenced")):
        for name, column in names.items():
            results[f"weight of {name}, {condition}"] = resampling.summary(weights[:, j, column])
    results["increase, both silenced"] = resampling.summary(regression.increase(weights))

    sums = regression.regression_sums(recordings, CONTROL_ONE_AND_BOTH)
    weights = regression.regression_weights(sums, draws)
    previous = weights[:, :, regression.PREVIOUS_LICK]
    results["weight of previous lick, control, one and both silenced"] = previous[0].tolist()
    results["increase, one hemisphere silenced"] = resampling.summary(
        previous[:, 1] - previous[:, 0]
    )
    return results


def weights_of_each_mouse(recordings):
    """Figure 5D, in percentage points: [control, both silenced] of each mouse."""
    names, own_recordings = choices.each_mouse(recordings)
    weights = regression.regression_weights(regression.regression_sums(recordings), own_recordings)
    instructed = weights[:, :, regression.INSTRUCTED_SIDE]
    previous = weights[:, :, regression.PREVIOUS_LICK]
    return {
        "mice with a larger weight of the previous lick": [
            int((previous[:, 1] > previous[:, 0]).sum()),
            len(names),
        ],
        "mice with a smaller weight of the instructed side": [
            int((instructed[:, 1] < instructed[:, 0]).sum()),
            len(names),
        ],
        "each mouse": {
            str(name): {
                "instructed side": instructed[i].tolist(),
                "previous lick": previous[i].tolist(),
            }
            for i, name in enumerate(names)
        },
    }


def increase_by_previous_trial(recordings, draws):
    """Increase after trials with and without light (Methods)."""
    results = {}
    for name, among in (
        ("previous trial silenced", previous_trial_silenced),
        ("previous trial control", previous_trial_control),
    ):
        weights = regression.regression_weights(
            regression.regression_sums(recordings, among=among), draws
        )
        results[f"increase, {name}"] = resampling.summary(regression.increase(weights))
    edge = slice(regression.SKIPPED_FIRST - 1, -regression.SKIPPED_LAST - 1)
    light = np.concatenate([recording.light[edge] for recording in recordings])
    results["percent of previous trials with light"] = 100 * float(np.mean(light > 0))
    return results


def percent_correct_by_previous_lick(recordings, draws):
    """Figure 5B, and the gap that an unchanged pull would give (Note S5)."""
    shares = 100 * regression.correct_by_previous_lick(
        regression.counts_by_previous_lick(recordings), draws
    )
    results = {}
    for j, condition in enumerate(("control", "both silenced")):
        for k, side in enumerate(("other", "same")):
            name = f"percent correct, previous lick to the {side} side, {condition}"
            results[name] = resampling.summary(shares[:, j, k])
    gap = shares[:, :, 1] - shares[:, :, 0]
    results["increase in the gap"] = resampling.summary(gap[:, 1] - gap[:, 0])

    counts = regression.counts_by_previous_lick(
        recordings, regression.all_trials_with_previous_lick
    )
    shares = regression.correct_by_previous_lick(counts, draws)
    observed = shares[:, 1, 1] - shares[:, 1, 0]
    expected = regression.gap_from_unchanged_pull(shares)
    results["gap, observed minus expected"] = resampling.summary(100 * (observed - expected))
    return results


def percent_correct_of_each_mouse(recordings):
    """Figure 5B: control and silenced, each [other side, same side]."""
    names, own_recordings = choices.each_mouse(recordings)
    counts = regression.counts_by_previous_lick(recordings)
    shares = 100 * regression.correct_by_previous_lick(counts, own_recordings)
    return {str(name): shares[i].tolist() for i, name in enumerate(names)}


def log_odds(recordings):
    draws = resampling.bootstrap_weights(
        choices.mice(recordings), LOG_ODDS_DRAWS, seed=LOG_ODDS_SEED
    )
    control, silenced = (
        regression.log_odds_weights(recordings, light, draws)[:, regression.PREVIOUS_LICK]
        for light in (config.CONTROL, config.BOTH)
    )
    return {
        "log-odds weight of previous lick, control and silenced": [control[0], silenced[0]],
        "increase in the log-odds weight": resampling.summary(silenced - control),
    }


def example_run(recording):
    """Trials of Figure 5A, counted from 0."""
    trials = slice(EXAMPLE_FIRST_TRIAL, EXAMPLE_FIRST_TRIAL + EXAMPLE_LENGTH)
    return {
        "recording": recording.name,
        "first trial": EXAMPLE_FIRST_TRIAL,
        "instructed": recording.instructed[trials].tolist(),
        "lick": recording.lick[trials].tolist(),
        "light": recording.light[trials].tolist(),
    }


def main(group):
    recordings = choices.load_choices(group)
    draws = resampling.bootstrap_weights(choices.mice(recordings))
    results = weights_of_the_regression(recordings, draws)

    increases = regression.shuffled_increases(
        recordings, SHUFFLES, np.random.default_rng(SHUFFLE_SEED)
    )
    as_large = (increases >= results["increase, both silenced"]["value"]).sum()
    results["p, light labels shuffled"] = [(1 + as_large) / (1 + SHUFFLES), SHUFFLES]

    results |= weights_of_each_mouse(recordings)
    results |= increase_by_previous_trial(recordings, draws)
    results |= percent_correct_by_previous_lick(recordings, draws)
    results["percent correct of each mouse"] = percent_correct_of_each_mouse(recordings)
    results |= log_odds(recordings)
    results["instructed side was that of the previous lick, percent"] = resampling.summary(
        choices.percent(recordings, draws, previous_lick_to_instructed_side, with_previous_lick)
    )
    results["previous lick rewarded, silenced trials, percent"] = resampling.summary(
        choices.percent(recordings, draws, previous_lick_rewarded, silenced_with_previous_lick)
    )
    results["spread of side lean, control and silenced"] = [
        choices.spread_of_side_lean(recordings, light) for light in (config.CONTROL, config.BOTH)
    ]
    for recording in recordings:
        if recording.name == EXAMPLE_RECORDING:
            results["example run"] = example_run(recording)
    report.save("previous_choice", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
