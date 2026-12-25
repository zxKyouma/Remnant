"""Main results on trials where the order of the sides gave no clue (Note S7, Table S3)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import choice_regression as regression
from remnant import choices, config, report, resampling, sessions, shared_state
from remnant.trial_order import (
    after_two_different_sides,
    after_two_same_sides,
    run_lengths,
    share_of_repeats,
)

LONGEST_COMMON_RUN = 2


def measure(path):
    session = sessions.load(path)
    return shared_state.measure(session, among=after_two_different_sides(session.instructed_right))


def order_of_sides(recordings):
    runs = np.concatenate([run_lengths(r.instructed) for r in recordings])
    return {
        "share of trials with the side of the trial before": float(
            np.mean([share_of_repeats(r.instructed) for r in recordings])
        ),
        "runs longer than two trials, percent": 100 * float(np.mean(runs > LONGEST_COMMON_RUN)),
    }


def state_without_a_clue(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    mice = [m["mouse"] for m in measured]
    pooled = shared_state.pool(measured, resampling.bootstrap_weights(mice))
    results = {"no clue, recordings and mice": [len(measured), len(set(mice))]}
    for name in ("returned signal", "shared fraction", "strength"):
        results[f"no clue, {name}"] = resampling.summary(pooled[name])
    return results


def performance_with_a_clue(recordings, draws):
    """Percent correct after two trials with the same side minus that after two different sides."""
    results = {}
    for name, light in (("control", config.CONTROL), ("both silenced", config.BOTH)):
        percent = [
            choices.percent(
                recordings,
                draws,
                lambda r: r.correct,
                lambda r, light=light, order=order: (
                    r.included & (r.light == light) & order(r.instructed)
                ),
            )
            for order in (after_two_same_sides, after_two_different_sides)
        ]
        results[f"difference in percent correct, {name}"] = resampling.summary(
            percent[0] - percent[1]
        )
    return results


def main(group):
    recordings = choices.load_choices(group)
    draws = resampling.bootstrap_weights(choices.mice(recordings))
    sums = regression.regression_sums(
        recordings, among=lambda r: after_two_different_sides(r.instructed)
    )
    weights = regression.regression_weights(sums, draws)
    results = order_of_sides(recordings) | state_without_a_clue(group)
    results["no clue, increase in the weight of the previous lick"] = resampling.summary(
        regression.increase(weights)
    )
    results |= performance_with_a_clue(recordings, draws)
    report.save("trial_order", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
