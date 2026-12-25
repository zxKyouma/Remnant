"""Slow changes in side preference as a source of the increase (Note S3).

Weight of later licks, the regression with slow waves in place of a straight line, and simulated
mice whose preference drifts without any influence of the previous choice.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from remnant import choice_regression as regression
from remnant import choices, config, report, resampling, side_lean

STUDIES_PER_DRIFT = 60
SHORT_BOOTSTRAP = 400


def drifting_study(recordings, study):
    drift, seed = study
    simulated = side_lean.mice_with_drift(recordings, drift, seed)
    return side_lean.outcome(simulated, SHORT_BOOTSTRAP)


def main(group):
    recordings = choices.load_choices(group)
    draws = resampling.bootstrap_weights(choices.mice(recordings))
    weights = regression.regression_weights(regression.regression_sums(recordings), draws)
    later = regression.weight_of_later_licks(weights[: SHORT_BOOTSTRAP + 1])
    results = {"weight of later licks": resampling.summary(later)}

    sums = regression.regression_sums(recordings, trend=regression.slow_waves)
    weights = regression.regression_weights(sums, draws)
    results["increase with slow waves"] = resampling.summary(regression.increase(weights))

    studies = [(d, seed) for d in side_lean.DRIFTS for seed in range(STUDIES_PER_DRIFT)]
    with ProcessPoolExecutor(config.WORKERS) as pool:
        outcomes = list(pool.map(partial(drifting_study, recordings), studies, chunksize=6))
    increases = [outcome.increase for outcome in outcomes]
    results["simulated studies"] = len(outcomes)
    results["simulated, average increase"] = float(np.mean(increases))
    results["simulated, largest increase"] = max(increases)
    results["simulated, lowest weight of later licks"] = min(o.later_licks for o in outcomes)
    results["simulated, studies that met the criterion"] = sum(o.met for o in outcomes)
    report.save("slow_changes", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
