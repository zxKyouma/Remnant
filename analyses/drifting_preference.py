"""Does one model of the previous lick and a drifting preference avoid false increases? (Note S3)

Fits the model to simulated mice whose preference drifts over 15 trials and who are not influenced
by their previous choice. The paper uses the trials of the first group. One study takes about half
a minute on one core.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from remnant import choices, config, report, side_lean
from remnant.drifting_preference import effect_of_previous_lick

STUDIES = 60
DRIFT = 15


def increase(recordings, seed):
    """Average increase in percentage points and its 95% interval in one simulated study."""
    simulated = side_lean.mice_with_drift(recordings, DRIFT, seed)
    control, silenced = effect_of_previous_lick(simulated, seed).T
    difference = silenced - control
    return [float(difference.mean()), *np.percentile(difference, [2.5, 97.5]).tolist()]


def main(group):
    recordings = choices.load_choices(group)
    with ProcessPoolExecutor(config.WORKERS) as pool:
        increases = list(pool.map(partial(increase, recordings), range(STUDIES)))
    results = {
        "simulated studies": STUDIES,
        "studies with a false increase": sum(low > 0 for _, low, _ in increases),
        "increases": increases,
    }
    report.save("drifting_preference", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
