"""P values of the returned signal, sharing and relation with performance, from shuffled data.

Uses the results of single_trial_scores and performance_link.
"""

import argparse
import json

import numpy as np

from remnant import config, report, sessions, shuffles, single_trials


def test(observed, shuffled):
    low, high = np.percentile(shuffled, [2.5, 97.5])
    return {
        "observed": float(observed),
        "middle 95% of shuffles": [float(low), float(high)],
        "p, shuffles": [shuffles.p_value(observed, shuffled), len(shuffled)],
    }


def signal_tests(paths):
    recordings = list(single_trials.load_group(paths).values())
    return {
        name: test(*shuffle(recordings, np.random.default_rng(shuffles.SEED)))
        for name, shuffle in (
            ("returned signal", shuffles.shuffle_instructed_sides),
            ("covariance between hemispheres", shuffles.shuffle_right_hemisphere),
        )
    }


def performance_tests(group):
    path = config.RESULTS / f"performance_link_{group}.json"
    values = json.loads(path.read_text())["values of each mouse"]
    trials = np.array(values["silenced trials"])
    rng = np.random.default_rng(shuffles.SEED)
    orders = [rng.permutation(len(trials)) for _ in range(shuffles.SHUFFLES)]
    return {
        f"correlation of performance{suffix}": test(
            *shuffles.shuffle_performance_between_mice(
                np.array(values[f"predicted{suffix}"]),
                np.array(values[f"actual{suffix}"]),
                trials,
                orders,
            )
        )
        for suffix in ("", " beyond control")
    }


def main(group):
    results = signal_tests(sessions.recordings(group)) | performance_tests(group)
    report.save("shuffle_tests", group, results)
    for name, result in results.items():
        p, count = result["p, shuffles"]
        print(f"  {name}: {result['observed']:.3f}, p = {p:.3f} ({count} shuffles)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
