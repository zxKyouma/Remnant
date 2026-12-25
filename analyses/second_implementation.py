"""Correlation of predicted and actual performance in a separately written analysis (Note S2)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, report, resampling, second_implementation, sessions

SEED = second_implementation.SEED
DIVISIONS = 20
DIVISIONS_EARLY = 8
DIVISIONS_HALVES = 4
REPEATS_HALVES = 8
DRAWS_EARLY = 600


def measure(numbered_path):
    """The recording with all silenced trials, late and early, and with halves of them, late."""
    number, path = numbered_path
    session = sessions.load(path)
    late, early = (
        second_implementation.Recording(session, window)
        for window in (config.LATE_DELAY, second_implementation.EARLY)
    )
    if not late.large_enough:
        return None

    def run(recording, divisions, *seed):
        rng = np.random.default_rng([*seed])
        return second_implementation.measure(recording, divisions, rng)

    halves = []
    for repeat in range(REPEATS_HALVES):
        rng = np.random.default_rng([repeat, number])
        halves.append(
            [
                run(half, DIVISIONS_HALVES, repeat, number, 1)
                for half in second_implementation.split_silenced_trials(late, rng)
            ]
        )
    return (
        run(late, DIVISIONS, SEED, number),
        run(early, DIVISIONS_EARLY, SEED, number),
        halves,
    )


def main(group):
    numbered = list(enumerate(sessions.recordings(group)))
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, numbered) if m is not None]
    late = [m[0] for m in measured]
    early = [m[1] for m in measured]
    mice = second_implementation.recordings_of_each_mouse(late)
    repeats = [
        second_implementation.correlations_of_halves(
            [[m[2][repeat][half] for m in measured] for half in (0, 1)]
        )
        for repeat in range(REPEATS_HALVES)
    ]
    results = {
        "recordings": len(late),
        "mice": len(mice),
        "correlation": resampling.summary(
            second_implementation.correlation_draws(late, config.BOOTSTRAPS)
        ),
        "correlation, signal 0.2 to 0.5 s after the light": resampling.summary(
            second_implementation.correlation_draws(early, DRAWS_EARLY)
        ),
        "correlation, separate trials for signal and choices": float(
            second_implementation.corrected_for_trial_number(*np.mean(repeats, 0))
        ),
        "correlation, size of the signal alone": float(
            second_implementation.correlation(late, mice, signal="signal")
        ),
    }
    report.save("second_implementation", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
