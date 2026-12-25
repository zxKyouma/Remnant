"""A strong state on some trials against a graded state on all, before and after the Go cue."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from remnant import config, mixtures, report, sessions, single_trials


def main(group):
    loaded = list(single_trials.load_group(sessions.recordings(group)).values())
    rng = np.random.default_rng(0)
    results = {}
    with ProcessPoolExecutor(config.WORKERS) as pool:
        for window in mixtures.WINDOWS:
            fits = pool.map(partial(mixtures.fit, window=window), loaded)
            results[window] = mixtures.compare([f for f in fits if f is not None], rng)
    report.save("mixtures", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
