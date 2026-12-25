"""Rank correlation between hemispheres, as recorded and with noise removed (Figure 2G)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from remnant import config, hemisphere_agreement, report, resampling, sessions


def measure(path):
    return hemisphere_agreement.measure(sessions.load(path))


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    mice = [m["mouse"] for m in measured]
    pooled = hemisphere_agreement.pool(measured, resampling.bootstrap_weights(mice))
    results = {"recordings and mice": [len(measured), len(set(mice))]}
    results |= {name: resampling.summary(values) for name, values in pooled.items()}
    report.save("hemisphere_agreement", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
