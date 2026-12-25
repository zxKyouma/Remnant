"""Return of selectivity as measured by Chen et al. (2021) (Note S4)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, published_selectivity, report, resampling, sessions


def measure(path):
    return published_selectivity.selectivity(sessions.load(path))


def share_of_control(measured, chosen, weights):
    """Selectivity on silenced trials over control trials, draws x windows, over chosen neurons."""
    control, silenced = (
        np.array([m[name][keep].sum(0) for m, keep in zip(measured, chosen)])
        for name in ("control", "silenced")
    )
    return (weights @ silenced) / (weights @ control)


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    mice = [m["mouse"] for m in measured]
    weights = resampling.bootstrap_weights(mice, seed=1)
    results = {"recordings and mice": [len(measured), len(set(mice))]}
    for kind, chosen in {
        "all neurons": [np.ones(len(m["selective"]), bool) for m in measured],
        "selective neurons": [m["selective"] for m in measured],
    }.items():
        results[f"{kind}, number"] = int(sum(keep.sum() for keep in chosen))
        share = share_of_control(measured, chosen, weights)
        for i, window in enumerate(published_selectivity.WINDOWS):
            results[f"{kind}, {window}"] = resampling.summary(share[:, i])
    report.save("published_selectivity", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
