"""Returned signal, sharing between hemispheres, strength and pattern (Figures 1F, 2F and 3B)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from remnant import config, report, resampling, sessions, shared_state


def measure(path):
    return shared_state.measure(sessions.load(path))


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    mice = [m["mouse"] for m in measured]
    pooled = shared_state.pool(measured, resampling.bootstrap_weights(mice))
    results = {"recordings, mice": [len(measured), len(set(mice))]}
    results |= {name: resampling.summary(values) for name, values in pooled.items()}
    results["difference from the light"] = resampling.summary(
        pooled["returned signal"] - pooled["signal during the light"]
    )
    report.save("returned_state", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
