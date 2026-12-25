"""Strength after silencing against a control memory of the same age, and size over all neurons."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from remnant import config, early_control, report, resampling, sessions


def measure(path):
    return early_control.measure(sessions.load(path))


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    mice = [m["mouse"] for m in measured]
    pooled = early_control.pool(measured, resampling.bootstrap_weights(mice))
    results = {"recordings": len(measured), "mice": len(set(mice))}
    results |= {name: resampling.summary(values) for name, values in pooled.items()}
    report.save("same_age_control", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
