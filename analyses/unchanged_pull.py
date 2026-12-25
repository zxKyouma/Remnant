"""Expected effect of the previous choice after silencing if its pull did not change (Note S5).

This is the version based on the signal in ALM. The versions based on the choices alone are in
analyses/previous_choice.py.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

from remnant import config, report, resampling, sessions, unchanged_pull


def measure(path):
    return unchanged_pull.measure(sessions.load(path))


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    results = {"recordings": len(measured), "mice": len({m["mouse"] for m in measured})}
    for name, values in unchanged_pull.pool(measured).items():
        results[name] = resampling.summary(values)
    report.save("unchanged_pull", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
