"""Separation of single left and right trials before, during and after the light (Figure 1G)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, report, resampling, separation, sessions


def measure(path):
    session = sessions.load(path)
    return session.mouse, separation.areas_over_time(session)


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m[1] is not None]
    mice = [mouse for mouse, _ in measured]
    areas = separation.average_over_mice(np.array([a for _, a in measured]), mice)
    results = {"recordings and mice": [len(measured), len(set(mice))]}
    for row, trials in enumerate(("control", "silenced")):
        for column, window in enumerate(separation.WINDOWS):
            results[f"{trials}, {window}"] = resampling.summary(areas[:, row, column])
    report.save("separation_over_time", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
