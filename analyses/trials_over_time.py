"""All single trials over time: ordered by the left ALM (Figure 2D) and as densities (Figure 3H).

Uses the results of signal_over_time for Figure 2D.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde

from remnant import config, moving_axis, report, sessions

ROWS = 100
"""Rows of Figure 2D, each the average of 1% of the trials."""

SIGNAL_VALUES = np.linspace(-2, 3, 260)
KERNEL_WIDTH = 0.18
"""Width of the smoothing kernel, in standard deviations of the trials."""
OUTLIER = 12.0
SMOOTHED_RANGE = (-3.5, 4.5)

# Seconds from delay onset. The Go cue comes at 1.7 s.
END_OF_DELAY = (1.35, 1.65)
AFTER_GO = (2.0, 2.3)


def rows_ordered_by_left(signal, time):
    """Rows of trials ordered by the late signal in the left ALM, hemispheres x rows x times."""
    order = np.argsort(signal[0][:, time > config.LATE_DELAY[0]].mean(1))
    rows = [[own[trials].mean(0) for trials in np.array_split(order, ROWS)] for own in signal]
    return gaussian_filter1d(np.array(rows), 1, axis=2)


def density_over_time(signal):
    """Density of trials, signal values x times."""
    columns = []
    for values in signal.T:
        kept = np.clip(values[np.abs(values) < OUTLIER], *SMOOTHED_RANGE)
        columns.append(gaussian_kde(kept, KERNEL_WIDTH)(SIGNAL_VALUES))
    return np.array(columns).T


def measure(path):
    return moving_axis.signal_over_time(sessions.load(path))


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    control, silenced = (
        np.concatenate([m[trials] for m in measured]) for trials in ("control", "silenced")
    )
    with np.load(config.RESULTS / f"signal_over_time_{group}.npz") as file:
        time = file["time"]
        rows = {name: rows_ordered_by_left(file[name], time) for name in ("control", "silenced")}

    results = {
        "recordings, mice, control and silenced trials": [
            len(measured),
            len({m["mouse"] for m in measured}),
            len(control),
            len(silenced),
        ],
        "median silenced trial, end of the delay and after the Go cue": [
            float(np.median(moving_axis.average_over(silenced, window)))
            for window in (END_OF_DELAY, AFTER_GO)
        ],
    }
    report.save("trials_over_time", group, results)
    np.savez_compressed(
        config.RESULTS / f"trials_over_time_{group}.npz",
        time=time,
        control_rows=rows["control"],
        silenced_rows=rows["silenced"],
        window_centers=moving_axis.CENTERS,
        signal_values=SIGNAL_VALUES,
        control_density=density_over_time(control),
        silenced_density=density_over_time(silenced),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
