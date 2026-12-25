"""Predicted and actual performance after silencing, across mice (Figures 4C and 4D)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, readout, report, resampling, sessions


def measure(path):
    return readout.measure(sessions.load(path))


def values_of_mice(recordings):
    """Values drawn in Figures 4C and 4D, in percent and percentage points."""
    own_recordings = recordings.of_each_mouse()
    mice = readout.performance_of_mice(recordings, own_recordings)
    predicted_beyond, actual_beyond = readout.beyond_control(mice)
    errors = np.array([readout.standard_error(recordings, own) for own in own_recordings])
    return {
        "mouse": np.unique(recordings.mice).tolist(),
        "silenced trials": mice["silenced trials"].tolist(),
        "predicted": (100 * mice["predicted"]).tolist(),
        "actual": (100 * mice["actual"]).tolist(),
        "standard error of actual": (100 * errors).tolist(),
        "predicted beyond control": (100 * predicted_beyond).tolist(),
        "actual beyond control": (100 * actual_beyond).tolist(),
    }


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    recordings = readout.Recordings(measured)
    correlation, correlation_beyond = readout.correlation_draws(recordings).T
    results = {
        "recordings": len(measured),
        "mice": len(np.unique(recordings.mice)),
        "correlation": resampling.summary(correlation),
        "correlation beyond control performance": resampling.summary(correlation_beyond),
    }
    for name, values in readout.average_performance(recordings).items():
        results[name] = resampling.summary(values)
    values = values_of_mice(recordings)
    results["slope beyond control performance"] = readout.weighted_slope(
        np.array(values["predicted beyond control"]),
        np.array(values["actual beyond control"]),
        np.array(values["silenced trials"]),
    )
    results["values of each mouse"] = values
    report.save("performance_link", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
