"""Firing left during bilateral silencing, and whether it explains the relation to performance."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, firing_during_light, readout, report, resampling, sessions


def measure(path):
    session = sessions.load(path)
    values = readout.measure(session)
    return None if values is None else (values, firing_during_light.summed_rates(session))


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    recordings = readout.Recordings([values for values, _ in measured])
    rates = np.array([pair for _, pair in measured])
    firing = rates[:, 0] / rates[:, 1]
    samples = [
        recordings.of_each_mouse(),
        *readout.redrawn_mice(recordings.mice, config.BOOTSTRAPS),
    ]
    correlations = np.array(
        [firing_during_light.correlations(recordings, rates, mice) for mice in samples]
    )
    without_firing, with_performance, with_signal = correlations.T
    results = {
        "recordings and mice": [len(measured), len(set(recordings.mice))],
        "firing left, median, lowest and highest": [
            float(np.median(firing)),
            float(firing.min()),
            float(firing.max()),
        ],
        "predicted and actual performance without firing left": resampling.summary(without_firing),
        "firing left and performance": resampling.summary(with_performance),
        "firing left and returned signal": resampling.summary(with_signal),
    }
    report.save("firing_during_light", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
