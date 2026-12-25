"""Decoder trained at one time and tested at another (Figure 1H)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, decoding, report, resampling, sessions
from remnant.over_time import within

LATE = config.LATE_DELAY
EARLY = decoding.TRAINED_EARLY
IN_LIGHT = decoding.TESTED_IN_LIGHT
PERIODS = {
    "control, trained late, tested late": (0, LATE, LATE),
    "silenced, trained late, tested late": (1, LATE, LATE),
    "control, trained before the light, tested late": (0, EARLY, LATE),
    "silenced, trained before the light, tested late": (1, EARLY, LATE),
    "silenced, trained late, tested during the light": (1, LATE, IN_LIGHT),
}


def measure(path):
    return decoding.decode_over_time(sessions.load(path))


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, sessions.recordings(group)) if m is not None]
    mice = [m["mouse"] for m in measured]
    time = measured[0]["time"]
    area = np.array([m["area"] for m in measured])
    weights = resampling.bootstrap_weights(mice) * [m["silenced_trials"] for m in measured]
    results = {"recordings and mice": [len(measured), len(set(mice))]}
    for name, (condition, trained, tested) in PERIODS.items():
        rows, columns = within(time, trained), within(time, tested)
        by_recording = area[:, condition][:, rows][:, :, columns].mean((1, 2))
        results[name] = resampling.summary(weights @ by_recording / weights.sum(1))
    report.save("decoding_over_time", group, results)
    average = np.einsum("r,rkst->kst", weights[0], area) / weights[0].sum()
    np.savez_compressed(
        config.RESULTS / f"decoding_over_time_{group}.npz",
        time=time,
        control=average[0],
        silenced=average[1],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
