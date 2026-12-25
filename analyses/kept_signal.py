"""Left/right signal kept by each area while ALM is silenced (Figure S2, Note S8)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from remnant import areas, config, kept_signal, report, resampling, second_dataset

MIN_MICE = 3


def measure(path, remove_jaw):
    """Kept signal of a recording and its number of neurons in the groups of areas."""
    recording = second_dataset.load(path)
    return kept_signal.measure(recording, remove_jaw), int((recording.area != "").sum())


def summarize(measured, names, rng):
    results = {}
    for area in names:
        mice, values = kept_signal.by_mouse(measured, area)
        if len(mice) < MIN_MICE:
            continue
        draws = kept_signal.bootstrap_mice(values, rng)
        control, silenced, control_before, silenced_before = draws[:, :4].T
        results[area] = {
            "kept share": resampling.summary(silenced / control),
            "share before the light": resampling.summary(silenced_before / control_before),
            "simulated shares": (draws[0, 4:] / control[0]).tolist(),
            "mice above zero, of all": [int((values[:, 1] > 0).sum()), len(mice)],
            "recordings": sum(area in m["areas"] for m in measured),
            "silenced trials": sum(m["silenced_trials"] for m in measured if area in m["areas"]),
            "kept share of each mouse": dict(zip(mice, (values[:, 1] / values[:, 0]).tolist())),
        }
    return results


def main(group, remove_jaw):
    paths = second_dataset.recordings(group, "units")
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured, neurons = zip(*pool.map(partial(measure, remove_jaw=remove_jaw), paths))
    measured = [m for m in measured if m is not None]
    names = areas.NAMES if group == "first" and not remove_jaw else ("Midbrain", "ALM")
    results = summarize(measured, names, np.random.default_rng(0))
    mice = {path.stem.split("_")[0] for path in paths}
    results["mice, recordings, neurons"] = [len(mice), len(paths), sum(neurons)]
    report.save("kept_signal_without_jaw" if remove_jaw else "kept_signal", group, results)
    for area in names:
        share = results[area]["kept share"]
        print(f"  {area}: {share['value']:.2f} [{share['low']:.2f}, {share['high']:.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    parser.add_argument("--remove-jaw", action="store_true", help="subtract movement of the jaw")
    arguments = parser.parse_args()
    main(arguments.group, arguments.remove_jaw)
