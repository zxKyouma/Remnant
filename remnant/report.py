"""Saves, prints and loads the results of the analyses."""

import json

import numpy as np

from . import config


def save(analysis, group, results):
    """Writes results/<analysis>_<group>.json.

    Values are numbers, lists or dicts with value, low and high.
    """
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS / f"{analysis}_{group}.json"
    path.write_text(json.dumps(results, indent=1) + "\n")
    print(f"{analysis}, {group} group")
    for name, result in results.items():
        if isinstance(result, dict) and "low" in result:
            interval = f"{result['value']:.3f} [{result['low']:.3f}, {result['high']:.3f}]"
            print(f"  {name}: {interval}")
        elif isinstance(result, (int, float, str)):
            print(f"  {name}: {result}")
    return path


def find(analysis, group, ending):
    path = config.RESULTS / f"{analysis}_{group}{ending}"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python analyses/{analysis}.py {group}")
    return path


def load(analysis, group):
    """Results that were saved with `save`."""
    return json.loads(find(analysis, group, ".json").read_text())


def load_arrays(analysis, group):
    """Arrays that an analysis saved next to its results, by name."""
    with np.load(find(analysis, group, ".npz")) as file:
        return {name: file[name] for name in file.files}
