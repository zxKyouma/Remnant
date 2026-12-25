"""Labels that the authors of the main dataset gave to each neuron: hemisphere, cell type, quality.

metadata/author_labels.csv has them for the first group. They come from the version of the dataset
on Zenodo (doi 10.5281/zenodo.6713616), since the files on the DANDI archive do not include them.
"""

import csv
from functools import cache

import numpy as np

from . import config

FILE = config.METADATA / "author_labels.csv"


@cache
def rows_by_recording():
    rows = {}
    with open(FILE, newline="") as file:
        for row in csv.DictReader(file):
            rows.setdefault(row["recording"], []).append(row)
    return rows


def has_labels(session):
    return session.name in rows_by_recording()


def load_labels(session):
    """Three masks with one value per neuron of `session.counts`."""
    if not has_labels(session):
        raise ValueError(
            f"No labels for {session.name}: {FILE.name} covers the first group only. "
            'Run this analysis with "first".'
        )
    rows = sorted(rows_by_recording()[session.name], key=lambda row: int(row["neuron"]))
    if [int(row["neuron"]) for row in rows] != list(range(session.counts.shape[1])):
        raise ValueError(f"The labels of {session.name} do not cover each of its neurons once")
    return {
        "right_hemisphere": np.array([row["hemisphere"] == "right" for row in rows]),
        "pyramidal": np.array([row["cell_type"] == "pyramidal" for row in rows]),
        "good_quality": np.array([row["quality"] == "1" for row in rows]),
    }
