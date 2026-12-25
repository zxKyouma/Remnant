"""The second dataset (Chen S. et al., 2024): trials, choices and neurons of one recording.

Times are in seconds from the Go cue. The delay lasts 1.2 s and the light 0.5 s.
"""

import csv
from dataclasses import dataclass

import numpy as np

from . import areas, config
from .choices import Choices

FOLDER = config.DATA / "dandi_000363"
LATE_LIGHT = -0.9
LATE = 10
"""Added to the type of light (1 left, 2 right, 3 both hemispheres) if it starts after -0.9 s."""
CONDITIONS = {
    "late light on both hemispheres": ((config.CONTROL,), (LATE + config.BOTH,)),
    "any light on both hemispheres": ((config.CONTROL,), (config.BOTH, LATE + config.BOTH)),
}


@dataclass
class Recording:
    """Spike counts are trials x neurons x 50 ms bins with the edges `edges`.

    `position` is left-right, dorsal-ventral, anterior-posterior in um of the Allen atlas.
    """

    name: str
    instructed_right: np.ndarray
    outcome: np.ndarray
    excluded: np.ndarray
    light: np.ndarray
    light_onset: np.ndarray
    light_duration: np.ndarray
    counts: np.ndarray | None = None
    edges: np.ndarray | None = None
    area: np.ndarray | None = None
    position: np.ndarray | None = None
    jaw: np.ndarray | None = None

    @property
    def mouse(self):
        return self.name.split("_")[0]


def groups():
    """The 14 mice used first and the 14 mice used for the second test."""
    with open(config.METADATA / "groups_second_dataset.csv", newline="") as file:
        return {row["mouse"]: row["group"] for row in csv.DictReader(file)}


def recordings(group, folder):
    """Paths of the "first" or "second" 14 mice in "trials" (all) or "units" (with neurons)."""
    group_of_mouse = groups()
    paths = [
        path
        for path in sorted((FOLDER / folder).glob("sub-*.npz"))
        if group_of_mouse[path.stem.split("_")[0]] == group
    ]
    if not paths:
        raise FileNotFoundError(
            f"No recordings of the {group} group in {FOLDER / folder}. "
            "Run `python -m remnant.download second` or set REMNANT_DATA."
        )
    return paths


def load(path):
    with np.load(path) as file:
        z = {key: file[key] for key in file.files}
    recording = Recording(
        name=path.stem,
        instructed_right=z["instructed_right"].astype(int),
        outcome=z["outcome"],
        excluded=z["early"] | z["auto_water"] | z["free_water"],
        light=z["light"],
        light_onset=z["light_onset"],
        light_duration=z["light_duration"],
    )
    if "counts" in z:
        recording.counts = z["counts"]
        recording.edges = z["edges"]
        recording.area = np.array(
            [areas.group_of(a, t) or "" for a, t in zip(z["annotation"], z["target"])]
        )
        recording.position = z.get("position")
        recording.jaw = z.get("jaw")
    return recording


def choices(recording):
    late = np.nan_to_num(recording.light_onset, nan=-np.inf) >= LATE_LIGHT
    return Choices(
        name=recording.name,
        mouse=recording.mouse,
        instructed=2 * recording.instructed_right - 1,
        correct=recording.outcome == "hit",
        error=recording.outcome == "miss",
        early=recording.excluded,
        light=recording.light + LATE * (late & (recording.light > 0)),
    )


def lick_beyond_instruction(choices):
    """Lick minus the average lick on trials with the same instructed side."""
    lick = choices.lick.astype(float)
    corrected = np.zeros(len(lick))
    for side in (-1, 1):
        own = choices.answered & (choices.instructed == side)
        if own.any():
            corrected[own] = lick[own] - lick[own].mean()
    return corrected
