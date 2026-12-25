"""One recording: spike counts, trial labels, hemisphere of each neuron and the inclusion rules."""

import csv
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from . import config


@dataclass
class Session:
    """Spike counts are trials x neurons x 10 ms bins, from 2.0 s before to 2.6 s after delay onset.

    Neurons are listed with the left hemisphere first. `light` is 0 for control trials and 1, 2 or 3
    for silencing of the left, right or both hemispheres.
    """

    name: str
    counts: np.ndarray
    instructed_right: np.ndarray
    correct: np.ndarray
    error: np.ndarray
    early: np.ndarray
    light: np.ndarray
    delay: np.ndarray
    delay_onset: np.ndarray
    first_spike: np.ndarray
    last_spike: np.ndarray

    @property
    def mouse(self):
        return self.name.split("_")[0]

    @property
    def answered(self):
        return (self.correct | self.error) & ~self.early

    @property
    def standard_delay(self):
        return np.abs(self.delay - config.DELAY) < config.DELAY_TOLERANCE

    def trials(self, light, correct_only=False, any_delay=False, among=None):
        """Indices of answered trials without an early lick."""
        keep = self.answered & (self.light == light)
        if not any_delay:
            keep &= self.standard_delay
        if correct_only:
            keep &= self.correct
        if among is not None:
            keep &= among
        return np.flatnonzero(keep)

    def rates(self, window, neurons=slice(None)):
        """Firing rate in spikes/s, trials x neurons."""
        start, stop = (round((edge - config.FIRST_BIN) / config.BIN) for edge in window)
        return self.counts[:, neurons, start:stop].sum(2) / (window[1] - window[0])

    @cached_property
    def first_right_neuron(self):
        """Index at which the list of neurons changes from the left to the right hemisphere.

        The public files do not label hemispheres. The change is placed where it best separates
        neurons affected by light on the left from neurons affected by light on the right.
        """
        rate = {
            side: self.counts[self.light == side][:, :, 210:260].sum(2).mean(0) / 0.5
            for side in (config.CONTROL, config.LEFT, config.RIGHT)
        }

        def effect(side):
            ratio = (rate[side] + config.RATE_OFFSET) / (rate[config.CONTROL] + config.RATE_OFFSET)
            return np.clip(np.abs(np.log(ratio)), 0, 2)

        evidence = np.r_[0, np.cumsum(effect(config.LEFT) - effect(config.RIGHT))]
        return int(np.argmax(2 * evidence - evidence[-1]))

    @cached_property
    def neurons(self):
        """Neurons above the minimum rate and present from the third to the third-last trial."""
        rate = self.counts[:, :, 100:370].sum(2).mean(0) / 2.7
        present = (self.first_spike < self.delay_onset[2] + 60) & (
            self.last_spike > self.delay_onset[-3] - 60
        )
        return np.flatnonzero(present & (rate > config.MIN_RATE))

    @cached_property
    def in_right_hemisphere(self):
        return self.neurons >= self.first_right_neuron

    def per_side(self, trials):
        """Smaller of the numbers of left and right trials."""
        if len(trials) == 0:
            return 0
        return np.bincount(self.instructed_right[trials], minlength=2).min()

    def is_large_enough(self, among=None):
        """Inclusion rule of the returned signal, sharing and strength (Table S4)."""
        right = self.in_right_hemisphere
        return (
            min((~right).sum(), right.sum()) >= config.MIN_NEURONS
            and self.per_side(self.trials(config.BOTH, among=among)) >= config.MIN_SILENCED_PER_SIDE
            and self.per_side(self.trials(config.BOTH, correct_only=True, among=among))
            >= config.MIN_SILENCED_CORRECT_PER_SIDE
            and self.per_side(self.trials(config.CONTROL, correct_only=True, among=among))
            >= config.MIN_CONTROL_CORRECT_PER_SIDE
        )


def load(path):
    with np.load(path) as file:
        z = {key: file[key] for key in file.files}

    def flag(key):
        return z[key].astype(bool).ravel()

    go_cue = np.nanmax(z["CueTime"].reshape(len(z["PoleOutTime"]), -1), axis=1)
    return Session(
        name=Path(path).stem,
        counts=z["C"],
        instructed_right=(flag("HitR") | flag("ErrR") | flag("NoLickR")).astype(int),
        correct=flag("HitL") | flag("HitR"),
        error=flag("ErrL") | flag("ErrR"),
        early=flag("LickEarly"),
        light=z["PhotostimulationType"].ravel(),
        delay=go_cue - z["PoleOutTime"],
        delay_onset=z["a0"],
        first_spike=z["first"],
        last_spike=z["last"],
    )


def group_of_each_mouse():
    with open(config.METADATA / "groups.csv", newline="") as file:
        return {row["mouse"]: row["group"] for row in csv.DictReader(file)}


def recordings(group):
    """Paths of the recordings of the "first" or "second" group, sorted by name."""
    groups = group_of_each_mouse()
    paths = [
        path
        for path in sorted(config.MAIN_RECORDINGS.glob("GC*.npz"))
        if groups[path.stem.split("_")[0]] == group
    ]
    if not paths:
        raise FileNotFoundError(
            f"No recordings of the {group} group in {config.MAIN_RECORDINGS}. "
            "Run `python -m remnant.download main` or set REMNANT_DATA."
        )
    return paths
