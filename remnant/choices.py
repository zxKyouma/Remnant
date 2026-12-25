"""Instructed side, answer and light on every trial of a recording, without the neurons."""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from . import sessions


@dataclass(frozen=True)
class Choices:
    """Trials of one recording in order. Sides are +1 for right and -1 for left.

    `light` is 0 for control trials and 1, 2 or 3 for silencing of the left, right or both
    hemispheres.
    """

    name: str
    mouse: str
    instructed: np.ndarray
    correct: np.ndarray
    error: np.ndarray
    early: np.ndarray
    light: np.ndarray

    @cached_property
    def lick(self):
        """Side of the answer, 0 if there was none."""
        return np.where(self.correct, self.instructed, np.where(self.error, -self.instructed, 0))

    @cached_property
    def previous_lick(self):
        """Side of the answer on the trial before, 0 if there was none and on the first trial."""
        return np.r_[0, self.lick[:-1]]

    @property
    def answered(self):
        return self.correct | self.error

    @property
    def included(self):
        """Answered trials without a lick before the Go cue."""
        return self.answered & ~self.early

    def with_licks(self, lick):
        """The same trials with other licks. Trials without an answer stay without one."""
        same = lick == self.instructed
        return replace(self, correct=self.answered & same, error=self.answered & ~same)


def from_session(session):
    return Choices(
        name=session.name,
        mouse=session.mouse,
        instructed=2 * session.instructed_right - 1,
        correct=session.correct,
        error=session.error,
        early=session.early,
        light=np.nan_to_num(session.light.astype(float), nan=-1).astype(int),
    )


def load_choices(group):
    """Choices of every recording of the "first" or "second" group, sorted by name."""
    return [from_session(sessions.load(path)) for path in sessions.recordings(group)]


def mice(recordings):
    return np.array([recording.mouse for recording in recordings])


def each_mouse(recordings):
    """Names of the mice, and draws in which each row holds the recordings of one mouse."""
    names = np.unique(mice(recordings))
    return names, (mice(recordings) == names[:, None]).astype(float)


def percent(recordings, draws, event, among):
    """Percent of trials with `event` out of the trials `among`, pooled over recordings.

    `event` and `among` take a recording and return a mask over its trials. The result has one
    value for each row of `draws`.
    """
    counts = np.array(
        [[(event(r) & among(r)).sum(), among(r).sum()] for r in recordings], dtype=float
    )
    with_event, trials = (draws @ counts).T
    return 100 * with_event / trials


def spread_of_side_lean(recordings, light):
    """Standard deviation over recordings of the average lick (always left -1, always right 1)."""
    return np.std([r.lick[r.answered & (r.light == light)].mean() for r in recordings])
