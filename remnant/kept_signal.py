"""How much of the left/right signal an area keeps while ALM is silenced (Figure S2, Note S8)."""

import zlib
from dataclasses import dataclass

import numpy as np

from . import areas, config

NEURONS = 20
DRAWS = 12
FOLDS = 5
MIN_RATE_PER_BIN = 0.02
MIN_SILENCED = 8
MIN_SILENCED_PER_SIDE = 4
MIN_CONTROL_CORRECT_PER_SIDE = 20
ONSET_TOLERANCE = 0.06
SPREAD_OFFSET = 0.1
FROM_ONSET = 0.15
"""The light needs about 0.15 s to reach its full effect."""
JAW_LIMIT = 6
JAW_RIDGE = 5
SIMULATED_SHARES = (0.0, 0.25, 0.5)
"""Shares given to simulated silenced trials, to check that the method recovers them."""


@dataclass
class Trials:
    control: np.ndarray
    silenced: np.ndarray
    correct: np.ndarray
    side: np.ndarray
    onset: float
    light_window: np.ndarray
    before_window: np.ndarray


def select_trials(recording):
    """Control and bilaterally silenced trials with the usual onset of the light, or None."""
    usable = (recording.outcome != "ignore") & ~recording.excluded
    silenced = usable & (recording.light == config.BOTH)
    if silenced.sum() < MIN_SILENCED:
        return None
    onset = np.round(np.nanmedian(recording.light_onset[silenced]), 2)
    duration = np.nanmedian(recording.light_duration[silenced])
    silenced &= np.abs(recording.light_onset - onset) < ONSET_TOLERANCE
    control = usable & (recording.light == config.CONTROL)
    side = np.where(recording.instructed_right == recording.instructed_right.max(), 1, -1)
    correct = recording.outcome == "hit"
    if min((silenced & (side == s)).sum() for s in (1, -1)) < MIN_SILENCED_PER_SIDE:
        return None
    if min((control & correct & (side == s)).sum() for s in (1, -1)) < MIN_CONTROL_CORRECT_PER_SIDE:
        return None
    middle = (recording.edges[:-1] + recording.edges[1:]) / 2
    light = (middle > onset + FROM_ONSET) & (middle < onset + min(duration, 0.5))
    before = (middle > onset - 0.4) & (middle < onset)
    if min(light.sum(), before.sum()) < 3:
        return None
    return Trials(
        control=np.flatnonzero(control),
        silenced=np.flatnonzero(silenced),
        correct=correct,
        side=side,
        onset=float(onset),
        light_window=light,
        before_window=before,
    )


def without_jaw(activity, jaw, window, control):
    """Removes the part of each neuron predicted by the position and movement of the jaw."""
    tracked = np.isfinite(jaw[:, window]).sum(1)
    predictors = np.nansum(jaw[:, window], axis=1) / np.maximum(tracked, 1)
    predictors = (predictors - predictors[control].mean(0)) / (predictors[control].std(0) + 1e-6)
    predictors = np.c_[np.clip(predictors, -JAW_LIMIT, JAW_LIMIT), np.ones(len(predictors))]
    own = predictors[control]
    penalty = JAW_RIDGE * np.eye(own.shape[1])
    weights = np.linalg.solve(own.T @ own + penalty, own.T @ activity[control])
    return activity - predictors @ weights


def separation(values, side):
    return values[side == 1].mean() - values[side == -1].mean()


def readings(activity, trials, folds):
    """Cross-validated readings of control trials and average readings of silenced trials."""
    control, silenced = trials.control, trials.silenced
    on_control, on_silenced = np.zeros(len(control)), np.zeros(len(silenced))
    for fold in range(FOLDS):
        train = control[(folds != fold) & trials.correct[control]]
        mean, spread = activity[train].mean(0), activity[train].std(0) + SPREAD_OFFSET
        scaled = (activity - mean) / spread
        right, left = train[trials.side[train] == 1], train[trials.side[train] == -1]
        axis = scaled[right].mean(0) - scaled[left].mean(0)
        axis = axis / np.linalg.norm(axis)
        on_control[folds == fold] = scaled[control[folds == fold]] @ axis
        on_silenced += scaled[silenced] @ axis / FOLDS
    return on_control, on_silenced


def simulated_signals(on_control, side, silenced_per_side, rng):
    """Signal of control trials of which a given share keeps the instructed side."""
    signals = []
    for share in SIMULATED_SHARES:
        total = 0
        for sign, size in zip((1, -1), silenced_per_side):
            keeps = rng.random(size) < (1 + share) / 2
            same = rng.choice(np.flatnonzero(side == sign), size)
            other = rng.choice(np.flatnonzero(side == -sign), size)
            total += sign * on_control[np.where(keeps, same, other)].mean()
        signals.append(total)
    return np.array(signals)


def measure(recording, remove_jaw=False):
    """Signal of each area on control and silenced trials, in control standard deviations.

    Returns {area: [control, silenced, control before the light, silenced before the light, and
    one value for each simulated share]}, or None if the recording has too few trials.
    """
    trials = select_trials(recording)
    if trials is None or (remove_jaw and recording.jaw is None):
        return None
    rng = np.random.default_rng(zlib.crc32(f"{recording.name}.npz".encode()))
    windows = (trials.light_window, trials.before_window)
    activity = [np.sqrt(recording.counts[:, :, w].sum(2, dtype=float)) for w in windows]
    if remove_jaw:
        activity = [
            without_jaw(x, recording.jaw, w, trials.control) for x, w in zip(activity, windows)
        ]
    active = recording.counts[trials.control].mean((0, 2)) > MIN_RATE_PER_BIN
    present = list(dict.fromkeys(recording.area[active & (recording.area != "")]))
    side = trials.side[trials.control]
    silenced_side = trials.side[trials.silenced]
    silenced_per_side = [int((silenced_side == s).sum()) for s in (1, -1)]
    measured = {}
    for area in present:
        neurons = np.flatnonzero(active & (recording.area == area))
        if len(neurons) < NEURONS:
            continue
        values = np.zeros(4 + len(SIMULATED_SHARES))
        for _ in range(DRAWS):
            chosen = rng.choice(neurons, NEURONS, replace=False)
            folds = rng.integers(0, FOLDS, len(trials.control))
            for i, x in enumerate(activity):
                on_control, on_silenced = readings(x[:, chosen], trials, folds)
                spread = np.sqrt((on_control[side == 1].var() + on_control[side == -1].var()) / 2)
                values[2 * i] += separation(on_control, side) / spread
                values[2 * i + 1] += separation(on_silenced, silenced_side) / spread
                if i == 0:
                    simulated = simulated_signals(on_control, side, silenced_per_side, rng)
                    values[4:] += simulated / spread
        measured[area] = (values / DRAWS).tolist()
    return {
        "mouse": recording.mouse,
        "recording": recording.name,
        "onset": trials.onset,
        "silenced_trials": len(trials.silenced),
        "areas": {area: measured[area] for area in areas.NAMES if area in measured},
    }


def by_mouse(measured, area):
    """Average of the recordings of each mouse, mice x values."""
    mice = sorted({m["mouse"] for m in measured if area in m["areas"]})
    return mice, np.array(
        [
            np.mean(
                [m["areas"][area] for m in measured if m["mouse"] == u and area in m["areas"]], 0
            )
            for u in mice
        ]
    )


def bootstrap_mice(values, rng, draws=config.BOOTSTRAPS):
    """Averages over mice, each with the same weight. Row 0 is the data as recorded."""
    chosen = rng.integers(0, len(values), (draws, len(values)))
    return np.vstack([values.mean(0), values[chosen].mean(1)])
