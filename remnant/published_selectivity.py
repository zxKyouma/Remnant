"""Selectivity as Chen et al. (2021) measured it: preferred minus non-preferred firing (Note S4)."""

import numpy as np
from scipy.stats import ranksums

from . import config
from .shared_state import side_difference

DELAY = (0.0, 1.7)
WINDOWS = {
    "during the light": config.DURING_LIGHT,
    "late in the delay": config.LATE_DELAY,
}
SPLITS = 30
SELECTIVE_P = 0.05


def present_throughout(session):
    """Neurons present from the third to the third-last trial, whatever their firing rate."""
    return np.flatnonzero(
        (session.first_spike < session.delay_onset[2] + 60)
        & (session.last_spike > session.delay_onset[-3] - 60)
    )


def random_half(trials, side, rng):
    chosen = []
    for v in (0, 1):
        own = trials[side[trials] == v]
        chosen.append(rng.permutation(own)[: len(own) // 2])
    return np.concatenate(chosen)


def selectivity(session, seed=0):
    """Selectivity in spikes/s of each neuron on control and silenced trials, or None.

    The preferred side comes from a random half of the correct control trials. Selectivity is
    measured on all other control trials, correct or not, and averaged over random halves.
    """
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    control_correct = session.trials(config.CONTROL, correct_only=True)
    silenced = session.trials(config.BOTH)
    if (
        session.per_side(silenced) < config.MIN_SILENCED_PER_SIDE
        or session.per_side(control_correct) < config.MIN_CONTROL_CORRECT_PER_SIDE
    ):
        return None
    neurons = present_throughout(session)
    delay = session.rates(DELAY, neurons)
    rates = np.stack([session.rates(window, neurons) for window in WINDOWS.values()], axis=2)

    rng = np.random.default_rng(seed)
    on_silenced = side_difference(rates, silenced, side)
    totals = {"control": 0, "silenced": 0}
    for _ in range(SPLITS):
        half = random_half(control_correct, side, rng)
        preferred = np.sign(side_difference(delay, half, side))[:, None]
        rest = np.setdiff1d(control, half)
        totals["control"] += preferred * side_difference(rates, rest, side) / SPLITS
        totals["silenced"] += preferred * on_silenced / SPLITS

    is_right = side[control_correct] == 1
    p = ranksums(delay[control_correct[is_right]], delay[control_correct[~is_right]], axis=0).pvalue
    return {"mouse": session.mouse, "selective": p < SELECTIVE_P, **totals}
