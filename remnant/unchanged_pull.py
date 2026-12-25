"""Would an unchanged pull toward the previous choice explain the choices after silencing? (Note S5)

The previous lick is assumed to shift the state by a constant amount, the pull. Its size is read
from control trials. The readout of performance then gives the difference in percent correct that
the same pull would produce with the signal found on silenced trials.
"""

import numpy as np

from . import config, readout, resampling, shared_state

DIVISIONS = 10
PULLS = np.linspace(-1, 1.5, 501)
"""Values tried for the pull, in units of half the control distance."""
MIN_TRIALS_PER_SIDE = 2
ALL, SAME_SIDE, OTHER_SIDE = 0, 1, 2


def previous_choice(session):
    """Side of the lick on the previous trial, 1 right and 0 left, or -1 without a valid one."""
    side = session.instructed_right
    licked_right = np.where(session.correct, side, 1 - side)
    previous = np.where(session.answered, licked_right, -1)[:-1]
    return np.r_[-1, previous]


def by_previous_choice(session, trials):
    """All of the trials, those after a lick to the instructed side, and those after the other."""
    previous = previous_choice(session)[trials]
    instructed = session.instructed_right[trials]
    known = previous >= 0
    return (
        trials,
        trials[known & (previous == instructed)],
        trials[known & (previous != instructed)],
    )


def measure(session, seed=12):
    """Signal and choices by previous choice, or None if the recording is too small.

    `values` is control and silenced x all, same and other side x readout.signal_and_choices.
    """
    if not session.is_large_enough():
        return None
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    silenced = session.trials(config.BOTH)
    parts = [by_previous_choice(session, trials) for trials in (control, silenced)]
    if min(session.per_side(part) for row in parts for part in row) < MIN_TRIALS_PER_SIDE:
        return None

    activity = readout.late_rates(session)
    activity = shared_state.remove_slow_trends(activity, (control, silenced), side)
    light_effect = activity[silenced].mean(0) - activity[control].mean(0)
    rng = np.random.default_rng(seed)
    values, separations = [], []
    for readings, separation in readout.read_with_divided_neurons(
        session, activity, DIVISIONS, rng, light_effect
    ):
        values.append(
            [
                [readout.signal_and_choices(readings, t, side, session.correct) for t in row]
                for row in parts
            ]
        )
        separations.append(separation)
    if not values:
        return None
    return {
        "mouse": session.mouse,
        "recording": session.name,
        "silenced_trials": len(silenced),
        "weight": sum(separations) / DIVISIONS,
        "values": np.average(values, axis=0, weights=separations),
    }


def gap(same, other, pull, fitted):
    """Fraction correct after the same minus after the other choice, for pulls of a given size."""
    correct = [
        readout.predict(part[0] + shift, max(part[1], readout.MIN_VARIANCE), *fitted)[0]
        for part, shift in ((same, pull), (other, -pull))
    ]
    return correct[0] - correct[1]


def observed_and_expected(control, silenced):
    """Pull on control trials, then the observed and the expected gap on silenced trials."""
    fitted = readout.fit_readout(*control[ALL])
    observed = [part[SAME_SIDE, 3] - part[OTHER_SIDE, 3] for part in (control, silenced)]
    on_control = gap(control[SAME_SIDE], control[OTHER_SIDE], PULLS, fitted)
    pull = PULLS[np.argmin(np.abs(on_control - observed[0]))]
    expected = gap(silenced[SAME_SIDE], silenced[OTHER_SIDE], pull, fitted)
    return pull, observed[1], expected


def pool(measured, draws=2000):
    """Results over all recordings, one value for each bootstrap draw."""
    weights = resampling.bootstrap_weights([m["mouse"] for m in measured], draws)
    weights = weights * np.array([m["silenced_trials"] * m["weight"] for m in measured])
    values = np.tensordot(weights, np.array([m["values"] for m in measured]), 1)
    values /= weights.sum(1)[:, None, None, None]
    pull, observed, expected = np.array([observed_and_expected(*v) for v in values]).T
    return {
        "pull": pull,
        "observed difference": observed,
        "expected difference": expected,
        "observed minus expected": observed - expected,
    }
