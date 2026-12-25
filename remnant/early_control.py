"""Strength of the returned state against a control memory of the same age.

The returned state is read 0.5 to 0.9 s after the light ended. The control memory is read 0.5 to
0.9 s after the start of the delay, along the same axis and in the same units.
"""

import numpy as np

from . import config, shared_state

SAME_AGE = (0.5, 0.9)
DIVISIONS = 8
TRIAL_HALVES = 20


def squared_length_from_halves(activity, trials, side, rng):
    """Squared length of the side difference, as the product of two random halves of the trials."""
    products = []
    for _ in range(TRIAL_HALVES):
        in_first_half = np.zeros(len(side), bool)
        for v in (0, 1):
            own = trials[side[trials] == v]
            in_first_half[rng.permutation(own)[: len(own) // 2]] = True
        first, second = trials[in_first_half[trials]], trials[~in_first_half[trials]]
        products.append(
            shared_state.side_difference(activity, first, side)
            @ shared_state.side_difference(activity, second, side)
        )
    return np.mean(products)


def squared_length(activity, trials, side):
    """Squared length of the side difference without the part expected from noise."""
    difference = shared_state.side_difference(activity, trials, side)
    noise = shared_state.noise_in_squared_length(activity, trials, side)
    return difference @ difference - noise


def read_both_ages(activity, side, control_correct, late_trials, early_trials, folds, effects):
    """Signal of all trials, in units of half the late control distance, and the separation.

    `effects` are the average effects of the light and of the age of the memory. Each is removed
    from the axis of the trials that it concerns. The reading is None if the control distance is
    too small.
    """
    light_effect, age_effect = effects
    learned_from = activity, side, control_correct
    reading = shared_state.project(*learned_from, late_trials, folds, light_effect)
    distance, spread = shared_state.half_distance_and_spread(reading, control_correct, side)
    early = shared_state.project(*learned_from, early_trials, folds, age_effect)
    reading[early_trials] = early[early_trials]
    if distance <= shared_state.MIN_HALF_DISTANCE:
        return None, distance / spread
    return reading / distance, distance / spread


def measure(session, seed=1):
    """Sums of one recording, or None if it is too small.

    `state` has one row for control trials late in the delay, control trials at the same age as the
    returned state, and silenced trials late in the delay (columns: see shared_state.agreement).
    """
    if not session.is_large_enough():
        return None
    rng = np.random.default_rng(seed)
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    control_correct = session.trials(config.CONTROL, correct_only=True)
    silenced = session.trials(config.BOTH)

    late = session.rates(config.LATE_DELAY, session.neurons)
    early = session.rates(SAME_AGE, session.neurons)
    unit = late[control_correct].std(0) + config.RATE_OFFSET
    late, early = (
        shared_state.remove_slow_trends(rates / unit, (control, silenced), side)
        for rates in (late, early)
    )
    lengths = [
        squared_length_from_halves(late, control, side, rng),
        squared_length(late, silenced, side),
    ]

    # The early activity is appended as further trials, so that it is read along the axis learned
    # late in the delay, without the trial that is being read.
    early_control = control + len(side)
    activity = np.vstack([late, early])
    folds = np.tile(shared_state.assign_folds((control, silenced), side, rng), 2)
    side = np.tile(side, 2)
    late_trials = np.r_[control, silenced]
    average = late[control].mean(0)
    effects = np.array([late[silenced].mean(0) - average, early[control].mean(0) - average])

    state = np.zeros((3, 4))
    for _ in range(DIVISIONS):
        readings, separations = [], []
        for hemisphere in (0, 1):
            own = np.flatnonzero(session.in_right_hemisphere == hemisphere)
            shuffled = rng.permutation(own)
            for half in (shuffled[::2], shuffled[1::2]):
                reading, separation = read_both_ages(
                    activity[:, half],
                    side,
                    control_correct,
                    late_trials,
                    early_control,
                    folds,
                    effects[:, half],
                )
                readings.append(reading)
                separations.append(separation)
        if any(reading is None for reading in readings):
            continue
        for row, trials in enumerate((control, early_control, silenced)):
            agreement = shared_state.agreement(readings, trials, side)
            state[row] += np.prod(separations) * agreement / DIVISIONS
    return {
        "mouse": session.mouse,
        "recording": session.name,
        "silenced_trials": len(silenced),
        "state": state,
        "squared_length": lengths,
    }


def pool(measured, weights):
    """Combines recordings. Each entry has one value per row of `weights`."""
    weights = weights * np.array([m["silenced_trials"] for m in measured], float)
    state = np.einsum("ds,sjk->djk", weights, np.array([m["state"] for m in measured]))
    size = np.sqrt(np.maximum(state[:, :, 0] + state[:, :, 1], 0))
    control, same_age, returned = size.T
    length = weights @ np.array([m["squared_length"] for m in measured])
    return {
        "strength": returned / control,
        "strength of a control memory of the same age": same_age / control,
        "difference": (returned - same_age) / control,
        "size of the difference over all neurons": np.sqrt(
            np.maximum(length[:, 1] / length[:, 0], 0)
        ),
    }
