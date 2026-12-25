"""Returned signal, sharing between hemispheres and strength of the state, for one recording.

Every quantity is kept as a sum that can be pooled over recordings, so that ratios are formed only
after the recordings have been combined.
"""

import numpy as np

from . import config

WINDOWS = {
    "before": config.BEFORE_LIGHT,
    "light": config.DURING_LIGHT,
    "late": config.LATE_DELAY,
}
FOLDS = 5
DIVISIONS = 8
MIN_HALF_DISTANCE = 0.05


def side_difference(activity, trials, side):
    return activity[trials[side[trials] == 1]].mean(0) - activity[trials[side[trials] == 0]].mean(0)


def noise_in_squared_length(activity, trials, side):
    """Squared length of the side difference expected from trial-to-trial noise alone."""
    return sum(
        activity[trials[side[trials] == v]].var(0, ddof=1) / (side[trials] == v).sum()
        for v in (0, 1)
    ).sum()


def squared_lengths_and_product(activity, silenced, control, side):
    a = side_difference(activity, silenced, side)
    b = side_difference(activity, control, side)
    return [
        a @ a - noise_in_squared_length(activity, silenced, side),
        b @ b - noise_in_squared_length(activity, control, side),
        a @ b,
    ]


def remove_slow_trends(activity, trial_sets, side):
    """Linear and quadratic trends over the recording, fitted separately in each set of trials."""
    detrended = activity.copy()
    order = np.arange(len(activity))
    for trials in trial_sets:
        time = (order[trials] - order[trials].mean()) / order[trials].std()
        design = np.c_[time, time**2, side[trials] == 0, side[trials] == 1].astype(float)
        weights = np.linalg.lstsq(design, activity[trials], rcond=None)[0]
        detrended[trials] -= design[:, :2] @ weights[:2]
    return detrended


def assign_folds(trial_sets, side, rng):
    folds = np.zeros(len(side), int)
    for trials in trial_sets:
        for v in (0, 1):
            own = trials[side[trials] == v]
            folds[own] = rng.permutation(len(own)) % FOLDS
    return folds


def project(activity, side, control_correct, scored, folds, light_effect):
    """Cross-validated projection of `scored` trials on the axis between left and right trials.

    The mean over neurons, the mean activity and, if given, the average effect of the light are
    removed from the axis.
    """
    projection = np.full(len(side), np.nan)
    for fold in range(FOLDS):
        train = control_correct[folds[control_correct] != fold]
        right = activity[train[side[train] == 1]].mean(0)
        left = activity[train[side[train] == 0]].mean(0)
        unwanted = [np.ones(activity.shape[1]), (right + left) / 2]
        if light_effect is not None:
            unwanted.append(light_effect)
        basis = np.linalg.qr(np.array(unwanted).T)[0]
        axis = right - left
        axis = axis - basis @ (basis.T @ axis)
        test = scored[folds[scored] == fold]
        projection[test] = activity[test] @ (axis / np.linalg.norm(axis))
    return projection


def half_distance_and_spread(projection, trials, side):
    values = projection[trials]
    right, left = values[side[trials] == 1], values[side[trials] == 0]
    return (right.mean() - left.mean()) / 2, np.sqrt(np.mean([left.var(), right.var()]))


def four_readings(
    activity, session_side, right_hemisphere, control_correct, scored, folds, rng, light_effect=None
):
    """Two random halves of the neurons in each hemisphere: left, left, right, right.

    Returns readings in units of half the control distance and the product of the separations
    (d'), or None if any half separates the sides too poorly.
    """
    readings, distances, separations = [], [], []
    for hemisphere in (0, 1):
        shuffled = rng.permutation(np.flatnonzero(right_hemisphere == hemisphere))
        for half in (shuffled[::2], shuffled[1::2]):
            effect = None if light_effect is None else light_effect[half]
            projection = project(
                activity[:, half], session_side, control_correct, scored, folds, effect
            )
            distance, spread = half_distance_and_spread(projection, control_correct, session_side)
            readings.append(projection)
            distances.append(distance)
            separations.append(distance / spread)
    if min(distances) <= MIN_HALF_DISTANCE:
        return None
    return [r / d for r, d in zip(readings, distances)], np.prod(separations)


def agreement(readings, trials, side):
    """Covariances of the state between hemispheres and within a hemisphere.

    Returns the trial-to-trial covariance between hemispheres, the product of the average signals
    between hemispheres, and the same two within a hemisphere.
    """
    values = [reading[trials] for reading in readings]
    is_right = side[trials] == 1
    signal = [(v[is_right].mean() - v[~is_right].mean()) / 2 for v in values]
    residual = [v - np.where(is_right, v[is_right].mean(), v[~is_right].mean()) for v in values]

    def covariance(i, j):
        return residual[i] @ residual[j] / (len(trials) - 2)

    between = [(i, j) for i in (0, 1) for j in (2, 3)]
    return np.array(
        [
            np.mean([covariance(i, j) for i, j in between]),
            np.mean([signal[i] * signal[j] for i, j in between]),
            (covariance(0, 1) + covariance(2, 3)) / 2,
            (signal[0] * signal[1] + signal[2] * signal[3]) / 2,
        ]
    )


def measure(session, among=None, seed=0):
    """Sums of one recording, or None if it is too small. `among` limits the trials (a mask)."""
    if not session.is_large_enough(among):
        return None
    rng = np.random.default_rng(seed)
    side = session.instructed_right
    control = session.trials(config.CONTROL, among=among)
    control_correct = session.trials(config.CONTROL, correct_only=True, among=among)
    silenced = session.trials(config.BOTH, among=among)
    silenced_correct = session.trials(config.BOTH, correct_only=True, among=among)

    scaled = {}
    for name, window in WINDOWS.items():
        rates = session.rates(window, session.neurons)
        scaled[name] = rates / (rates[control_correct].std(0) + config.RATE_OFFSET)
    detrended = {
        name: remove_slow_trends(activity, (control, silenced), side)
        for name, activity in scaled.items()
    }

    signal = {
        name: squared_lengths_and_product(activity, silenced, control, side)
        for name, activity in detrended.items()
    }
    pattern = {
        name: squared_lengths_and_product(scaled[name], silenced_correct, control_correct, side)
        for name in ("before", "late")
    }
    matched = []
    for _ in range(5):
        subset = []
        for v in (0, 1):
            own = control_correct[side[control_correct] == v]
            size = min((side[silenced_correct] == v).sum(), len(own) - 10)
            subset.append(rng.permutation(own)[:size])
        subset = np.concatenate(subset)
        rest = np.setdiff1d(control_correct, subset)
        matched.append(squared_lengths_and_product(scaled["late"], subset, rest, side))
    pattern["matched control"] = np.mean(matched, 0).tolist()

    activity = detrended["late"]
    folds = assign_folds((control, silenced), side, rng)
    light_effect = activity[silenced].mean(0) - activity[control].mean(0)
    scored = np.r_[control, silenced]
    state = np.zeros((2, 4))
    weight = 0
    for _ in range(DIVISIONS):
        result = four_readings(
            activity,
            side,
            session.in_right_hemisphere,
            control_correct,
            scored,
            folds,
            rng,
            light_effect,
        )
        if result is None:
            continue
        readings, separation = result
        weight += separation / DIVISIONS
        for row, trials in enumerate((control, silenced)):
            state[row] += separation * len(trials) * agreement(readings, trials, side) / DIVISIONS
    return {
        "mouse": session.mouse,
        "recording": session.name,
        "silenced_trials": len(silenced),
        "control_trials": len(control),
        "neurons": len(session.neurons),
        "weight": float(weight),
        "signal": signal,
        "pattern": pattern,
        "state": state.tolist(),
    }


def pool(measured, weights):
    """Combines recordings. Each entry has one value per row of `weights`."""
    silenced = np.array([m["silenced_trials"] for m in measured], float)

    def total(kind, name):
        return (weights * silenced) @ np.array([m[kind][name] for m in measured])

    def share_of_control(name):
        sums = total("signal", name)
        return sums[:, 2] / sums[:, 1]

    def similarity(name):
        sums = total("pattern", name)
        length = np.sqrt(np.maximum(sums[:, 0] * sums[:, 1], 1e-9))
        return np.clip(sums[:, 2] / length, -1.5, 1.5)

    trials = weights @ np.array(
        [[m["weight"] * m["control_trials"], m["weight"] * m["silenced_trials"]] for m in measured]
    )
    state = np.einsum("ds,sjk->djk", weights, np.array([m["state"] for m in measured]))
    control, silenced_state = np.moveaxis(state / trials[:, :, None], 1, 0)
    return {
        "returned signal": share_of_control("late"),
        "signal during the light": share_of_control("light"),
        "shared fraction": silenced_state[:, 0] / np.maximum(silenced_state[:, 2], 1e-3),
        "strength": np.sqrt(
            np.maximum(silenced_state[:, 0] + silenced_state[:, 1], 0)
            / np.maximum(control[:, 0] + control[:, 1], 1e-9)
        ),
        "pattern similarity": similarity("late"),
        "pattern similarity before the light": similarity("before"),
        "pattern similarity of matched control trials": similarity("matched control"),
    }
