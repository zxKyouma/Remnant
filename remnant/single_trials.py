"""Signal in each hemisphere on single trials, along an axis learned from other trials."""

import numpy as np

from . import config
from .shared_state import assign_folds

# Names of windows after the light give the time after its end, which is 0.8 s into the delay.
WINDOWS = {
    "before the light": config.BEFORE_LIGHT,
    "during the light": config.DURING_LIGHT,
    "0.2-0.5": (1.0, 1.3),
    "0.5-0.9": config.LATE_DELAY,
    "0.5-0.7": (1.3, 1.5),
    "0.7-0.9": (1.5, 1.7),
    "0.9-1.2": (1.7, 2.0),
    "1.2-1.5": (2.0, 2.3),
}
LATE = "0.5-0.9"
CONTROL_AXIS = "control axis, "
JOINT_AXIS = "joint axis, "
SHUFFLED_AXIS = "shuffled control axis, "

FOLDS = 5
DIVISIONS = 4
SHUFFLES = 20
SEED = 7

# Half the distance between left and right control trials, in standard deviations. A full distance
# of 0.8 is required in each hemisphere for the analyses of the shape of the distribution.
MIN_SEPARATION = 0.4


def difference_and_mean(activity, trials, side):
    """Difference between, and mean of, the average activity on right and left trials."""
    right = activity[trials[side[trials] == 1]].mean(0)
    left = activity[trials[side[trials] == 0]].mean(0)
    return right - left, (right + left) / 2


def unit_axis(axis, unwanted):
    """Axis of length 1 after the unwanted directions have been removed."""
    basis = np.linalg.qr(np.array(unwanted).T)[0]
    axis = axis - basis @ (basis.T @ axis)
    return axis / np.linalg.norm(axis)


def project(activity, unwanted, training_sets, folds, scored, side, order=None):
    """Projection of the scored trials on an axis learned from the other folds.

    With several training sets, their differences between right and left trials are added. `order`
    exchanges the weights between neurons, which gives an axis that carries no signal.
    """
    projection = np.zeros(len(side))
    for fold in range(FOLDS):
        axis, mean = 0, 0
        for trials in training_sets:
            train = trials[folds[trials] != fold]
            difference, average = difference_and_mean(activity, train, side)
            axis, mean = axis + difference, mean + average
        if order is not None:
            axis = axis[order]
        test = scored[folds[scored] == fold]
        projection[test] = activity[test] @ unit_axis(axis, [*unwanted, mean])
    return projection


def score(session):
    """Projections of all control and silenced trials, or None if the recording is too small.

    Returns the labels of the scored trials and arrays of hemispheres (left, right) x trials. The
    values are raw projections. `scale` turns them into units of the control signal.
    """
    side = session.instructed_right
    control = session.trials(config.CONTROL, any_delay=True)
    control_correct = session.trials(config.CONTROL, correct_only=True, any_delay=True)
    control_error = np.setdiff1d(control, control_correct)
    silenced = session.trials(config.BOTH, any_delay=True)
    right = session.in_right_hemisphere
    hemispheres = [session.neurons[~right], session.neurons[right]]
    if (
        session.per_side(silenced) < config.MIN_SILENCED_PER_SIDE
        or min(len(neurons) for neurons in hemispheres) < config.MIN_NEURONS
    ):
        return None

    rng = np.random.default_rng(SEED)
    fold_sets = [
        assign_folds((control_correct, control_error, silenced), side, rng)
        for _ in range(DIVISIONS)
    ]
    orders = [[rng.permutation(len(neurons)) for neurons in hemispheres] for _ in range(SHUFFLES)]
    activity = {}
    for name, window in WINDOWS.items():
        rates = session.rates(window)
        activity[name] = rates / (rates[control_correct].std(0) + config.RATE_OFFSET)
    scored = np.r_[control, silenced]

    def projections(window, training_sets, order=(None, None)):
        result = np.zeros((2, len(side)))
        for hemisphere, neurons in enumerate(hemispheres):
            own = activity[window][:, neurons]
            late, early = (
                activity[name][np.ix_(control_correct, neurons)].mean(0)
                for name in (LATE, "before the light")
            )
            light_effect = own[silenced].mean(0) - own[control].mean(0)
            unwanted = [np.ones(len(neurons)), late - early, light_effect]
            for folds in fold_sets:
                result[hemisphere] += (
                    project(own, unwanted, training_sets, folds, scored, side, order[hemisphere])
                    / DIVISIONS
                )
        return result[:, scored]

    scores = {
        "mouse": session.mouse,
        "trial": scored,
        "instructed_right": side[scored],
        "correct": session.correct[scored],
        "light": session.light[scored],
    }
    for window in WINDOWS:
        scores[CONTROL_AXIS + window] = projections(window, [control_correct])
    scores[JOINT_AXIS + LATE] = projections(LATE, [control_correct, silenced])
    scores[SHUFFLED_AXIS + LATE] = np.array(
        [projections(LATE, [control_correct], order) for order in orders]
    )
    return scores


def save_scores(recording, scores):
    folder = config.RESULTS / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{recording}.npz", **scores)


def load_scores(recording):
    """Scores of one recording, by name, or None if the recording was too small."""
    path = config.RESULTS / "scores" / f"{recording}.npz"
    if not path.exists():
        return None
    with np.load(path) as file:
        scores = {key: file[key] for key in file.files}
    scores["mouse"] = str(scores["mouse"])
    return scores


def load_group(paths):
    """Scores of all recordings that were large enough, by name, sorted by recording."""
    loaded = {path.stem: load_scores(path.stem) for path in paths}
    loaded = {recording: scores for recording, scores in loaded.items() if scores is not None}
    if not loaded:
        raise FileNotFoundError(
            f"No scores in {config.RESULTS / 'scores'}. Run analyses/single_trial_scores.py first."
        )
    return loaded


def toward_instructed(scores):
    """1 for right and -1 for left instructions: multiplies signals so that correct is positive."""
    return 2.0 * scores["instructed_right"] - 1


def half_distance_and_spread(scores, name):
    """Half the distance between correct control trials, and their standard deviation.

    Each has one value per hemisphere.
    """
    values = scores[name]
    trials = (scores["light"] == config.CONTROL) & scores["correct"]
    right = values[:, trials & (scores["instructed_right"] == 1)]
    left = values[:, trials & (scores["instructed_right"] == 0)]
    return (right.mean(1) - left.mean(1)) / 2, np.sqrt((right.var(1) + left.var(1)) / 2)


def separation(scores, name):
    """Half distance in standard deviations, one value per hemisphere."""
    distance, spread = half_distance_and_spread(scores, name)
    return distance / spread


def center(values, scores):
    """Subtracts the middle between left and right trials, separately for control and silenced."""
    centered = np.zeros_like(values)
    right = scores["instructed_right"] == 1
    for light in (config.CONTROL, config.BOTH):
        own = scores["light"] == light
        middle = (values[:, own & right].mean(1) + values[:, own & ~right].mean(1)) / 2
        centered[:, own] = values[:, own] - middle[:, None]
    return centered


def scale(scores, name):
    """Signal of each hemisphere on each trial, positive toward right, control average 1."""
    return center(scores[name], scores) / half_distance_and_spread(scores, name)[0][:, None]


def shared_covariance(left, right, side):
    """Covariance of the two hemispheres among trials with the same instruction."""
    total = 0
    for v in (0, 1):
        own = side == v
        count = own.sum()
        product = (left[own] - left[own].mean()) * (right[own] - right[own].mean())
        total += product.sum() * count / (count - 1)
    return total / len(side)
