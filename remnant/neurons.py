"""Side preference of single neurons and the example neurons of Figure 1C."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import config
from .over_time import TRIAL_WINDOW, binned_rates, split_in_halves, within
from .shared_state import side_difference

BIN_WIDTH = 0.05
MIN_RATE = 1.0
MIN_CONTROL_PER_SIDE = 20
SELECTIVE = 4.0

LIGHT_WINDOW = (0.1, 0.8)
SAMPLE_ONSET = -1.3

EXAMPLES = 3
EXAMPLE_RATES = (4.0, 40.0)
EXAMPLE_MIN_SILENCED = 30
EXAMPLE_TRIALS = 15
EXAMPLE_SMOOTHING = 5


def active_neurons(session):
    """Neurons above 1 spike/s and their rates."""
    rate = session.rates((-1.0, 1.7), session.neurons).mean(0)
    active = rate > MIN_RATE
    return session.neurons[active], rate[active]


def side_preference(session, seed=0):
    """Preference of each neuron over time, in standard deviations, or None if too small.

    One random half of the control trials gives the size of the late preference in standard errors
    and its sign ("late_t", positive for right). Positive preferences point to that side.
    """
    side = session.instructed_right
    control = session.trials(config.CONTROL)
    silenced = session.trials(config.BOTH)
    neurons, mean_rate = active_neurons(session)
    if (
        session.per_side(control) < MIN_CONTROL_PER_SIDE
        or session.per_side(silenced) < config.MIN_SILENCED_PER_SIDE
        or len(neurons) < config.MIN_NEURONS
    ):
        return None

    rates, time = binned_rates(session, neurons, TRIAL_WINDOW, BIN_WIDTH)
    late = rates[:, :, within(time, config.LATE_DELAY)].mean(2)
    spread = late[control].std(0) + config.RATE_OFFSET
    choosing, shown = split_in_halves(control, side, np.random.default_rng(seed))
    late_t = side_difference(late, choosing, side) / standard_error(late, choosing, side)

    def preference(trials):
        return side_difference(rates, trials, side) * (np.sign(late_t) / spread)[:, None]

    return {
        "recording": session.name,
        "neuron": neurons,
        "rate": mean_rate,
        "silenced_trials": len(silenced),
        "time": time,
        "late_t": late_t,
        "choosing": preference(choosing),
        "control": preference(shown),
        "silenced": preference(silenced),
    }


def standard_error(activity, trials, side):
    variance = sum(
        activity[trials[side[trials] == v]].var(0, ddof=1) / (side[trials] == v).sum()
        for v in (0, 1)
    )
    return np.sqrt(variance) + 1e-9


def order_by_onset(preference, time):
    """Order of neurons by the time at which the smoothed preference reaches half its maximum."""
    smooth = gaussian_filter1d(preference, 2, axis=1)
    after_sample = time > SAMPLE_ONSET
    half = np.where(after_sample, smooth, -np.inf).max(1) / 2
    onset = np.argmax(after_sample & (smooth >= half[:, None]), axis=1)
    late = smooth[:, within(time, config.LATE_DELAY)].mean(1)
    return np.lexsort((-late, onset))


def choose_examples(mice, late_t, rate, silenced_trials):
    """The neurons with the clearest preference on control trials, one from each mouse."""
    allowed = (
        (rate > EXAMPLE_RATES[0])
        & (rate < EXAMPLE_RATES[1])
        & (silenced_trials >= EXAMPLE_MIN_SILENCED)
    )
    chosen = []
    for neuron in np.argsort(-np.abs(late_t) * allowed):
        if mice[neuron] not in [mice[other] for other in chosen]:
            chosen.append(int(neuron))
        if len(chosen) == EXAMPLES:
            return chosen
    return chosen


def example_neuron(session, neuron, rng):
    """Spikes on random trials and average rate, each control, silenced x left, right."""
    side = session.instructed_right
    counts = session.counts[:, neuron].astype(float)
    bins = counts.shape[1]
    spikes = np.zeros((2, 2, EXAMPLE_TRIALS, bins), np.uint8)
    rates = np.zeros((2, 2, bins))
    for i, light in enumerate((config.CONTROL, config.BOTH)):
        trials = session.trials(light)
        for v in (0, 1):
            own = trials[side[trials] == v]
            shown = rng.permutation(own)[:EXAMPLE_TRIALS]
            spikes[i, v, : len(shown)] = counts[shown]
            rates[i, v] = gaussian_filter1d(counts[own].mean(0) / config.BIN, EXAMPLE_SMOOTHING)
    return spikes, rates
