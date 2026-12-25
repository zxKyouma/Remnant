"""One control and one silenced trial of a clear recording, with the spikes of all neurons."""

import numpy as np

from . import config
from .neurons import active_neurons
from .over_time import within
from .shared_state import side_difference

MIN_SILENCED = 40


def clearest_recording(measured):
    """The recording in which left and right control trials differed most clearly.

    `measured` holds the results of `signal_over_time.single_trial_signal`.
    """
    large = [m for m in measured if len(m["silenced"]) >= MIN_SILENCED]
    return max(large, key=lambda m: m["separation"])


def median_right_trials(session, measured):
    """The correct right trial with the median late signal, among control and silenced trials."""
    late = within(measured["time"], config.LATE_DELAY)
    signal = measured["signal"][:, :, late].astype(np.float32).mean((0, 2))
    chosen = []
    for trials in (measured["control"], measured["silenced"]):
        own = trials[(session.instructed_right[trials] == 1) & session.correct[trials]]
        chosen.append(own[np.argsort(signal[own])[len(own) // 2]])
    return chosen


def neurons_by_preference(session):
    """Neurons of the right and then the left hemisphere, each from left to right preference."""
    neurons, _ = active_neurons(session)
    correct = session.trials(config.CONTROL, correct_only=True)
    rates = session.rates(config.LATE_DELAY, neurons)
    preference = side_difference(rates, correct, session.instructed_right) / (
        rates[correct].std(0) + config.RATE_OFFSET
    )
    in_right = neurons >= session.first_right_neuron
    order = np.lexsort((preference, ~in_right))
    return neurons[order], in_right[order]
