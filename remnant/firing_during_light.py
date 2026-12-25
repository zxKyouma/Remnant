"""Firing left while both hemispheres were silenced, and its relation to signal and performance."""

import numpy as np

from . import config, readout


def summed_rates(session):
    """Summed rate during bilateral silencing and in control trials, over neurons not excited.

    A neuron counts as excited if light on its own hemisphere alone raised its rate. These are
    probably the inhibitory neurons that the light drives.
    """
    rates = session.rates(config.DURING_LIGHT, session.neurons)
    control, left, right, both = (
        rates[session.light == light].mean(0)
        for light in (config.CONTROL, config.LEFT, config.RIGHT, config.BOTH)
    )
    own_side_silenced = np.where(session.in_right_hemisphere, right, left)
    not_excited = own_side_silenced <= control
    return both[not_excited].sum(), control[not_excited].sum()


def firing_of_mice(rates, trials, mice):
    """Firing left as a share of control. `mice` lists the recordings of each mouse."""
    pooled = [trials[own] @ rates[own] for own in mice]
    return np.array([silenced / control for silenced, control in pooled])


def correlations(recordings, rates, mice):
    """Correlations across mice, weighted by the number of silenced trials.

    Predicted with actual performance after firing left was taken out of both, firing left with
    actual performance, and firing left with the returned signal.
    """
    values = readout.performance_of_mice(recordings, mice)
    trials = values["silenced trials"]
    firing = firing_of_mice(rates, recordings.silenced_trials, mice)
    signal = np.array([recordings.pool(own)[1, 0] for own in mice])
    predicted, actual = (
        readout.without_linear_effect(values[name], firing, trials)
        for name in ("predicted", "actual")
    )
    return [
        readout.weighted_correlation(predicted, actual, trials),
        readout.weighted_correlation(firing, values["actual"], trials),
        readout.weighted_correlation(firing, signal, trials),
    ]
