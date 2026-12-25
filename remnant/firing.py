"""Overall firing during and after bilateral silencing, whichever side was instructed."""

import numpy as np

from . import config

WINDOWS = {"late": config.LATE_DELAY, "light": config.DURING_LIGHT}


def summed_rate(session, neurons, light, window):
    """Summed rate of the neurons in spikes/s, with the same weight for left and right trials."""
    trials = session.trials(light)
    side = session.instructed_right[trials]
    rate = session.rates(window, neurons)[trials].sum(1)
    return (rate[side == 0].mean() + rate[side == 1].mean()) / 2


def control_and_silenced(session, neurons):
    """Summed rates by name of the window, each a pair of values for control and silenced trials."""
    return {
        name: [
            summed_rate(session, neurons, light, window) for light in (config.CONTROL, config.BOTH)
        ]
        for name, window in WINDOWS.items()
    }


def silenced_over_control(rates, silenced_trials, weights):
    """Ratio of the summed rates. Each recording counts by its number of silenced trials."""
    sums = (weights * silenced_trials) @ np.asarray(rates)
    return sums[:, 1] / sums[:, 0]
