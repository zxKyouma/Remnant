"""Bootstrap over mice, then over the recordings of each mouse."""

import numpy as np

from . import config


def bootstrap_weights(mice, draws=config.BOOTSTRAPS, seed=0):
    """Weight of each recording in each draw. Row 0 is the data as recorded."""
    rng = np.random.default_rng(seed)
    mice = np.asarray(mice)
    recordings = [np.flatnonzero(mice == mouse) for mouse in np.unique(mice)]
    weights = np.zeros((draws + 1, len(mice)))
    weights[0] = 1
    for draw in range(1, draws + 1):
        for mouse in rng.integers(0, len(recordings), len(recordings)):
            own = recordings[mouse]
            np.add.at(weights[draw], own[rng.integers(0, len(own), len(own))], 1)
    return weights


def summary(values, level=95):
    """Estimate (row 0) with the percentile interval of the draws (all other rows)."""
    tail = (100 - level) / 2
    low, high = np.nanpercentile(values[1:], [tail, 100 - tail])
    return {"value": float(values[0]), "low": float(low), "high": float(high)}
