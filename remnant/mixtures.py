"""Is a state of one common strength on some trials better than a graded state on all of them?

Unlike in `state_models.compare`, all recordings share the strength of the state, and the spread of
the graded state and of the remaining trials is chosen from a few values.
"""

import numpy as np

from . import config, resampling, single_trials, state_models
from .simulated_states import full_state_variance, is_readable

WINDOWS = ("0.2-0.5", "0.5-0.9", "0.7-0.9", "0.9-1.2", "1.2-1.5")
"""Seconds after the end of the light. The last two follow the Go cue."""
STRENGTHS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1)
GRADED_SPREADS = (0.2, 0.3, 0.4, 0.5, 0.6)
REST_SPREADS = (0.02, 0.2, 0.4)
"""Standard deviation of the state on the remaining trials. The first counts as empty."""
DRAWS = 3000


def fit(scores, window):
    """Log likelihoods of one recording, or None if the sides are not well separated.

    Returns the mouse, one value for each spread of the graded state, and strengths x spreads of
    the remaining trials.
    """
    axis = single_trials.CONTROL_AXIS + window
    if not is_readable(scores, axis):
        return None
    signal = single_trials.scale(scores, axis)
    variance = full_state_variance(signal, scores)
    silenced = scores["light"] == config.BOTH
    own = signal[:, silenced] * single_trials.toward_instructed(scores)[silenced]
    graded = [state_models.graded_with_common_spread(own, spread) for spread in GRADED_SPREADS]
    mixture = [
        [
            state_models.mixture_with_common_strength(own, strength, variance, spread)
            for spread in REST_SPREADS
        ]
        for strength in STRENGTHS
    ]
    return scores["mouse"], np.array(graded), np.array(mixture)


def _against_graded(mixture, graded):
    """Difference at each strength, and at the best strength with its interval.

    The interval allows for the choice of the strength, which is repeated in every draw.
    """
    best = mixture.max(1)
    low, high = np.percentile((best - graded)[1:], [2.5, 97.5])
    difference = mixture[0] - graded[0]
    return {
        "by strength": dict(zip(map(str, STRENGTHS), difference.tolist())),
        "best strength": STRENGTHS[int(np.argmax(difference))],
        "at best strength": float(difference.max()),
        "interval": {"low": float(low), "high": float(high)},
    }


def compare(fits, rng):
    """Mixture minus graded state for all recordings, with a scattered and with an empty rest."""
    mice = [mouse for mouse, _, _ in fits]
    draws = resampling.bootstrap_weights(mice, DRAWS, seed=rng)
    graded = (draws @ np.array([g for _, g, _ in fits])).max(1)
    mixture = np.einsum("dr,rsj->dsj", draws, np.array([m for _, _, m in fits]))
    return {
        "recordings and mice": [len(fits), len(set(mice))],
        "scattered rest": _against_graded(mixture.max(2), graded),
        "empty rest": _against_graded(mixture[:, :, 0], graded),
    }
