"""Models of how the state is distributed over single trials (Figures 3D to 3F, Table S2).

The data are the signals of the two hemispheres on each trial, positive toward the instructed side
and with a control average of 1. In every model both hemispheres see the same state, and each adds
its own noise. Log likelihoods leave out the constant that all models share.
"""

import numpy as np
from numba import njit
from scipy.optimize import minimize

STEP = 1e-5
"""Step of the numerical derivatives."""
TINY = 1e-12
ABSENT_VARIANCE = 0.02**2
"""Variance of an absent state in the third model, small enough to count as zero."""

LOG_NOISE = (-3, 3)
LOG_ODDS = (-6, 6)
MEAN = (-3, 3)
LOG_SPREAD = (-4, 1.5)


@njit
def _pair(left, right, mean, variance, noise_left, noise_right):
    """Log density of one trial for a normally distributed state. All spreads are variances."""
    a = left - mean
    b = right - mean
    p = variance + noise_left
    q = variance + noise_right
    determinant = p * q - variance * variance
    distance = (q * a * a + p * b * b - 2 * variance * a * b) / determinant
    return -0.5 * (distance + np.log(determinant))


@njit
def _one_state(left, right, noise, mean, variance):
    loss = 0.0
    for i in range(len(left)):
        loss -= _pair(left[i], right[i], mean, variance, noise[0], noise[1])
    return loss


@njit
def _strong_or_rest(left, right, noise, log_odds, strength, strong_variance, rest_variance):
    """A fraction of trials around `strength`, the rest around zero."""
    fraction = 1 / (1 + np.exp(-log_odds))
    log_strong = np.log(fraction + TINY)
    log_rest = np.log(1 - fraction + TINY)
    loss = 0.0
    for i in range(len(left)):
        a = log_strong + _pair(left[i], right[i], strength, strong_variance, noise[0], noise[1])
        b = log_rest + _pair(left[i], right[i], 0.0, rest_variance, noise[0], noise[1])
        largest = max(a, b)
        loss -= largest + np.log(np.exp(a - largest) + np.exp(b - largest))
    return loss


@njit
def graded_loss(parameters, left, right, full_variance):
    """Parameters: log noise left and right, mean and log spread of the state."""
    noise = np.exp(2 * parameters[:2])
    return _one_state(left, right, noise, parameters[2], np.exp(2 * parameters[3]))


@njit
def full_or_absent_loss(parameters, left, right, full_variance):
    """Parameters: log noise left and right, log odds of a full state, log spread of the rest."""
    noise = np.exp(2 * parameters[:2])
    rest_variance = np.exp(2 * parameters[3])
    return _strong_or_rest(left, right, noise, parameters[2], 1.0, full_variance, rest_variance)


@njit
def full_wrong_or_absent_loss(parameters, left, right, full_variance):
    """Parameters: log noise left and right, log odds of full correct and full wrong states."""
    noise = np.exp(2 * parameters[:2])
    odds_correct = np.exp(parameters[2])
    odds_wrong = np.exp(parameters[3])
    total = 1 + odds_correct + odds_wrong
    loss = 0.0
    for i in range(len(left)):
        x, y = left[i], right[i]
        a = np.log(odds_correct / total) + _pair(x, y, 1.0, full_variance, noise[0], noise[1])
        b = np.log(odds_wrong / total) + _pair(x, y, -1.0, full_variance, noise[0], noise[1])
        c = np.log(1 / total) + _pair(x, y, 0.0, ABSENT_VARIANCE, noise[0], noise[1])
        largest = max(a, b, c)
        loss -= largest + np.log(np.exp(a - largest) + np.exp(b - largest) + np.exp(c - largest))
    return loss


def _with_gradient(loss):
    @njit
    def loss_and_gradient(parameters, left, right, full_variance):
        gradient = np.zeros(len(parameters))
        for j in range(len(parameters)):
            moved = parameters.copy()
            moved[j] += STEP
            above = loss(moved, left, right, full_variance)
            moved[j] -= 2 * STEP
            gradient[j] = (above - loss(moved, left, right, full_variance)) / (2 * STEP)
        return loss(parameters, left, right, full_variance), gradient

    return loss_and_gradient


_graded = _with_gradient(graded_loss)
_full_or_absent = _with_gradient(full_or_absent_loss)
_full_wrong_or_absent = _with_gradient(full_wrong_or_absent_loss)


def _first_guess_of_noise(signals):
    return [np.log(own.std()) - 0.15 for own in signals]


def _log_likelihood(loss, signals, starts, bounds, arguments, gradient=False):
    """Largest log likelihood over several starting points."""
    noise = _first_guess_of_noise(signals)
    fits = [
        minimize(
            loss,
            np.array(noise + list(start)),
            args=(signals[0], signals[1], *arguments),
            method="L-BFGS-B",
            jac=gradient,
            bounds=[LOG_NOISE, LOG_NOISE, *bounds],
        ).fun
        for start in starts
    ]
    return -float(min(fits))


def compare(signals, full_variance):
    """Log likelihood of the two full-state models minus that of the graded model.

    `signals` is hemispheres x trials and `full_variance` the variance of the shared state on
    correct control trials with the same instruction. Returns full or absent, then full, wrong or
    absent. Every model has four free parameters.
    """
    mean = float((signals[0].mean() + signals[1].mean()) / 2)
    fraction = np.clip(mean, 0.05, 0.9)
    log_odds = np.log(fraction / (1 - fraction))
    fixed = (full_variance,)
    graded = _log_likelihood(
        _graded, signals, [(mean, -1.0), (mean, -2.5)], [MEAN, LOG_SPREAD], fixed, gradient=True
    )
    full_or_absent = _log_likelihood(
        _full_or_absent,
        signals,
        [(log_odds, -1.0), (log_odds, -2.5)],
        [LOG_ODDS, LOG_SPREAD],
        fixed,
        gradient=True,
    )
    full_wrong_or_absent = _log_likelihood(
        _full_wrong_or_absent,
        signals,
        [(0.0, -1.5), (1.5, 0.0)],
        [LOG_ODDS, LOG_ODDS],
        fixed,
        gradient=True,
    )
    return np.array([full_or_absent - graded, full_wrong_or_absent - graded])


@njit
def _common_spread_loss(parameters, left, right, variance):
    noise = np.exp(2 * parameters[:2])
    return _one_state(left, right, noise, parameters[2], variance)


@njit
def _common_strength_loss(parameters, left, right, strength, strong_variance, rest_variance):
    noise = np.exp(2 * parameters[:2])
    return _strong_or_rest(
        left, right, noise, parameters[2], strength, strong_variance, rest_variance
    )


def graded_with_common_spread(signals, spread):
    """Log likelihood of a graded state with free mean and noise and a given standard deviation."""
    return _log_likelihood(
        _common_spread_loss, signals, [(float(signals.mean()),)], [MEAN], (spread**2,)
    )


def mixture_with_common_strength(signals, strength, full_variance, rest_spread):
    """Log likelihood of a state of the given strength on some trials, near zero on the others.

    The fraction of trials and the noise are free. `rest_spread` is the standard deviation of the
    state on the other trials.
    """
    fixed = (strength, strength**2 * full_variance, rest_spread**2)
    return _log_likelihood(_common_strength_loss, signals, [(-1.0,), (0.5,)], [LOG_ODDS], fixed)
