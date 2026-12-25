"""Previous lick and a drifting side preference estimated in one model (Note S3).

Logistic model of the licks. Each type of light has its own weights of the instructed side, the
previous lick, earlier licks and a constant, and these vary between mice and between recordings.
Each recording also has its own preference, a drift on all trials and a second drift that acts only
when both hemispheres are silenced. The size and the duration of both drifts are estimated.

The posterior is sampled with Polya-Gamma variables (Polson, Scott and Windle, 2013), which make
the model linear and normal given one extra variable per trial.
"""

import math

import numpy as np
from numba import njit

from . import choice_regression as regression
from . import choices, config

STEPS = 2400
BURN_IN = 700
KEPT_EVERY = 4

REGRESSORS = 6
LIGHTS = 4
PREVIOUS_LICK = 1
# Limits of the duration of a drift, in trials.
SHORTEST_DRIFT, LONGEST_DRIFT = 5, 500

# Point at which the two series for the density of a Polya-Gamma variable are exchanged.
SERIES_CHANGE = 0.64


@njit(cache=True)
def _series_term(n, x):
    k = n + 0.5
    if x > SERIES_CHANGE:
        return np.pi * k * np.exp(-k * k * np.pi**2 * x / 2)
    return np.pi * k * (2 / np.pi / x) ** 1.5 * np.exp(-2 * k * k / x)


@njit(cache=True)
def _log_normal_cdf(x):
    if x > -30:
        return math.log(max(0.5 * math.erfc(-x / math.sqrt(2.0)), 1e-300))
    return -x * x / 2 - math.log(-x) - 0.9189385332


@njit(cache=True)
def _truncated_inverse_gaussian(z):
    """Draw below SERIES_CHANGE."""
    t = SERIES_CHANGE
    if z < 1 / t:
        while True:
            while True:
                first = np.random.exponential()
                second = np.random.exponential()
                if first * first <= 2 * second / t:
                    break
            x = t / (1 + t * first) ** 2
            if np.random.random() <= np.exp(-0.5 * z * z * x):
                return x
    mean = 1 / z
    while True:
        y = np.random.standard_normal() ** 2
        x = mean + 0.5 * mean * mean * y
        x -= 0.5 * mean * np.sqrt(4 * mean * y + (mean * y) ** 2)
        if np.random.random() > mean / (mean + x):
            x = mean * mean / x
        if x <= t:
            return x


@njit(cache=True)
def polya_gamma(z):
    """One draw from the Polya-Gamma(1, z) distribution with the method of Devroye."""
    z = abs(z) * 0.5
    t = SERIES_CHANGE
    rate = np.pi**2 / 8 + z * z / 2
    root = np.sqrt(1 / t)
    upper = _log_normal_cdf(root * (t * z - 1))
    lower = _log_normal_cdf(-root * (t * z + 1))
    start = np.log(rate) + rate * t
    ratio = 4 / np.pi * (np.exp(start - z + upper) + np.exp(start + z + lower))
    from_tail = 1 / (1 + ratio)
    while True:
        if np.random.random() < from_tail:
            x = t + np.random.exponential() / rate
        else:
            x = _truncated_inverse_gaussian(z)
        total = _series_term(0, x)
        y = np.random.random() * total
        n = 0
        while True:
            n += 1
            if n % 2 == 1:
                total -= _series_term(n, x)
                if y <= total:
                    return 0.25 * x
            else:
                total += _series_term(n, x)
                if y > total:
                    break


@njit(cache=True)
def _kept(gap, duration):
    """Share of a drift that is kept over a gap between trials."""
    kept = np.exp(-1 / duration)
    return kept if gap == 1 else kept ** int(gap)


@njit(cache=True)
def _filter_drift(target, precision, gap, size, duration, mean, variance):
    """Kalman filter of one recording. Fills mean and variance, returns the log likelihood."""
    size2 = size * size
    log_likelihood = 0.0
    a = 0.0
    v = size2
    product = 1.0
    for t in range(len(target)):
        if t > 0:
            kept = _kept(gap[t], duration)
            a = kept * a
            v = kept * kept * v + size2 * (1 - kept * kept)
        if precision[t] > 0:
            total = v + 1 / precision[t]
            error = target[t] - a
            product *= total
            log_likelihood -= 0.5 * error * error / total
            if product > 1e200:
                log_likelihood -= 0.5 * np.log(product)
                product = 1.0
            gain = v / total
            a = a + gain * error
            v = v * (1 - gain)
        mean[t] = a
        variance[t] = v
    return log_likelihood - 0.5 * np.log(product)


@njit(cache=True)
def _draw_drift(gap, size, duration, mean, variance, drift):
    """Draws the drift of one recording backward in time, given the filter."""
    n = len(mean)
    size2 = size * size
    drift[n - 1] = mean[n - 1] + np.sqrt(variance[n - 1]) * np.random.standard_normal()
    for t in range(n - 2, -1, -1):
        kept = _kept(gap[t + 1], duration)
        step = size2 * (1 - kept * kept) + 1e-12
        v = 1 / (1 / variance[t] + kept * kept / step)
        a = v * (mean[t] / variance[t] + kept * drift[t + 1] / step)
        drift[t] = a + np.sqrt(v) * np.random.standard_normal()


@njit(cache=True)
def _filter_all(target, precision, gap, starts, size, duration, mean, variance):
    log_likelihood = 0.0
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        log_likelihood += _filter_drift(
            target[a:b], precision[a:b], gap[a:b], size, duration, mean[a:b], variance[a:b]
        )
    return log_likelihood


@njit(cache=True)
def _draw_normal(precision, shift):
    """One draw from the normal distribution with mean precision^-1 shift."""
    root = np.linalg.cholesky(precision)
    z = np.linalg.solve(root, shift)
    return np.linalg.solve(root.T, z + np.random.standard_normal(len(shift)))


@njit(cache=True)
def _draw_spread(sum_of_squares, count):
    return np.sqrt((0.01 + 0.5 * sum_of_squares) / np.random.gamma(1.0 + count / 2))


@njit(cache=True)
def _draw_weights(precision, shift, mouse, average, of_mouse, of_recording, sd_mouse, sd_recording):
    """Weights for one type of light: average, then mice, then recordings, then their spreads."""
    recordings, mice, size = len(of_recording), len(of_mouse), len(average)
    between_recordings = np.diag(1 / sd_recording**2)
    between_mice = np.diag(1 / sd_mouse**2)
    mouse_precision = np.zeros((mice, size, size))
    mouse_shift = np.zeros((mice, size))
    for i in range(recordings):
        gain = precision[i] @ np.linalg.inv(precision[i] + between_recordings)
        mouse_precision[mouse[i]] += precision[i] - gain @ precision[i]
        mouse_shift[mouse[i]] += shift[i] - gain @ shift[i]
    total_precision = np.eye(size) * 0.04
    total_shift = np.zeros(size)
    for m in range(mice):
        gain = mouse_precision[m] @ np.linalg.inv(mouse_precision[m] + between_mice)
        total_precision += mouse_precision[m] - gain @ mouse_precision[m]
        total_shift += mouse_shift[m] - gain @ mouse_shift[m]
    average[:] = _draw_normal(0.5 * (total_precision + total_precision.T), total_shift)
    for m in range(mice):
        own = mouse_precision[m] + between_mice
        of_mouse[m] = _draw_normal(0.5 * (own + own.T), mouse_shift[m] + between_mice @ average)
    for i in range(recordings):
        center = np.ascontiguousarray(of_mouse[mouse[i]])
        of_recording[i] = _draw_normal(
            precision[i] + between_recordings, shift[i] + between_recordings @ center
        )
    for k in range(size):
        squares = 0.0
        for i in range(recordings):
            squares += (of_recording[i, k] - of_mouse[mouse[i], k]) ** 2
        sd_recording[k] = _draw_spread(squares, recordings)
        squares = 0.0
        for m in range(mice):
            squares += (of_mouse[m, k] - average[k]) ** 2
        sd_mouse[k] = _draw_spread(squares, mice)


@njit(cache=True)
def _update_drift(target, precision, gap, starts, size, duration, step, mean, variance, drift):
    """Two proposals for size and duration, then a new drift. Returns both and the acceptances."""
    accepted = 0
    current = _filter_all(target, precision, gap, starts, size, duration, mean, variance)
    for _ in range(2):
        new_size = size * np.exp(step * np.random.standard_normal())
        new_duration = duration * np.exp(1.5 * step * np.random.standard_normal())
        if new_duration < SHORTEST_DRIFT or new_duration > LONGEST_DRIFT:
            continue
        new = _filter_all(target, precision, gap, starts, new_size, new_duration, mean, variance)
        prior = np.log(new_size / size) - (new_size**2 - size**2) / 4.5
        if np.log(np.random.random()) < new - current + prior:
            size, duration, current = new_size, new_duration, new
            accepted += 1
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        _filter_drift(
            target[a:b], precision[a:b], gap[a:b], size, duration, mean[a:b], variance[a:b]
        )
        _draw_drift(gap[a:b], size, duration, mean[a:b], variance[a:b], drift[a:b])
    return size, duration, accepted


@njit(cache=True)
def _effect_of_previous_lick(x, light, linear, other, weight, average):
    """Average effect in percentage points for control and for silenced trials."""
    total, count = np.zeros(LIGHTS), np.zeros(LIGHTS)
    for t in range(len(light)):
        j = light[t]
        if j == config.CONTROL or j == config.BOTH:
            rest = linear[t] - x[t, PREVIOUS_LICK] * weight[t] + other[t]
            pull = average[j, PREVIOUS_LICK]
            total[j] += (1 / (1 + np.exp(-rest - pull)) - 1 / (1 + np.exp(-rest + pull))) / 2
            count[j] += 1
    return (
        100 * total[config.CONTROL] / count[config.CONTROL],
        100 * total[config.BOTH] / count[config.BOTH],
    )


@njit(cache=True)
def _sample(x, light, right, gap, starts, mouse, mice, seed, steps, burn_in):
    np.random.seed(seed)
    recordings, trials = len(starts) - 1, len(right)
    silenced = light == config.BOTH
    of_recording = np.zeros((recordings, LIGHTS, REGRESSORS))
    of_mouse = np.zeros((mice, LIGHTS, REGRESSORS))
    average = np.zeros((LIGHTS, REGRESSORS))
    sd_recording = np.full((LIGHTS, REGRESSORS), 0.2)
    sd_mouse = np.full((LIGHTS, REGRESSORS), 0.2)
    preference = np.zeros(recordings)
    sd_preference = 0.3
    # Row 0 is the drift on all trials and row 1 the one that acts on silenced trials only.
    drifts = np.zeros((2, trials))
    sizes, durations = np.array([0.4, 0.4]), np.array([40.0, 40.0])
    step, accepted = np.array([0.35, 0.35]), np.zeros(2)

    omega = np.zeros(trials)
    linear = np.zeros(trials)
    mean, variance = np.zeros(trials), np.zeros(trials)
    target, precision = np.zeros(trials), np.zeros(trials)
    kept = np.zeros(((steps - burn_in) // KEPT_EVERY, 2))

    for iteration in range(steps):
        products = np.zeros((recordings, LIGHTS, REGRESSORS, REGRESSORS))
        with_lick = np.zeros((recordings, LIGHTS, REGRESSORS))
        for i in range(recordings):
            for t in range(starts[i], starts[i + 1]):
                j = light[t]
                other = preference[i] + drifts[0, t] + (drifts[1, t] if silenced[t] else 0.0)
                log_odds = other
                for k in range(REGRESSORS):
                    log_odds += x[t, k] * of_recording[i, j, k]
                omega[t] = polya_gamma(log_odds)
                residual = right[t] - 0.5 - omega[t] * other
                for k in range(REGRESSORS):
                    with_lick[i, j, k] += x[t, k] * residual
                    for m in range(REGRESSORS):
                        products[i, j, k, m] += omega[t] * x[t, k] * x[t, m]
        for j in range(LIGHTS):
            _draw_weights(
                products[:, j].copy(),
                with_lick[:, j].copy(),
                mouse,
                average[j],
                of_mouse[:, j],
                of_recording[:, j],
                sd_mouse[j],
                sd_recording[j],
            )

        squares = 0.0
        for i in range(recordings):
            own_precision, own_shift = 1 / sd_preference**2, 0.0
            for t in range(starts[i], starts[i + 1]):
                linear[t] = 0.0
                for k in range(REGRESSORS):
                    linear[t] += x[t, k] * of_recording[i, light[t], k]
                both = linear[t] + drifts[0, t] + (drifts[1, t] if silenced[t] else 0.0)
                own_precision += omega[t]
                own_shift += right[t] - 0.5 - omega[t] * both
            preference[i] = own_shift / own_precision
            preference[i] += np.random.standard_normal() / np.sqrt(own_precision)
            squares += preference[i] ** 2
        sd_preference = _draw_spread(squares, recordings)

        for d in range(2):
            for i in range(recordings):
                for t in range(starts[i], starts[i + 1]):
                    other_drift = drifts[1 - d, t] if (d == 1 or silenced[t]) else 0.0
                    precision[t] = omega[t] if (d == 0 or silenced[t]) else 0.0
                    target[t] = (right[t] - 0.5) / omega[t] - linear[t] - preference[i]
                    target[t] -= other_drift
            sizes[d], durations[d], count = _update_drift(
                target,
                precision,
                gap,
                starts,
                sizes[d],
                durations[d],
                step[d],
                mean,
                variance,
                drifts[d],
            )
            accepted[d] += count
            if iteration < burn_in and iteration % 50 == 49:
                if accepted[d] / 100 > 0.35:
                    step[d] *= 1.25
                elif accepted[d] / 100 < 0.15:
                    step[d] *= 0.8
                accepted[d] = 0

        row = (iteration - burn_in) // KEPT_EVERY
        if iteration >= burn_in and (iteration - burn_in) % KEPT_EVERY == 0 and row < len(kept):
            other = np.zeros(trials)
            weight = np.zeros(trials)
            for i in range(recordings):
                for t in range(starts[i], starts[i + 1]):
                    other[t] = preference[i] + drifts[0, t]
                    other[t] += drifts[1, t] if silenced[t] else 0.0
                    weight[t] = of_recording[i, light[t], PREVIOUS_LICK]
            kept[row] = _effect_of_previous_lick(x, light, linear, other, weight, average)
    return kept


def effect_of_previous_lick(recordings, seed, steps=STEPS, burn_in=BURN_IN):
    """Samples of the effect in percentage points: samples x (control, both silenced)."""
    tables, light, right, gap, starts = [], [], [], [], [0]
    for recording in recordings:
        trials = regression.usable_trials(recording)
        table = regression.regressors(recording, trials)[:, : REGRESSORS - 1]
        tables.append(np.column_stack([table, np.ones(len(trials))]))
        light.append(recording.light[trials])
        right.append(recording.lick[trials] > 0)
        gap.append(np.r_[1, np.diff(trials)])
        starts.append(starts[-1] + len(trials))
    mouse = np.unique(choices.mice(recordings), return_inverse=True)[1]
    return _sample(
        np.concatenate(tables),
        np.concatenate(light).astype(np.int64),
        np.concatenate(right).astype(float),
        np.concatenate(gap).astype(float),
        np.array(starts),
        mouse.astype(np.int64),
        int(mouse.max() + 1),
        seed,
        steps,
        burn_in,
    )
