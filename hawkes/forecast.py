"""Forecasts of the number of events in the next seconds, and simple competitors of the model.

Two limits of the Hawkes process are the competitors:

* p = 0: a Poisson process whose rate follows a time-of-day curve;
* p = 1 with no background: an exponential moving average of the event rate.

The moving average can also be corrected by the curve s(t): lambda*(t) = s(t) * x(t), where x is
the moving average of the events weighted by 1 / s, started at 1. A constant curve gives the plain
moving average, started at the usual level instead of zero.
"""

import numpy as np
from numba import njit
from scipy.optimize import minimize_scalar

from .likelihood import Fit, excitation


def expected_counts(result: Fit, events, times, window):
    """Expected number of events in (t, t + window] for each t, given the events up to t.

    With exponential kernels the mean intensity solves a linear equation, so the forecast is a
    linear function of the current excitation of each kernel. The background must be linear within
    each window, which holds when no window crosses a knot.
    """
    background = result.model.background
    direct = (background.integral(times + window) - background.integral(times)) @ result.coef
    if result.p.size == 0:
        return direct
    level = background.values(times) @ result.coef
    slope = 2 * (direct / window - level) / window
    after = np.nextafter(times, np.inf)  # events at t belong to the past
    state = np.column_stack([p * b * excitation(after, events, b)[0]
                             for p, b in zip(result.p, result.beta)])
    # dE/dt = M E + jump * background, where E holds the mean excitation of each kernel. The
    # answer needs the first three repeated integrals of exp(M t) over the window.
    jump = result.p * result.beta
    matrix = np.outer(jump, np.ones(jump.size)) - np.diag(result.beta)
    values, vectors = np.linalg.eig(matrix)
    inverse = np.linalg.inv(vectors)
    x = values * window
    once = window * np.where(np.abs(x) > 1e-8, np.expm1(x) / np.where(x == 0, 1, x), 1 + x / 2)
    twice = np.where(np.abs(x) > 1e-4, (once - window) / np.where(x == 0, 1, values),
                     window**2 / 2 * (1 + x / 3))
    thrice = np.where(np.abs(x) > 1e-2, (twice - window**2 / 2) / np.where(x == 0, 1, values),
                      window**3 / 6 * (1 + x / 4 + x**2 / 20))
    row = vectors.sum(axis=0)
    from_state = ((row * once) @ inverse).real
    from_level = ((row * twice) @ inverse @ jump).real
    from_slope = ((row * thrice) @ inverse @ jump).real
    return direct + state @ from_state + from_level * level + from_slope * slope


@njit(cache=True)
def _ewma_loglik(events, horizon, beta, knots, curve):
    """Log-likelihood of s(t) * x(t), integrated exactly between events and knots."""
    total, x, now, i = 0.0, 1.0, 0.0, 0
    fresh = 0.0  # jumps at the current time: simultaneous events do not excite each other
    for k in range(knots.size - 1):
        slope = (curve[k + 1] - curve[k]) / (knots[k + 1] - knots[k])
        end = min(knots[k + 1], horizon)
        while True:
            is_event = i < events.size and events[i] <= end
            if now >= end and not is_event:
                break
            stop = events[i] if is_event else end
            wait = stop - now
            start_rate = curve[k] + slope * (now - knots[k])
            u = beta * wait
            decay = np.exp(-u)
            if u > 1e-4:
                area = start_rate * (1 - decay) / beta + slope * (1 - decay * (1 + u)) / beta**2
            else:
                area = start_rate * wait * (1 - u / 2) + slope * wait**2 / 2 * (1 - 2 * u / 3)
            total -= x * area
            x *= decay
            now = stop
            if wait > 0:
                fresh = 0.0
            if is_event:
                rate = curve[k] + slope * (now - knots[k])
                total += np.log(rate * (x - fresh))
                x += beta / rate
                fresh += beta / rate
                i += 1
    return total


def ewma_loglik(events, horizon, beta, knots, curve):
    return _ewma_loglik(np.asarray(events, dtype=float), float(horizon), float(beta),
                        np.asarray(knots, dtype=float), np.asarray(curve, dtype=float))


def ewma_counts(events, times, window, beta, knots, curve):
    """Forecast of the corrected moving average: x(t) times the integral of the curve."""
    fine = np.linspace(0, window, 9)
    rates = np.interp(times[:, None] + fine, knots, curve)
    area = np.trapezoid(rates, dx=window / 8, axis=1)
    x = np.exp(-beta * times) + beta * weighted_excitation(
        np.nextafter(times, np.inf), events, 1 / np.interp(events, knots, curve), beta)
    return x * area


@njit(cache=True)
def weighted_excitation(targets, sources, weights, beta):
    """Sum of w * exp(-beta * (t - s)) over the sources s strictly before each target t."""
    out = np.empty(targets.size)
    a = now = 0.0
    j = 0
    for i in range(targets.size):
        while j < sources.size and sources[j] < targets[i]:
            a = a * np.exp(-beta * (sources[j] - now)) + weights[j]
            now = sources[j]
            j += 1
        a *= np.exp(-beta * (targets[i] - now))
        now = targets[i]
        out[i] = a
    return out


def best_decay(loss, low=1e-5, high=1e5, n_grid=41):
    """Minimise a function of beta: coarse grid on a log scale, then a local search."""
    grid = np.linspace(np.log(low), np.log(high), n_grid)
    scores = [loss(np.exp(g)) for g in grid]
    k = int(np.nanargmin(scores))
    around = (grid[max(k - 1, 0)], grid[min(k + 1, n_grid - 1)])
    res = minimize_scalar(lambda g: loss(np.exp(g)), bounds=around, method="bounded",
                          options={"xatol": 1e-3})
    return float(np.exp(res.x if res.fun <= scores[k] else grid[k]))


def poisson_deviance(observed, expected):
    """Mean deviance of count forecasts: 0 for a perfect forecast, lower is better."""
    observed = np.asarray(observed, dtype=float)
    expected = np.maximum(expected, 1e-9)
    logs = np.where(observed > 0, observed * np.log(np.maximum(observed, 1) / expected), 0.0)
    return float(2 * np.mean(logs - observed + expected))
