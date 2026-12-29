"""Simulation of a Hawkes process with an exponential kernel.

Conditional intensity at time t, given the events t_i that occurred strictly before t:

    lambda*(t) = lam + p * sum_{t_i < t} beta * exp(-beta * (t - t_i))

* ``lam``   background intensity: rate of the events that nothing in the past explains (1/s);
* ``p``     branching ratio: mean number of events directly triggered by one event (no unit);
* ``beta``  decay rate of the excitation (1/s), so that 1 / beta is the mean triggering delay.

Many papers write (mu, alpha, beta) for (lam, p * beta, beta).
"""

from __future__ import annotations

import math

import numpy as np


def intensity(t: float, events: np.ndarray, lam: float, p: float, beta: float) -> float:
    """Conditional intensity lambda*(t) at one time t.

    ``events`` holds event times in increasing order, possibly some at or after t. Only the
    strict past counts: an event does not excite itself.
    """
    past = np.asarray(events, dtype=float)
    past = past[past < t]
    return float(lam + p * beta * np.exp(-beta * (t - past)).sum())


def mean_intensity(lam: float, p: float) -> float:
    """Mean intensity of the stationary process.

    Raises ValueError when no stationary regime exists.
    """
    if not 0 <= p < 1:
        raise ValueError(f"a stationary process needs 0 <= p < 1, got p = {p}")
    return lam / (1 - p)


def simulate_hawkes(
    lam: float, p: float, beta: float, horizon: float, rng: np.random.Generator
) -> np.ndarray:
    """Simulate one path on (0, horizon] by thinning (Ogata, 1981), with no event before time 0.

    ``rng`` is the only source of randomness. Returns the event times as a 1-D float array,
    strictly increasing, empty if nothing happens.

    Raises ValueError unless lam > 0, 0 <= p < 1, beta > 0 and horizon > 0.
    """
    if not (lam > 0 and 0 <= p < 1 and beta > 0 and horizon > 0):
        raise ValueError("need lam > 0, 0 <= p < 1, beta > 0 and horizon > 0")
    times = []
    t = 0.0
    excitation = 0.0  # p * beta * sum of exp(-beta * (t - t_i)): all the past in one number
    while True:
        # Without a new event the intensity only decreases, so its current value bounds it.
        bound = lam + excitation
        wait = rng.exponential(1 / bound)
        t += wait
        if t > horizon:
            return np.array(times, dtype=float)
        excitation *= math.exp(-beta * wait)
        if rng.random() * bound <= lam + excitation:
            times.append(t)
            excitation += p * beta
        # A rejected candidate still moves time forward: nothing happened up to t.


def simulate_multivariate(
    lam: np.ndarray, p: np.ndarray, beta: np.ndarray, horizon: float, rng: np.random.Generator
) -> tuple[np.ndarray, ...]:
    """Simulate several streams that excite each other, by the same thinning.

    ``p[a, b]`` is the mean number of events of stream a directly triggered by one event of
    stream b, with decay ``beta[a, b]``. Stationary when the spectral radius of ``p`` is below 1.
    Returns one array of times per stream.
    """
    lam, p, beta = (np.asarray(x, dtype=float) for x in (lam, p, beta))
    if np.any(lam < 0) or lam.sum() <= 0 or np.any(p < 0) or np.any(beta <= 0) or horizon <= 0:
        raise ValueError("need lam >= 0 with a positive sum, p >= 0, beta > 0 and horizon > 0")
    if np.abs(np.linalg.eigvals(p)).max() >= 1:
        raise ValueError("a stationary process needs a spectral radius of p below 1")
    times = [[] for _ in lam]
    t, excitation = 0.0, np.zeros_like(p)
    while True:
        bound = lam.sum() + excitation.sum()
        wait = rng.exponential(1 / bound)
        t += wait
        if t > horizon:
            return tuple(np.array(x, dtype=float) for x in times)
        excitation *= np.exp(-beta * wait)
        # One uniform draw decides both whether the candidate is kept and in which stream.
        level = np.cumsum(lam + excitation.sum(axis=1))
        a = int(np.searchsorted(level, rng.random() * bound, side="left"))
        if a < lam.size:
            times[a].append(t)
            excitation[:, a] += p[:, a] * beta[:, a]
