"""Simulation of a Hawkes process with an exponential kernel.

Conditional intensity at time t, given the events t_i that occurred strictly before t:

    lambda*(t) = lam + p * sum_{t_i < t} beta * exp(-beta * (t - t_i))

* ``lam``   background intensity: rate of the events that nothing in the past explains (1/s);
* ``p``     branching ratio: mean number of events directly triggered by one event (no unit);
* ``beta``  decay rate of the excitation (1/s), so that 1 / beta is the mean triggering delay.

Many papers write (mu, alpha, beta) for (lam, p * beta, beta).
"""

from __future__ import annotations

import numpy as np


def intensity(t: float, events: np.ndarray, lam: float, p: float, beta: float) -> float:
    """Conditional intensity lambda*(t) at one time t.

    ``events`` holds event times in increasing order, possibly some at or after t. Only the
    strict past counts: an event does not excite itself.
    """
    raise NotImplementedError("step 1: conditional intensity")


def mean_intensity(lam: float, p: float) -> float:
    """Mean intensity of the stationary process.

    Raises ValueError when no stationary regime exists.
    """
    raise NotImplementedError("step 1: stationary mean intensity")


def simulate_hawkes(
    lam: float, p: float, beta: float, horizon: float, rng: np.random.Generator
) -> np.ndarray:
    """Simulate one path on (0, horizon] by thinning (Ogata, 1981), with no event before time 0.

    ``rng`` is the only source of randomness. Returns the event times as a 1-D float array,
    strictly increasing, empty if nothing happens.

    Raises ValueError unless lam > 0, 0 <= p < 1, beta > 0 and horizon > 0.
    """
    raise NotImplementedError("step 1: thinning")
