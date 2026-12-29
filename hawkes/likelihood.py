"""Exact log-likelihood of Hawkes processes with exponential kernels, and its maximum.

The intensity of the target events is

    lambda*(t) = background(t) + sum_k p_k * sum_{s < t} beta_k * exp(-beta_k * (t - s))

where the k-th sum runs over the events s of one source stream. The plain Hawkes process has one
kernel, whose source is the target stream itself. Several kernels on one source give a longer
memory, several sources give cross-excitation.

For a window [0, T], log L = sum_i log lambda*(t_i) - integral of lambda* over [0, T].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize

from .background import Constant


@dataclass(frozen=True)
class Session:
    """One observation window [0, horizon], with an empty past."""

    targets: np.ndarray
    sources: tuple[np.ndarray, ...]
    horizon: float


def single_stream(events, horizon):
    events = np.asarray(events, dtype=float)
    return Session(events, (events,), float(horizon))


@njit(cache=True)
def excitation(targets, sources, beta):
    """Sums over the sources s strictly before each target t, in O(n) instead of O(n^2):

    A = sum of exp(-beta * (t - s)) and B = sum of (t - s) * exp(-beta * (t - s)) = -dA / dbeta.
    """
    a_out, b_out = np.empty(targets.size), np.empty(targets.size)
    a = b = now = 0.0
    j = 0
    for i in range(targets.size):
        while j < sources.size and sources[j] < targets[i]:
            wait = sources[j] - now
            decay = np.exp(-beta * wait)
            b = decay * (b + wait * a)
            a = decay * a + 1.0
            now = sources[j]
            j += 1
        wait = targets[i] - now
        decay = np.exp(-beta * wait)
        b_out[i] = decay * (b + wait * a)
        a_out[i] = decay * a
    return a_out, b_out


@dataclass(frozen=True)
class Model:
    """Structure of a model: its background basis and the source stream of each kernel."""

    background: object = Constant()
    kernel_sources: tuple[int, ...] = (0,)


@dataclass(frozen=True)
class Fit:
    model: Model
    coef: np.ndarray  # background coefficients
    p: np.ndarray
    beta: np.ndarray
    loglik: float
    n_events: int
    converged: bool


class Likelihood:
    """Log-likelihood of several independent sessions sharing the same parameters."""

    def __init__(self, sessions, model=Model()):
        self.sessions, self.model = list(sessions), model
        self.n_events = sum(s.targets.size for s in self.sessions)
        self.phi = [model.background.values(s.targets) for s in self.sessions]
        self.mass = sum(model.background.integral(s.horizon)[0] for s in self.sessions)

    def __call__(self, coef, p, beta):
        """Log-likelihood and its gradient with respect to (coef, p, beta)."""
        value = -float(self.mass @ coef)
        d_coef, d_p, d_beta = -self.mass.copy(), np.zeros(len(p)), np.zeros(len(p))
        for session, phi in zip(self.sessions, self.phi):
            lam = phi @ coef
            parts = []
            for k, source in enumerate(self.model.kernel_sources):
                events = session.sources[source]
                a, b = excitation(session.targets, events, beta[k])
                lam = lam + p[k] * beta[k] * a
                parts.append((a, b))
                left = session.horizon - events
                tail = np.exp(-beta[k] * left)
                reached = events.size - tail.sum()  # share of the triggering inside the window
                value -= p[k] * reached
                d_p[k] -= reached
                d_beta[k] -= p[k] * (left * tail).sum()
            value += np.log(lam).sum()
            weight = 1 / lam
            d_coef += weight @ phi
            for k, (a, b) in enumerate(parts):
                d_p[k] += beta[k] * (weight @ a)
                d_beta[k] += p[k] * (weight @ (a - beta[k] * b))
        return value, np.concatenate([d_coef, d_p, d_beta])


def log_likelihood(events, horizon, lam, p, beta):
    """Log-likelihood of the plain Hawkes process of the simulation module."""
    return Likelihood([single_stream(events, horizon)])(np.array([lam]), [p], [beta])[0]


P_MAX = 0.9999


def fit(sessions, model=Model(), beta_starts=((1.0,),), beta_bounds=(1e-5, 1e7)) -> Fit:
    """Maximum likelihood from several starting decays, since the problem is not concave in beta.

    The background coefficients and beta are optimised on a log scale. The vector p is written
    P_MAX * exp(z) / (1 + sum of exp(z)), so that its sum stays below 1: the process is stationary,
    also when each line of a matrix of cross-excitation is fitted separately.
    """
    lik = Likelihood(sessions, model)
    m, k = model.background.size, len(model.kernel_sources)
    n = lik.n_events
    level = n / sum(s.horizon for s in lik.sessions)
    bounds = [(np.log(level) - 14, np.log(level) + 7)] * m + [(-20.0, 20.0)] * k
    bounds += [tuple(np.log(beta_bounds))] * k

    def parameters(x):
        z = np.exp(x[m:m + k])
        return np.exp(x[:m]), P_MAX * z / (1 + z.sum()), np.exp(x[m + k:])

    def objective(x):
        coef, p, beta = parameters(x)
        value, grad = lik(coef, p, beta)
        d_p = grad[m:m + k]
        d_z = p * (d_p - (p @ d_p) / P_MAX)
        return -value / n, -np.concatenate([grad[:m] * coef, d_z, grad[m + k:] * beta]) / n

    best = None
    for start in beta_starts:
        x0 = np.concatenate([np.full(m, np.log(level / 2)), np.full(k, -np.log(max(k, 1))),
                             np.log(start)])
        res = minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 1000, "maxcor": 30, "ftol": 1e-13, "gtol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    return Fit(model, *parameters(best.x), -best.fun * n, n, bool(best.success))


def standard_errors(sessions, result: Fit):
    """Standard errors from the observed information, by central differences of the gradient."""
    lik = Likelihood(sessions, result.model)
    m, k = result.coef.size, result.p.size
    x = np.concatenate([result.coef, result.p, result.beta])
    info = np.empty((x.size, x.size))
    for i in range(x.size):
        step = np.zeros(x.size)
        step[i] = 1e-4 * max(abs(x[i]), 1e-3)
        up, down = (lik(v[:m], v[m:m + k], v[m + k:])[1] for v in (x + step, x - step))
        info[i] = -(up - down) / (2 * step[i])
    return np.sqrt(np.diag(np.linalg.inv((info + info.T) / 2)))


def confidence_intervals(sessions, result: Fit, z=1.959964):
    """Wald intervals: on a log scale for the positive parameters, directly for p."""
    x = np.concatenate([result.coef, result.p, result.beta])
    se = standard_errors(sessions, result)
    low, high = x * np.exp(-z * se / x), x * np.exp(z * se / x)
    i = slice(result.coef.size, result.coef.size + result.p.size)
    low[i], high[i] = x[i] - z * se[i], x[i] + z * se[i]
    return np.column_stack([low, high])
