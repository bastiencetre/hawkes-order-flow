"""Goodness of fit by time change.

If the model is right, the integrated intensity turns the events into a Poisson process of rate 1:
its increments between consecutive events are independent and exponential with mean 1.
"""

import numpy as np
from scipy import stats

from .likelihood import Fit, Session, excitation


def compensator(session: Session, result: Fit):
    """Integral of the intensity from 0 to each target event.

    A source event s has contributed p * (1 - exp(-beta * (t - s))) by time t: the integral is a
    count minus the same recursive sum as in the likelihood.
    """
    total = result.model.background.integral(session.targets) @ result.coef
    for source, p, beta in zip(result.model.kernel_sources, result.p, result.beta):
        events = session.sources[source]
        seen = np.searchsorted(events, session.targets, side="left")
        total = total + p * (seen - excitation(session.targets, events, beta)[0])
    return total


def residuals(session: Session, result: Fit):
    """Increments of the compensator, Exp(1) and independent if the model is right."""
    return np.diff(compensator(session, result), prepend=0.0)


def check_residuals(res):
    """Distance to Exp(1), and correlation between consecutive residuals."""
    test = stats.kstest(res, "expon")
    u = 1 - np.exp(-np.asarray(res))  # uniform under the model, so that no residual dominates
    corr = np.corrcoef(u[1:], u[:-1])[0, 1]
    return {
        "n": int(np.size(res)), "mean": float(np.mean(res)), "ks_distance": float(test.statistic),
        "ks_pvalue": float(test.pvalue), "lag1_correlation": float(corr),
        "lag1_z": float(corr * np.sqrt(np.size(res) - 1)),
    }
