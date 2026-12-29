"""Step 3: the time change turns a well-fitted process into a Poisson process of rate 1."""

import numpy as np
import pytest
from scipy.integrate import quad

from hawkes.diagnostics import check_residuals, compensator, residuals
from hawkes.likelihood import Fit, Model, fit, single_stream
from hawkes.simulation import intensity, simulate_hawkes

LAM, P, BETA = 0.5, 0.6, 2.0
TRUTH = Fit(Model(), np.array([LAM]), np.array([P]), np.array([BETA]), 0.0, 0, True)


def session(horizon, seed):
    return single_stream(simulate_hawkes(LAM, P, BETA, horizon, np.random.default_rng(seed)), horizon)


def test_compensator_is_the_integral_of_the_intensity():
    s = session(15.0, 1)
    edges = np.concatenate([[0.0], s.targets])
    pieces = [quad(intensity, a, b, args=(s.targets, LAM, P, BETA))[0]
              for a, b in zip(edges, edges[1:])]
    np.testing.assert_allclose(compensator(s, TRUTH), np.cumsum(pieces), rtol=1e-7)


def test_residuals_of_the_true_model_are_standard_exponential():
    check = check_residuals(residuals(session(20_000.0, 2), TRUTH))
    assert check["mean"] == pytest.approx(1, abs=4.5 / np.sqrt(check["n"]))
    assert check["ks_pvalue"] > 1e-5
    assert abs(check["lag1_z"]) < 4.5


def test_residuals_of_a_fitted_model_pass_too():
    s = session(20_000.0, 3)
    check = check_residuals(residuals(s, fit([s], beta_starts=[(1.0,)])))
    assert check["ks_pvalue"] > 1e-3


def test_a_poisson_model_is_rejected_on_hawkes_data():
    s = session(5_000.0, 4)
    poisson = fit([s], Model(kernel_sources=()), beta_starts=[()])
    check = check_residuals(residuals(s, poisson))
    assert check["ks_pvalue"] < 1e-10
    assert check["lag1_z"] > 5
