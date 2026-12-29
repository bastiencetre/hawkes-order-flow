"""Step 5: two streams that excite themselves and each other."""

import numpy as np
import pytest

from hawkes.likelihood import Model, Session, confidence_intervals, fit
from hawkes.simulation import simulate_multivariate

LAM = np.array([0.4, 0.2])
P = np.array([[0.4, 0.2], [0.1, 0.5]])
BETA = np.array([[2.0, 1.0], [0.5, 4.0]])


def test_rates_match_theory():
    horizon = 20_000.0
    streams = simulate_multivariate(LAM, P, BETA, horizon, np.random.default_rng(1))
    expected = np.linalg.solve(np.eye(2) - P, LAM)
    # Asymptotic covariance of the counts: G diag(rate) G' with G = (I - P)^-1.
    g = np.linalg.inv(np.eye(2) - P)
    std_error = np.sqrt(np.diag(g @ np.diag(expected) @ g.T) / horizon)
    for stream, rate, se in zip(streams, expected, std_error):
        assert stream.size / horizon == pytest.approx(rate, abs=4.5 * se)


def test_each_line_of_the_matrix_is_recovered_separately():
    # The likelihood splits into one term per target stream.
    horizon = 20_000.0
    streams = simulate_multivariate(LAM, P, BETA, horizon, np.random.default_rng(2))
    for a in range(2):
        session = Session(streams[a], streams, horizon)
        result = fit([session], Model(kernel_sources=(0, 1)), beta_starts=[(1.0, 1.0), (3.0, 1.0)])
        intervals = confidence_intervals([session], result, z=4.5)
        truth = [LAM[a], *P[a], *BETA[a]]
        assert all(low < x < high for (low, high), x in zip(intervals, truth))


def test_unstable_matrix_is_refused():
    with pytest.raises(ValueError):
        simulate_multivariate(LAM, [[0.5, 0.6], [0.6, 0.5]], BETA, 10.0, np.random.default_rng(0))
