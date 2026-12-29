"""Step 2: log-likelihood, its gradient and its maximum."""

import numpy as np
import pytest
from scipy.integrate import quad

from hawkes.background import Constant, PiecewiseLinear
from hawkes.likelihood import (
    Likelihood, Model, Session, confidence_intervals, excitation, fit, log_likelihood,
    single_stream,
)
from hawkes.simulation import intensity, simulate_hawkes

LAM, P, BETA = 0.5, 0.6, 2.0


def path(horizon=60.0, seed=0, lam=LAM, p=P, beta=BETA):
    return simulate_hawkes(lam, p, beta, horizon, np.random.default_rng(seed))


def test_excitation_matches_the_double_sum():
    rng = np.random.default_rng(1)
    targets, sources = np.sort(rng.uniform(0, 10, 40)), np.sort(rng.uniform(0, 10, 50))
    targets[5] = sources[7]  # a simultaneous source must not count
    targets.sort()
    a, b = excitation(targets, sources, 1.7)
    for i, t in enumerate(targets):
        lag = t - sources[sources < t]
        assert a[i] == pytest.approx(np.exp(-1.7 * lag).sum())
        assert b[i] == pytest.approx((lag * np.exp(-1.7 * lag)).sum())


def test_log_likelihood_matches_its_definition():
    # Sum of log-intensities minus the integral of the intensity, both computed naively.
    times, horizon = path(horizon=20.0), 20.0
    edges = np.concatenate([[0.0], times, [horizon]])
    area = sum(quad(intensity, a, b, args=(times, LAM, P, BETA))[0] for a, b in zip(edges, edges[1:]))
    logs = sum(np.log(intensity(t, times, LAM, P, BETA)) for t in times)
    assert log_likelihood(times, horizon, LAM, P, BETA) == pytest.approx(logs - area)


def test_without_excitation_it_is_the_poisson_likelihood():
    times = path()
    assert log_likelihood(times, 60.0, 0.8, 0.0, 1.0) == pytest.approx(
        times.size * np.log(0.8) - 0.8 * 60)


def test_gradient_matches_finite_differences():
    # Everything at once: two sessions, a varying background, two kernels, two sources.
    model = Model(PiecewiseLinear([0, 20, 60]), kernel_sources=(0, 1))
    sessions = [Session(path(seed=s), (path(seed=s), path(seed=s + 10)), 60.0) for s in (1, 2)]
    lik = Likelihood(sessions, model)
    x = np.array([0.4, 0.7, 0.3, 0.35, 0.2, 1.5, 0.6])
    split = lambda v: (v[:3], v[3:5], v[5:])
    gradient = lik(*split(x))[1]
    for i in range(x.size):
        h = np.zeros(x.size)
        h[i] = 1e-6
        slope = (lik(*split(x + h))[0] - lik(*split(x - h))[0]) / 2e-6
        assert gradient[i] == pytest.approx(slope, rel=1e-5)


def test_poisson_maximum_is_n_over_t():
    # With no kernel the maximum has a closed form: the exercise of the course.
    times = path()
    result = fit([single_stream(times, 60.0)], Model(Constant(), ()), beta_starts=[()])
    assert result.coef[0] == pytest.approx(times.size / 60.0, rel=1e-5)


def test_fit_recovers_the_parameters():
    horizon = 20_000.0
    session = single_stream(path(horizon, seed=3), horizon)
    result = fit([session], beta_starts=[(0.3,), (30.0,)])
    assert result.converged
    intervals = confidence_intervals([session], result, z=4.5)
    for (low, high), truth in zip(intervals, (LAM, P, BETA)):
        assert low < truth < high
        assert high - low < 0.5 * truth  # the interval must also be informative


def test_fit_finds_no_excitation_in_a_poisson_process():
    horizon = 20_000.0
    result = fit([single_stream(path(horizon, seed=4, p=0.0), horizon)],
                 beta_starts=[(0.1,), (10.0,)])
    assert result.p[0] < 0.05


def test_total_branching_ratio_stays_below_one():
    # A burst at the start pushes towards an unstable model.
    times = np.sort(np.random.default_rng(0).exponential(1.0, 200))
    result = fit([single_stream(times, 10.0)], Model(Constant(), (0, 0)), [(1.0, 0.01), (10.0, 0.1)])
    assert 0 < result.p.sum() < 1


def test_expected_count_equals_observed_count_at_the_maximum():
    # Rescaling the whole intensity cannot improve the likelihood, hence integral = n.
    times = path(2_000.0, seed=5)
    result = fit([single_stream(times, 2_000.0)])
    lik = Likelihood([single_stream(times, 2_000.0)])
    area = np.log(result.coef[0] + result.p[0] * result.beta[0]
                  * excitation(times, times, result.beta[0])[0]).sum() - result.loglik
    assert area == pytest.approx(lik.n_events, rel=1e-4)


@pytest.mark.parametrize("basis", [Constant(), PiecewiseLinear([0, 5, 20, 30])])
def test_background_integral_matches_quadrature(basis):
    coef = np.array([0.7, 0.2, 1.1, 0.4])[:basis.size]
    f = lambda t: float((basis.values(t) @ coef)[0])
    for t in (3.0, 5.0, 17.0, 30.0):
        knots = [k for k in (5, 20) if k < t]
        assert (basis.integral(t) @ coef)[0] == pytest.approx(quad(f, 0, t, points=knots or None)[0])
