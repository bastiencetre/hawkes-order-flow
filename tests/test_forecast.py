"""Step 6: count forecasts and moving-average competitors, against simulation and quadrature."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from hawkes.background import Constant, PiecewiseLinear
from hawkes.forecast import (
    best_decay, ewma_counts, ewma_loglik, expected_counts, poisson_deviance, weighted_excitation,
)
from hawkes.likelihood import Fit, Model
from hawkes.simulation import simulate_hawkes

LAM, P, BETA = 0.5, 0.6, 2.0


def make_fit(coef, p, beta, background=Constant()):
    model = Model(background, (0,) * len(p))
    return Fit(model, np.array(coef), np.array(p), np.array(beta), 0.0, 0, True)


def test_forecast_with_one_kernel_matches_the_closed_form():
    events, now, window = np.array([1.0, 1.5, 2.0]), 2.0, 3.0
    intensity_now = LAM + P * BETA * np.exp(-BETA * (now - events)).sum()
    mean, rate = LAM / (1 - P), BETA * (1 - P)
    expected = mean * window + (intensity_now - mean) * (1 - np.exp(-rate * window)) / rate
    got = expected_counts(make_fit([LAM], [P], [BETA]), events, np.array([now]), window)
    assert got[0] == pytest.approx(expected)


def test_splitting_a_kernel_in_two_changes_nothing():
    events, times = np.array([0.2, 0.9]), np.array([0.5, 1.0, 4.0])
    one = expected_counts(make_fit([LAM], [P], [BETA]), events, times, 2.0)
    two = expected_counts(make_fit([LAM], [0.2, 0.4], [BETA, BETA * (1 + 1e-9)]), events, times, 2.0)
    np.testing.assert_allclose(one, two, rtol=1e-6)


def test_forecast_with_a_rising_background_solves_the_mean_equation():
    # m'(t) = beta * (background(t) - m(t)) + p * beta * m(t) + slope, from an empty past.
    knots, coef, p, beta, window = [0.0, 1800.0], np.array([0.01, 2.0]), 0.8, 0.01, 60.0
    slope = (coef[1] - coef[0]) / 1800
    rate = lambda t, y: [slope + beta * (coef[0] + slope * t - y[0]) + p * beta * y[0], y[0]]
    exact = solve_ivp(rate, (0, window), [coef[0], 0.0], rtol=1e-10, atol=1e-12).y[1, -1]
    for split in ([p], [0.3, 0.5]):  # one kernel, or the same one in two nearly equal parts
        betas = beta * (1 + 1e-7 * np.arange(len(split)))
        result = make_fit(coef, split, betas, PiecewiseLinear(knots))
        got = expected_counts(result, np.empty(0), np.array([0.0]), window)[0]
        assert got == pytest.approx(exact, rel=1e-5)


def test_simultaneous_events_do_not_excite_each_other_in_the_moving_average():
    # Both events at t = 1 see the same intensity, exp(-1).
    got = ewma_loglik([1.0, 1.0], 1.0, 1.0, [0.0, 1.0], [1.0, 1.0])
    assert got == pytest.approx(-2 - (1 - np.exp(-1)))


def test_forecast_is_unbiased_on_simulated_paths():
    # Forecast at time 5 of the count in (5, 7]: the mean error over many paths must vanish.
    rng = np.random.default_rng(1)
    result, errors = make_fit([LAM], [P], [BETA]), []
    for _ in range(5_000):
        path = simulate_hawkes(LAM, P, BETA, 7.0, rng)
        seen = path[path <= 5.0]
        errors.append((path > 5.0).sum() - expected_counts(result, seen, np.array([5.0]), 2.0)[0])
    assert abs(np.mean(errors)) < 4.5 * np.std(errors) / np.sqrt(len(errors))


@pytest.mark.parametrize("beta", [1e-6, 0.7, 40.0])
def test_moving_average_likelihood_matches_its_definition(beta):
    knots, curve, horizon = np.array([0.0, 4.0, 10.0]), np.array([1.0, 3.0, 0.5]), 10.0
    events = np.array([0.5, 1.2, 1.3, 4.0, 6.5, 9.9])
    rate = lambda t: np.interp(t, knots, curve)

    def intensity(t):
        past = events[events < t]
        return rate(t) * (np.exp(-beta * t) + (beta * np.exp(-beta * (t - past)) / rate(past)).sum())

    edges = np.unique(np.concatenate([knots, events]))
    area = sum(quad(intensity, a, b, epsabs=1e-11)[0] for a, b in zip(edges, edges[1:]))
    expected = sum(np.log(intensity(t)) for t in events) - area
    assert ewma_loglik(events, horizon, beta, knots, curve) == pytest.approx(expected, rel=1e-6)


def test_moving_average_forecast_extends_the_current_intensity():
    knots, curve = np.array([0.0, 10.0]), np.array([2.0, 2.0])
    events = np.array([1.0, 3.0])
    now = 3.0 + 1e-12
    x = 2 * np.exp(-0.5 * now) + 0.5 * np.exp(-0.5 * (now - events)).sum()
    assert ewma_counts(events, np.array([now]), 4.0, 0.5, knots, curve)[0] == pytest.approx(4 * x)


def test_weighted_excitation_matches_the_double_sum():
    rng = np.random.default_rng(2)
    t, s, w = np.sort(rng.uniform(0, 5, 30)), np.sort(rng.uniform(0, 5, 20)), rng.uniform(1, 2, 20)
    expected = [(w[s < u] * np.exp(-3 * (u - s[s < u]))).sum() for u in t]
    np.testing.assert_allclose(weighted_excitation(t, s, w, 3.0), expected, atol=1e-12)


def test_curve_forecast_is_its_integral():
    curve = PiecewiseLinear([0, 10, 20])
    result = Fit(Model(curve, ()), np.array([1.0, 2.0, 0.0]), np.empty(0), np.empty(0), 0.0, 0, True)
    got = expected_counts(result, np.empty(0), np.array([0.0, 5.0]), 10.0)
    np.testing.assert_allclose(got, [15.0, 8.75 + 7.5])


def test_best_decay_and_deviance():
    assert best_decay(lambda b: (np.log(b) - 1.3) ** 2) == pytest.approx(np.exp(1.3), rel=1e-2)
    assert poisson_deviance([0, 2, 5], [1e-12, 2, 5]) == pytest.approx(0, abs=1e-8)
    assert poisson_deviance([3], [1.5]) == pytest.approx(2 * (3 * np.log(2) - 1.5))
