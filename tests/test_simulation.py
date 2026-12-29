"""Step 1: simulation of a Hawkes process with an exponential kernel.

The last section compares random samples with their theoretical laws. Its tolerances are wide enough
for a correct implementation to fail with a probability of about 1e-4 over the whole file, whatever
the order in which it draws its random numbers. After a failure, look for a bug before blaming luck.
"""

import numpy as np
import pytest
from scipy import stats

from hawkes.simulation import intensity, mean_intensity, simulate_hawkes

LAM, P, BETA = 0.5, 0.6, 2.0  # each event raises the intensity by p * beta = 1.2
Z = 4.5                       # tolerance in standard errors
MIN_PVALUE = 1e-5             # Kolmogorov-Smirnov tests


# --- Conditional intensity ------------------------------------------------------------------------


def test_intensity_without_events_is_the_background():
    assert intensity(3.0, np.array([]), LAM, P, BETA) == pytest.approx(0.5)


def test_intensity_decays_after_an_event():
    # 0.5 + 1.2 * exp(-1)
    assert intensity(1.5, np.array([1.0]), LAM, P, BETA) == pytest.approx(0.9414553294)


def test_intensity_adds_the_effects_of_all_past_events():
    # 0.5 + 1.2 * (exp(-2) + exp(-1))
    assert intensity(2.0, np.array([1.0, 1.5]), LAM, P, BETA) == pytest.approx(1.1038576693)


def test_intensity_only_looks_at_the_strict_past():
    events = np.array([1.0, 1.5, 4.0])
    assert intensity(0.5, events, LAM, P, BETA) == pytest.approx(0.5)
    assert intensity(1.0, events, LAM, P, BETA) == pytest.approx(0.5)  # just before the jump
    assert intensity(1.0 + 1e-9, events, LAM, P, BETA) == pytest.approx(1.7)  # just after it


# --- Stationary mean ------------------------------------------------------------------------------


@pytest.mark.parametrize("lam, p, expected", [(3.0, 0.0, 3.0), (0.5, 0.6, 1.25), (0.2, 0.9, 2.0)])
def test_mean_intensity(lam, p, expected):
    assert mean_intensity(lam, p) == pytest.approx(expected)


@pytest.mark.parametrize("p", [1.0, 1.3])
def test_mean_intensity_needs_less_than_one_child_per_event(p):
    with pytest.raises(ValueError):
        mean_intensity(0.5, p)


# --- Simulated path: structure --------------------------------------------------------------------


@pytest.mark.parametrize("p", [0.0, 0.6, 0.95])
def test_path_is_increasing_and_stays_in_the_window(p):
    for seed in range(200):
        times = simulate_hawkes(2.0, p, 3.0, 5.0, np.random.default_rng(seed))
        assert isinstance(times, np.ndarray) and times.ndim == 1
        assert np.all(np.diff(times) > 0)
        assert np.all((times > 0) & (times <= 5.0))


def test_path_can_be_empty():
    times = simulate_hawkes(1e-6, 0.5, 1.0, 1.0, np.random.default_rng(0))
    assert times.shape == (0,) and times.dtype == np.float64


def test_path_is_reproducible():
    a, b, c = (simulate_hawkes(LAM, P, BETA, 200.0, np.random.default_rng(s)) for s in (7, 7, 8))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_path_uses_the_generator_it_is_given():
    # Two calls on one generator must differ: the function neither reseeds it nor hides its own.
    rng = np.random.default_rng(7)
    first, second = (simulate_hawkes(LAM, P, BETA, 200.0, rng) for _ in range(2))
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("p", [1.0, 1.3])
def test_path_needs_a_stationary_process(p):
    with pytest.raises(ValueError):
        simulate_hawkes(LAM, p, BETA, 10.0, np.random.default_rng(0))


@pytest.mark.parametrize(
    "lam, p, beta, horizon",
    [(0.0, 0.6, 2.0, 10.0), (0.5, -0.1, 2.0, 10.0), (0.5, 0.6, 0.0, 10.0), (0.5, 0.6, 2.0, 0.0)],
)
def test_path_rejects_invalid_parameters(lam, p, beta, horizon):
    with pytest.raises(ValueError):
        simulate_hawkes(lam, p, beta, horizon, np.random.default_rng(0))


# --- Simulated path: law --------------------------------------------------------------------------


def simulate_many(horizon, n_paths, seed):
    rng = np.random.default_rng(seed)
    return [simulate_hawkes(LAM, P, BETA, horizon, rng) for _ in range(n_paths)]


@pytest.mark.parametrize("beta", [0.1, 10.0])
def test_law_without_excitation_is_poisson(beta):
    lam, horizon = 3.0, 2_000.0
    times = simulate_hawkes(lam, 0.0, beta, horizon, np.random.default_rng(1))
    assert times.size == pytest.approx(lam * horizon, abs=Z * np.sqrt(lam * horizon))
    gaps = np.diff(times, prepend=0.0)  # the gap cut by the horizon is negligible among 6,000
    assert stats.kstest(gaps, stats.expon(scale=1 / lam).cdf).pvalue > MIN_PVALUE


def test_law_of_the_first_two_arrivals():
    paths = simulate_many(horizon=50.0, n_paths=4_000, seed=2)
    assert min(path.size for path in paths) >= 2  # fails once in a million for a correct code
    first = np.array([path[0] for path in paths])
    gap = np.array([path[1] - path[0] for path in paths])
    # The intensity is lam before the first event, lam + p * beta * exp(-beta * s) s seconds
    # after it. Its integral gives the exact law of each waiting time.
    assert stats.kstest(first, lambda s: 1 - np.exp(-LAM * s)).pvalue > MIN_PVALUE
    law = lambda s: 1 - np.exp(-LAM * s - P * (1 - np.exp(-BETA * s)))
    assert stats.kstest(gap, law).pvalue > MIN_PVALUE


@pytest.mark.parametrize("horizon, n_paths", [(2.0, 20_000), (100.0, 1_000)])
def test_law_mean_count_from_an_empty_past(horizon, n_paths):
    # Below horizon * mean intensity: the excitation needs time to build up.
    rate = BETA * (1 - P)
    expected = LAM / (1 - P) * (horizon - P * (1 - np.exp(-rate * horizon)) / rate)
    counts = np.array([path.size for path in simulate_many(horizon, n_paths, seed=3)])
    std_error = counts.std() / np.sqrt(n_paths)
    assert counts.mean() == pytest.approx(expected, abs=Z * std_error)


@pytest.mark.parametrize("lam, p, beta", [(0.7, 0.3, 2.0), (0.5, 0.6, 20.0), (0.2, 0.8, 0.5)])
def test_law_long_run_rate_is_the_mean_intensity(lam, p, beta):
    horizon = 40_000.0
    times = simulate_hawkes(lam, p, beta, horizon, np.random.default_rng(4))
    std_error = np.sqrt(lam / (1 - p) ** 3 / horizon)  # 1 / (1 - p) times the Poisson one
    assert times.size / horizon == pytest.approx(mean_intensity(lam, p), abs=Z * std_error)


def test_law_counts_are_overdispersed():
    # Variance over mean tends to 1 / (1 - p)^2 = 6.25, against 1 for a Poisson process. At this
    # horizon it is about 6.2, with a standard error of 0.2: the tolerance is 6 standard errors.
    counts = np.array([path.size for path in simulate_many(horizon=100.0, n_paths=2_000, seed=5)])
    assert counts.var(ddof=1) / counts.mean() == pytest.approx(1 / (1 - P) ** 2, rel=0.2)
