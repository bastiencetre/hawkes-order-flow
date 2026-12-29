"""Step 4: merging the executions of one market order."""

import numpy as np

from hawkes.itch import EXECUTION_DTYPE
from hawkes.orders import NS, aggressor_side, market_orders


def table(rows):
    """Rows of (time in ns, side, price), with a visible market of 100 / 102."""
    out = np.zeros(len(rows), dtype=EXECUTION_DTYPE)
    out["ts"], out["side"], out["price"] = zip(*rows)
    out["bid"], out["ask"] = 100, 102
    return out


def test_side_of_hidden_executions_comes_from_the_price():
    ex = table([(1, 1, 102), (2, 0, 102), (3, 0, 100), (4, 0, 101)])
    np.testing.assert_array_equal(aggressor_side(ex), [1, 1, -1, 0])
    ex["bid"] = 0
    np.testing.assert_array_equal(aggressor_side(ex), [1, 0, 0, 0])


def test_simultaneous_executions_make_one_order():
    ex = table([(10, 1, 102), (10, 1, 103), (10, 0, 101), (11, 1, 102), (500, -1, 100)])
    times, side = market_orders(ex, 0, 1_000)
    np.testing.assert_allclose(times * NS, [10, 11, 500])
    np.testing.assert_array_equal(side, [1, 1, -1])


def test_gap_merges_close_executions_but_not_opposite_sides():
    ex = table([(10, 1, 102), (15, 1, 102), (20, 1, 102), (24, -1, 100), (60, -1, 100)])
    times, side = market_orders(ex, 0, 1_000, gap=5)
    np.testing.assert_allclose(times * NS, [10, 24, 60])
    np.testing.assert_array_equal(side, [1, -1, -1])


def test_opposite_sides_are_split_even_around_an_unknown_one():
    ex = table([(10, 1, 102), (10, 0, 101), (10, -1, 100), (30, 0, 101), (30, 1, 102)])
    times, side = market_orders(ex, 0, 1_000)
    np.testing.assert_allclose(times * NS, [10, 10, 30])
    np.testing.assert_array_equal(side, [1, -1, 1])


def test_window_and_empty_result():
    ex = table([(5, 1, 102), (10, 1, 102), (20, 1, 102)])
    times, _ = market_orders(ex, 10, 20)
    np.testing.assert_allclose(times, [0.0])
    assert market_orders(ex, 100, 200)[0].size == 0
