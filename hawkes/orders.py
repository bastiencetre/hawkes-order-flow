"""From executions to market orders.

One marketable order that meets several resting orders leaves several executions. Counting them as
separate events would create self-excitation out of thin air, so they are merged first.
"""

import numpy as np
from numba import njit

NS = 1_000_000_000
OPEN, CLOSE = 34_200 * NS, 57_600 * NS  # 9:30 and 16:00, in nanoseconds since midnight


def aggressor_side(executions):
    """+1 for a buyer-initiated execution, -1 for a seller-initiated one, 0 if unknown.

    The side is known for visible resting orders. Against a hidden order the file does not give
    it: it is deduced from the price, above or below the middle of the visible quotes.
    """
    side = executions["side"].astype(int)
    quoted = (executions["bid"] > 0) & (executions["ask"] > 0)
    middle = executions["bid"].astype(float) + executions["ask"]
    guess = np.sign(2.0 * executions["price"] - middle).astype(int)
    return np.where((side == 0) & quoted, guess, side)


@njit(cache=True)
def _first_of_group(ts, side, gap):
    """True where a new order starts. A side stays in force across executions of unknown side."""
    first = np.ones(ts.size, dtype=np.bool_)
    known = side[0]
    for i in range(1, ts.size):
        first[i] = ts[i] - ts[i - 1] > gap or side[i] * known < 0
        if first[i] or side[i] != 0:
            known = side[i]
    return first


def market_orders(executions, start, stop, gap=0):
    """Merge consecutive executions at most ``gap`` nanoseconds apart and not of opposite sides.

    ``start`` and ``stop`` are nanoseconds since midnight. Returns the time of each order, in
    seconds after ``start``, and its side (that of its visible part if there is one).
    """
    keep = (executions["ts"] >= start) & (executions["ts"] < stop)
    ex = executions[keep]
    if ex.size == 0:
        return np.empty(0), np.empty(0, dtype=int)
    side, guess = ex["side"].astype(int), aggressor_side(ex)
    ts = ex["ts"]
    first = _first_of_group(ts, guess, gap)
    group = np.cumsum(first) - 1
    visible = np.sign(np.bincount(group, weights=side)).astype(int)
    hidden = np.sign(np.bincount(group, weights=guess)).astype(int)
    return (ts[first] - start) / NS, np.where(visible != 0, visible, hidden)
