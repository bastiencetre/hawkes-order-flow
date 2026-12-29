"""Background intensities, written as a sum of known functions with coefficients to estimate.

A basis provides ``values(t)`` and ``integral(t)``, the integral from 0 to t. Both return one row
per time and one column per function, so that the background is ``values(t) @ coef``.
"""

import numpy as np


class Constant:
    """The same background intensity at all times."""

    size = 1

    def values(self, t):
        return np.ones((np.size(t), 1))

    def integral(self, t):
        return np.reshape(np.asarray(t, dtype=float), (-1, 1))


class PiecewiseLinear:
    """Background linear between knots: each coefficient is the intensity at one knot."""

    def __init__(self, knots):
        self.knots = np.asarray(knots, dtype=float)
        if self.knots.size < 2 or self.knots[0] != 0 or np.any(np.diff(self.knots) <= 0):
            raise ValueError("knots must start at 0 and increase")
        self.size = self.knots.size

    def values(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        k = np.clip(np.searchsorted(self.knots, t, side="right") - 1, 0, self.size - 2)
        right = (t - self.knots[k]) / (self.knots[k + 1] - self.knots[k])
        out = np.zeros((t.size, self.size))
        rows = np.arange(t.size)
        out[rows, k] = 1 - right
        out[rows, k + 1] = right
        return out

    def integral(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.zeros((t.size, self.size))
        for k, (a, b) in enumerate(zip(self.knots[:-1], self.knots[1:])):
            done = (np.clip(t, a, b) - a) / (b - a)  # share of the segment already covered
            out[:, k] += (b - a) * (done - done**2 / 2)
            out[:, k + 1] += (b - a) * done**2 / 2
        return out
