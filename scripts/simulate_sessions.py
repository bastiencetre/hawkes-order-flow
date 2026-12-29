"""Write simulated sessions with known parameters, to run steps 4 to 6 without market data.

    export HAWKES_DATA=/tmp/hawkes/data HAWKES_OUT=/tmp/hawkes
    python scripts/simulate_sessions.py
    python scripts/study4_real_data.py        # then study5 and study6

Buys and sells excite themselves (0.35) and each other (0.06) with a delay of 0.5 ms, so the total
branching ratio is 0.41. Each order is then split into one or more simultaneous executions, and a
tenth of the executions lose their side, as if the resting order had been hidden.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common import DATA, HORIZON, OUT, ROOT, SESSIONS, SYMBOLS

from hawkes.itch import EXECUTION_DTYPE
from hawkes.orders import NS, OPEN
from hawkes.simulation import simulate_multivariate

FILES = [*SESSIONS["development"].values(), *SESSIONS["study"].values()]
OWN, CROSS, BETA = 0.35, 0.06, 2_000.0


def write(job):
    session, index = job
    rng = np.random.default_rng([session, index])
    buys, sells = simulate_multivariate(
        [0.15, 0.15], [[OWN, CROSS], [CROSS, OWN]], np.full((2, 2), BETA), HORIZON, rng)
    times = np.concatenate([buys, sells])
    side = np.repeat([1, -1], [buys.size, sells.size])
    order = np.argsort(times)
    pieces = rng.geometric(0.6, times.size)
    times, side = np.repeat(times[order], pieces), np.repeat(side[order], pieces)

    out = np.zeros(times.size, dtype=EXECUTION_DTYPE)
    out["ts"] = OPEN + 900 * NS + np.floor(times * NS).astype(np.int64)
    out["bid"], out["ask"], out["shares"] = 100, 102, 100
    out["price"] = np.where(side > 0, 102, 100)
    hidden = rng.random(times.size) < 0.1
    out["side"] = np.where(hidden, 0, side)
    out["kind"] = np.where(hidden, ord("P"), ord("E"))
    np.savez(DATA / "extracts" / f"{Path(FILES[session]).stem}_{SYMBOLS[index]}.npz", executions=out)


def main():
    if OUT == ROOT or DATA == Path.home() / "data" / "hawkes-order-flow":
        sys.exit("set HAWKES_DATA and HAWKES_OUT first: simulated files must not replace real ones")
    (DATA / "extracts").mkdir(parents=True, exist_ok=True)
    jobs = [(d, s) for d in range(len(FILES)) for s in range(len(SYMBOLS))]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(write, jobs))
    print("wrote", len(jobs), "simulated sessions to", DATA / "extracts")


if __name__ == "__main__":
    main()
