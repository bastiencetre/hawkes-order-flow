"""Step 4: how much self-excitation is left once the two artefacts are removed?

    python scripts/study4_real_data.py [study|development]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import (
    BLUE, FOUR_KERNELS, HORIZON, KNOTS, MUTED, ONE_KERNEL, ORANGE, SESSIONS, SYMBOLS, load_executions,
    load_orders, plt, save_figure, save_results,
)

from hawkes.background import Constant, PiecewiseLinear
from hawkes.diagnostics import check_residuals, residuals
from hawkes.likelihood import Model, fit, single_stream
from hawkes.orders import NS, OPEN

CLOCK = PiecewiseLinear(KNOTS)


def all_executions(date, symbol):
    """Every execution as a separate event, in file order, simultaneous ones 1 ns apart."""
    ts = load_executions(date, symbol)["ts"]
    start = OPEN + 900 * NS
    ts = ts[(ts >= start) & (ts < start + int(HORIZON) * NS)] - start
    index = np.arange(ts.size)
    return (np.maximum.accumulate(ts - index) + index) / NS


def poisson_path(curve, rng):
    """Poisson process with a piecewise-linear rate, by thinning."""
    bound = curve.max()
    t = np.sort(rng.uniform(0, HORIZON, rng.poisson(bound * HORIZON)))
    return t[rng.random(t.size) * bound <= np.interp(t, KNOTS, curve)]


def analyse(job):
    date, symbol = job
    times, side = load_orders(date, symbol)
    raw = single_stream(all_executions(date, symbol), HORIZON)
    orders = single_stream(times, HORIZON)
    curve = fit([orders], Model(CLOCK, ()), beta_starts=((),))
    seed = [int(date.replace("-", "")), SYMBOLS.index(symbol)]
    placebo = single_stream(poisson_path(curve.coef, np.random.default_rng(seed)), HORIZON)
    fits = {
        "raw": (raw, fit([raw], Model(Constant()), ONE_KERNEL + ((1e9,),), beta_bounds=(1e-5, 1e11))),
        "merged": (orders, fit([orders], Model(Constant()), ONE_KERNEL)),
        "clock": (orders, fit([orders], Model(CLOCK), ONE_KERNEL)),
        "four_constant": (orders, fit([orders], Model(Constant(), (0,) * 4), FOUR_KERNELS)),
        "four_clock": (orders, fit([orders], Model(CLOCK, (0,) * 4), FOUR_KERNELS)),
        "placebo": (placebo, fit([placebo], Model(CLOCK), ONE_KERNEL)),
        "poisson": (orders, curve),
    }
    row = {"date": date, "symbol": symbol, "executions": int(raw.targets.size),
           "orders": int(times.size), "unknown_side": float(np.mean(side == 0))}
    for name, (session, result) in fits.items():
        check = check_residuals(residuals(session, result))
        row[name] = {"p": float(result.p.sum()), "p_each": result.p.tolist(),
                     "beta": result.beta.tolist(), "loglik_per_event": result.loglik / result.n_events,
                     "ks_distance": check["ks_distance"], "ks_pvalue": check["ks_pvalue"],
                     "lag1_correlation": check["lag1_correlation"], "converged": result.converged}
    return row


def average(rows, symbol, name, key="p"):
    return np.mean([r[name][key] for r in rows if r["symbol"] == symbol])


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "study"
    jobs = [(d, s) for d in SESSIONS[which] for s in SYMBOLS]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(analyse, jobs))
    print("symbol  orders/day | branching ratio p: raw  merged  clock | 4 kernels: const  clock |"
          " placebo | KS distance: 1 kernel  4 kernels")
    for s in SYMBOLS:
        n = np.mean([r["orders"] for r in rows if r["symbol"] == s])
        p = [average(rows, s, k) for k in ("raw", "merged", "clock", "four_constant", "four_clock",
                                           "placebo")]
        ks = [average(rows, s, k, "ks_distance") for k in ("clock", "four_clock")]
        print(f"{s:<6} {n:>11,.0f} | {p[0]:>22.3f} {p[1]:>7.3f} {p[2]:>6.3f} | {p[3]:>16.3f} "
              f"{p[4]:>6.3f} | {p[5]:>7.4f} | {ks[0]:>21.3f} {ks[1]:>10.3f}")
    print("not converged:", sum(not r[k]["converged"] for r in rows for k in
                                ("raw", "merged", "clock", "four_constant", "four_clock")))
    if which != "study":
        return
    save_results("study4_real_data", rows)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(SYMBOLS))[::-1]
    series = (("raw", "all executions", ORANGE, "o"), ("clock", "merged orders, one kernel", BLUE, "o"),
              ("four_clock", "merged orders, four kernels", BLUE, "D"),
              ("placebo", "placebo: simulated Poisson process", MUTED, "s"))
    for name, label, color, marker in series:
        ax.plot([average(rows, s, name) for s in SYMBOLS], y, marker, color=color, ms=7,
                mfc="white" if marker == "D" else color, mew=1.6, label=label, zorder=3)
    ax.set_yticks(y, SYMBOLS)
    ax.set(title="Branching ratio p, mean of eight sessions", xlabel="orders triggered by one order",
           xlim=(-0.03, 1))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    save_figure(fig, "4_branching_ratio")


if __name__ == "__main__":
    main()
