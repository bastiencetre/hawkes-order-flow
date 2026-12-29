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
        "placebo_poisson": (placebo, fit([placebo], Model(CLOCK, ()), beta_starts=((),))),
        "four_placebo": (placebo, fit([placebo], Model(CLOCK, (0,) * 4), FOUR_KERNELS)),
    }
    row = {"date": date, "symbol": symbol, "executions": int(raw.targets.size),
           "orders": int(times.size), "unknown_side": float(np.mean(side == 0))}
    for name, (session, result) in fits.items():
        check = check_residuals(residuals(session, result))
        row[name] = {"p": float(result.p.sum()), "p_each": result.p.tolist(),
                     "beta": result.beta.tolist(), "loglik": result.loglik,
                     "loglik_per_event": result.loglik / result.n_events,
                     "ks_distance": check["ks_distance"], "ks_pvalue": check["ks_pvalue"],
                     "lag1_correlation": check["lag1_correlation"], "converged": result.converged}
    return row


def average(rows, symbol, name, key="p"):
    return np.mean([r[name][key] for r in rows if r["symbol"] == symbol])


def verdicts(rows):
    """The criteria of docs/HYPOTHESES.md, counted fit by fit and not on averages."""
    p = lambda r, name: r[name]["p"]
    ks = lambda r, name: r[name]["ks_distance"]
    return {
        "fits": len(rows),
        "H1 raw p equals the merged share (within 0.02), decay above 1e8 per second":
            sum(abs(p(r, "raw") - 1 + r["orders"] / r["executions"]) < 0.02
                and r["raw"]["beta"][0] > 1e8 for r in rows),
        "H2 time of day lowers p, one kernel": sum(p(r, "clock") < p(r, "merged") for r in rows),
        "H2 time of day lowers p, four kernels":
            sum(p(r, "four_clock") < p(r, "four_constant") for r in rows),
        "H3 placebo p below 0.02": sum(p(r, "placebo") < 0.02 for r in rows),
        "H3 largest placebo p": max(p(r, "placebo") for r in rows),
        "H4 one kernel rejected (KS p-value < 0.001)":
            sum(r["clock"]["ks_pvalue"] < 1e-3 for r in rows),
        "H4 four kernels rejected (KS p-value < 0.001)":
            sum(r["four_clock"]["ks_pvalue"] < 1e-3 for r in rows),
        "H4 distance at least halved": sum(ks(r, "four_clock") <= ks(r, "clock") / 2 for r in rows),
        "H4 worst ratio of distances": max(ks(r, "four_clock") / ks(r, "clock") for r in rows),
    }


def added_checks(rows):
    """Not in the protocol: added once H3 had failed, to see where the placebo goes wrong."""
    gain = lambda r, name, base: r[name]["loglik"] - r[base]["loglik"]

    def share(fitted, longest):
        """Part of p due to the kernels whose mean delay is below `longest` seconds."""
        return sum(p for p, beta in zip(fitted["p_each"], fitted["beta"]) if 1 / beta < longest)

    slow = [r["placebo"] for r in rows if r["placebo"]["p"] >= 0.02]
    return {
        "placebo p above 0.02, shortest mean delay (s)": min(1 / f["beta"][0] for f in slow),
        "orders, longest mean delay with one kernel (s)": max(1 / r["clock"]["beta"][0] for r in rows),
        "placebo, largest gain in log-likelihood over Poisson":
            max(gain(r, "placebo", "placebo_poisson") for r in rows),
        "orders, smallest gain in log-likelihood over Poisson":
            min(gain(r, "clock", "poisson") for r in rows),
        "four kernels, placebo p above 0.02": sum(r["four_placebo"]["p"] >= 0.02 for r in rows),
        "four kernels, largest placebo p": max(r["four_placebo"]["p"] for r in rows),
        "four kernels, largest placebo p from delays below 60 s":
            max(share(r["four_placebo"], 60) for r in rows),
        "four kernels, longest mean delay on orders (s)":
            max(1 / min(r["four_clock"]["beta"]) for r in rows),
        "four kernels, mean p on orders from delays above 1 s":
            float(np.mean([r["four_clock"]["p"] - share(r["four_clock"], 1) for r in rows])),
    }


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
                                ("raw", "merged", "clock", "four_constant", "four_clock", "placebo",
                                 "four_placebo")))
    checks = verdicts(rows)
    added = added_checks(rows)
    print("\n".join(f"{k}: {v}" for k, v in {**checks, **added}.items()))
    if which != "study":
        return
    save_results("study4_real_data", {"checks": checks, "added_checks": added, "rows": rows})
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
