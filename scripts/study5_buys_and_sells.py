"""Step 5: do buys trigger buys, sells, or both?

    python scripts/study5_buys_and_sells.py [study|development]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import (
    BLUE, HORIZON, KNOTS, ORANGE, SESSIONS, SYMBOLS, load_orders, plt, save_figure, save_results,
    student_interval,
)

from hawkes.background import PiecewiseLinear
from hawkes.likelihood import Model, Session, fit

STARTS = [(a, b) for a in (10.0, 2000.0) for b in (1.0, 100.0, 2000.0)]


def analyse(job):
    date, symbol = job
    times, side = load_orders(date, symbol)
    streams = (times[side > 0], times[side < 0])
    row = {"date": date, "symbol": symbol, "buys": int(streams[0].size),
           "sells": int(streams[1].size), "left_out": float(np.mean(side == 0))}
    model = Model(PiecewiseLinear(KNOTS), kernel_sources=(0, 1))
    for a, name in enumerate(("buys", "sells")):
        result = fit([Session(streams[a], streams, HORIZON)], model, STARTS)
        own, cross = a, 1 - a
        row[f"to_{name}"] = {"own_p": float(result.p[own]), "cross_p": float(result.p[cross]),
                             "own_beta": float(result.beta[own]),
                             "cross_beta": float(result.beta[cross]), "converged": result.converged}
    return row


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "study"
    dates = list(SESSIONS[which])
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(analyse, [(d, s) for d in dates for s in SYMBOLS]))
    pick = lambda s, target, key: [r[target][key] for r in rows if r["symbol"] == s]
    print("symbol | buy->buy sell->buy | sell->sell buy->sell | typical delay 1/beta, same side (ms)")
    for s in SYMBOLS:
        delay = 1e3 / np.median(pick(s, "to_buys", "own_beta") + pick(s, "to_sells", "own_beta"))
        print(f"{s:<6} | {np.mean(pick(s, 'to_buys', 'own_p')):>8.3f} "
              f"{np.mean(pick(s, 'to_buys', 'cross_p')):>9.3f} | "
              f"{np.mean(pick(s, 'to_sells', 'own_p')):>10.3f} "
              f"{np.mean(pick(s, 'to_sells', 'cross_p')):>9.3f} | {delay:>8.2f}")
    # Seen from the triggering order: buy -> buy against buy -> sell, then the same for sells.
    wins = sum(r[own]["own_p"] > r[other]["cross_p"] for r in rows
               for own, other in (("to_buys", "to_sells"), ("to_sells", "to_buys")))
    print(f"own > cross in {wins} of {2 * len(rows)} comparisons")
    session = {k: [np.mean([r[t][k] for r in rows if r["date"] == d for t in ("to_buys", "to_sells")])
                   for d in dates] for k in ("own_p", "cross_p")}
    summary = {k: dict(zip(("mean", "low", "high"), map(float, student_interval(v))))
               for k, v in session.items()}
    print(summary)
    if which != "study":
        return
    save_results("study5_buys_and_sells", {"summary": summary, "own_above_cross": wins,
                                           "fits": 2 * len(rows), "rows": rows})
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(SYMBOLS))[::-1]
    for key, label, color in (("own_p", "same side", BLUE), ("cross_p", "opposite side", ORANGE)):
        x = [np.mean(pick(s, "to_buys", key) + pick(s, "to_sells", key)) for s in SYMBOLS]
        ax.plot(x, y, "o", color=color, ms=7, label=label)
    ax.set_yticks(y, SYMBOLS)
    ax.set(title="Orders triggered by one order, by side", xlabel="branching ratio", xlim=(0, None))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="best")
    save_figure(fig, "5_buys_and_sells")


if __name__ == "__main__":
    main()
