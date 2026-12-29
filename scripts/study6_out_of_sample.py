"""Step 6: does the model beat simple methods on sessions it has never seen?

    python scripts/study6_out_of_sample.py
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import (
    BLUE, FOUR_KERNELS, HORIZON, KNOTS, MUTED, ONE_KERNEL, ORANGE, SESSIONS, SYMBOLS, load_orders,
    plt, save_figure, save_results, student_interval,
)

from hawkes.background import PiecewiseLinear
from hawkes.forecast import (
    best_decay, ewma_counts, ewma_loglik, expected_counts, poisson_deviance,
)
from hawkes.likelihood import Likelihood, Model, fit, single_stream

CLOCK = PiecewiseLinear(KNOTS)
WINDOWS = (1.0, 10.0, 60.0)
N_TRAIN = 3
NAMES = {"poisson": "Poisson, time-of-day rate", "ewma": "moving average",
         "ewma_clock": "moving average, corrected", "hawkes1": "Hawkes, one kernel",
         "hawkes4": "Hawkes, four kernels"}


def grid(window):
    return np.arange(0.0, HORIZON - window / 2, window)


def observed(events, window):
    return np.histogram(events, np.append(grid(window), HORIZON))[0]


def evaluate(train, test):
    """Scores on one session of every model estimated on the previous ones."""
    sessions = [single_stream(t, HORIZON) for t in train]
    target = single_stream(test, HORIZON)
    fits = {
        "poisson": fit(sessions, Model(CLOCK, ()), beta_starts=((),)),
        "hawkes1": fit(sessions, Model(CLOCK), ONE_KERNEL),
        "hawkes4": fit(sessions, Model(CLOCK, (0,) * 4), FOUR_KERNELS),
    }
    level = np.full(2, sum(t.size for t in train) / (len(train) * HORIZON))
    curves = {"ewma": (np.array([0.0, HORIZON]), level),
              "ewma_clock": (KNOTS, fits["poisson"].coef)}

    n = test.size
    loglik = {name: Likelihood([target], f.model)(f.coef, f.p, f.beta)[0] / n
              for name, f in fits.items()}
    decays = {}
    for name, (knots, curve) in curves.items():
        beta = best_decay(lambda b: -sum(ewma_loglik(t, HORIZON, b, knots, curve) for t in train))
        loglik[name] = ewma_loglik(test, HORIZON, beta, knots, curve) / n
        decays[name] = {"likelihood": beta}

    deviance = {}
    for window in WINDOWS:
        at, count = grid(window), observed(test, window)
        scores = {name: poisson_deviance(count, expected_counts(f, test, at, window))
                  for name, f in fits.items()}
        past = [observed(t, window) for t in train]
        for name, (knots, curve) in curves.items():
            beta = best_decay(lambda b: sum(
                poisson_deviance(c, ewma_counts(t, at, window, b, knots, curve))
                for t, c in zip(train, past)), low=1e-5, high=1e2, n_grid=25)
            scores[name] = poisson_deviance(count, ewma_counts(test, at, window, beta, knots, curve))
            decays[name][f"{window:g}s"] = beta
        deviance[f"{window:g}s"] = scores
    return {"orders": int(n), "loglik": loglik, "deviance": deviance, "ewma_decay": decays,
            "hawkes1_p": float(fits["hawkes1"].p[0]), "hawkes4_p": float(fits["hawkes4"].p.sum())}


def analyse(job):
    symbol, i = job
    dates = list(SESSIONS["study"])
    train = [load_orders(d, symbol)[0] for d in dates[i - N_TRAIN:i]]
    return {"symbol": symbol, "date": dates[i],
            **evaluate(train, load_orders(dates[i], symbol)[0])}


def compare(rows, value):
    """Student interval over sessions of a quantity averaged over the symbols."""
    dates = sorted({r["date"] for r in rows})
    sessions = [np.mean([value(r) for r in rows if r["date"] == d]) for d in dates]
    mean, low, high = map(float, student_interval(sessions))
    wins = sum(value(r) > 0 for r in rows)
    return {"mean": mean, "low": low, "high": high, "better": int(wins), "of": len(rows),
            "sessions": [float(s) for s in sessions]}


def compare_deviance(rows, window, model, rival):
    """Mean deviance over the symbols, model against rival, session by session.

    The percentage has the sign of the difference of the means, which is the announced criterion.
    Averaging one percentage per symbol could reverse it.
    """
    dates = sorted({r["date"] for r in rows})
    mean = lambda name, d: np.mean([r["deviance"][window][name] for r in rows if r["date"] == d])
    gap = [mean(rival, d) - mean(model, d) for d in dates]
    percent = [100 * g / mean(rival, d) for g, d in zip(gap, dates)]
    keys = ("mean", "low", "high")
    return {**dict(zip(keys, map(float, student_interval(percent)))),
            "difference": dict(zip(keys, map(float, student_interval(gap)))),
            "better": int(sum(r["deviance"][window][model] < r["deviance"][window][rival]
                              for r in rows)),
            "of": len(rows), "sessions": [float(x) for x in percent]}


def main():
    jobs = [(s, i) for s in SYMBOLS for i in range(N_TRAIN, len(SESSIONS["study"]))]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(analyse, jobs))
    summary = {"loglik_gain": {}, "deviance_reduction": {}}
    print("Gain in log-likelihood per order (nats), out of sample")
    for model in ("hawkes1", "hawkes4"):
        for rival in ("poisson", "ewma", "ewma_clock"):
            c = compare(rows, lambda r: r["loglik"][model] - r["loglik"][rival])
            summary["loglik_gain"][f"{model} - {rival}"] = c
            print(f"  {NAMES[model]:<22} - {NAMES[rival]:<27} {c['mean']:+.3f} "
                  f"[{c['low']:+.3f}, {c['high']:+.3f}]  better {c['better']}/{c['of']}")
    print("Reduction of the count deviance, in % of the rival's deviance")
    for window in (f"{w:g}s" for w in WINDOWS):
        table = {}
        for model, rival in (("ewma", "poisson"), ("ewma_clock", "poisson"), ("hawkes1", "poisson"),
                             ("hawkes4", "poisson"), ("hawkes1", "ewma_clock"),
                             ("hawkes4", "ewma_clock")):
            c = compare_deviance(rows, window, model, rival)
            table[f"{model} vs {rival}"] = c
            print(f"  {window:>3} {NAMES[model]:<26} vs {NAMES[rival]:<27} {c['mean']:+6.2f}% "
                  f"[{c['low']:+.2f}, {c['high']:+.2f}]  better {c['better']}/{c['of']}")
        summary["deviance_reduction"][window] = table
    save_results("study6_out_of_sample", {"summary": summary, "rows": rows})

    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
    order = ("ewma", "ewma_clock", "hawkes1", "hawkes4")
    colors = {"ewma": ORANGE, "ewma_clock": ORANGE, "hawkes1": BLUE, "hawkes4": BLUE}
    for ax, window in zip(axes, (f"{w:g}s" for w in WINDOWS)):
        for y, model in zip(range(len(order))[::-1], order):
            c = summary["deviance_reduction"][window][f"{model} vs poisson"]
            ax.plot([c["low"], c["high"]], [y, y], color=colors[model], lw=2)
            ax.plot(c["mean"], y, "o", color=colors[model], ms=7, mec="white")
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.set(title=f"Next {window.replace('s', ' s')}", ylim=(-0.6, len(order) - 0.4))
        ax.set_yticks(range(len(order))[::-1], [NAMES[m] for m in order])
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("deviance removed, in % of the time-of-day Poisson model (higher is better)")
    fig.tight_layout()
    save_figure(fig, "6_out_of_sample")


if __name__ == "__main__":
    main()
