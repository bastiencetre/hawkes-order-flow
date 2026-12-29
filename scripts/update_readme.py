"""Write the result tables of the README from results/*.json, so that no number is typed by hand.

    python scripts/update_readme.py           # rewrite the tables
    python scripts/update_readme.py --check   # fail if the README is out of date
"""

import sys

import numpy as np
from common import ROOT, SYMBOLS, load_results

README = ROOT / "README.md"


def table(header, rows):
    lines = [header, ["---"] * len(header)] + rows
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def interval(c, digits=2, unit=""):
    return f"{c['mean']:+.{digits}f}{unit} [{c['low']:+.{digits}f}, {c['high']:+.{digits}f}]"


def by_symbol(rows, value):
    """Mean over the sessions, one number per symbol."""
    return [np.mean([value(r) for r in rows if r["symbol"] == s]) for s in SYMBOLS]


def answers():
    real = load_results("study4_real_data")["rows"]
    sides = load_results("study5_buys_and_sells")["summary"]
    ahead = load_results("study6_out_of_sample")["summary"]
    one, four = (by_symbol(real, lambda r: r[k]["p"]) for k in ("clock", "four_clock"))
    delay = 1e3 * np.median([1 / r["clock"]["beta"][0] for r in real])
    gain = ahead["loglik_gain"]
    minute = ahead["deviance_reduction"]["60s"]["hawkes1 vs ewma_clock"]["mean"]
    return table(["Step", "Question", "Answer"], [
        ["1. Simulation", "Does the simulator match theory?", "yes, on five parameter sets"],
        ["2. Estimation", "Does maximum likelihood recover known parameters?",
         "yes, with a small bias and intervals that cover as announced"],
        ["3. Diagnostics", "Can we tell a right model from a wrong one?",
         "yes, from the residuals after time change"],
        ["4. Real data", "How much self-excitation is left once simultaneous executions and the time "
         "of day are handled?",
         f"p from {min(one):.2f} to {max(one):.2f} depending on the symbol, with a mean delay of about "
         f"{delay:.1f} ms; {min(four):.2f} to {max(four):.2f} with four kernels"],
        ["5. Buys and sells", "Do buy orders trigger buys, sells, or both?",
         f"both, but mostly their own side: {sides['own_p']['mean']:.2f} against "
         f"{sides['cross_p']['mean']:.2f}"],
        ["6. Out of sample", "Does the model beat a time-of-day Poisson process and an exponential "
         "moving average?",
         f"**when the next order comes: yes**, by {gain['hawkes1 - poisson']['mean']:.2f} and "
         f"{gain['hawkes1 - ewma_clock']['mean']:.2f} nats per order; **how many come in the next "
         f"minute: no**, its deviance is {1 - minute / 100:.1f} times that of the moving average"],
    ])


def verdicts():
    """H1 to H7, judged by the criteria of docs/HYPOTHESES.md."""
    study4, sides = load_results("study4_real_data"), load_results("study5_buys_and_sells")
    ahead = load_results("study6_out_of_sample")["summary"]
    checks = study4["checks"]
    n = checks["fits"]
    count = lambda prefix: next(v for k, v in checks.items() if k.startswith(prefix))
    drop = lambda a, b: np.mean([r[a]["p"] - r[b]["p"] for r in study4["rows"]])
    h2 = [count("H2 time of day lowers p, one"), count("H2 time of day lowers p, four")]
    h2_drop = [drop("merged", "clock"), drop("four_constant", "four_clock")]
    h3 = count("H3 placebo")
    h4 = [count("H4 one kernel rejected"), count("H4 distance at least halved")]
    gains = [ahead["loglik_gain"][f"hawkes1 - {r}"] for r in ("poisson", "ewma", "ewma_clock")]
    closest = min(gains, key=lambda c: c["mean"])
    minute = ahead["deviance_reduction"]["60s"]
    one, four = minute["hawkes1 vs ewma_clock"], minute["hawkes4 vs ewma_clock"]
    word = lambda held: "holds" if held else "**fails**"
    return table(["", "Hypothesis", "Result", "Verdict"], [
        ["H1", "Without merging, p is the share of executions that merging removes",
         f"{count('H1')}/{n} fits", word(count("H1") == n)],
        ["H2", "The time of day lowers p, a little with one kernel, more with four",
         f"{h2[0]}/{n} and {h2[1]}/{n} fits, by {h2_drop[0]:.3f} and {h2_drop[1]:.2f} on average",
         word(min(h2) == n and h2_drop[1] > h2_drop[0])],
        ["H3", "Placebo: p below 0.02 on a Poisson process, in at least 85% of the fits",
         f"{h3}/{n} fits, {100 * h3 / n:.0f}%", word(h3 >= 0.85 * n)],
        ["H4", "One kernel is rejected everywhere, four at least halve the distance",
         f"{h4[0]}/{n} and {h4[1]}/{n} fits", word(min(h4) == n)],
        ["H5", "Orders trigger their own side more than the other",
         f"{sides['own_above_cross']}/{sides['fits']} comparisons",
         word(sides["own_above_cross"] == sides["fits"])],
        ["H6", "Out of sample, one kernel has a better log-likelihood than each competitor",
         f"{interval(closest)} nats per order against the closest one, better in "
         f"{closest['better']}/{closest['of']}", word(all(c["low"] > 0 for c in gains))],
        ["H7", "Over 60 s, one kernel does not beat the corrected moving average; four may",
         f"deviance {1 - one['mean'] / 100:.1f} times as large with one kernel, "
         f"{1 - four['mean'] / 100:.1f} times with four", word(one["low"] <= 0)],
    ])


def bound(x, digits, side):
    """Round away from the data, so that "at most" and "at least" stay true."""
    scale = 10 ** digits
    return f"{(np.ceil(x * scale) if side == 'at most' else np.floor(x * scale)) / scale:,.{digits}f}"


def placebo():
    data = load_results("study4_real_data")
    added, n = data["added_checks"], len(data["rows"])
    smallest = min(r["four_clock"]["p"] for r in data["rows"])
    most, least = (lambda x, d: "at most " + bound(x, d, "at most"),
                   lambda x, d: "at least " + bound(x, d, "at least"))
    above = sum(r["four_clock"]["p"] >= 0.02 for r in data["rows"])
    return table(["", "simulated Poisson process", "market orders"], [
        ["gain in log-likelihood over Poisson, one kernel",
         most(added["placebo, largest gain in log-likelihood over Poisson"], 1),
         least(added["orders, smallest gain in log-likelihood over Poisson"], 0)],
        ["mean delay of the kernel",
         least(added["placebo p above 0.02, shortest mean delay (s)"], 1) + " s when p ≥ 0.02",
         most(1e3 * added["orders, longest mean delay with one kernel (s)"], 1) + " ms"],
        ["four kernels, total p of 0.02 or more",
         f"{added['four kernels, placebo p above 0.02']}/{n} fits", f"{above}/{n} fits"],
        ["four kernels, p from delays below one minute",
         most(added["four kernels, largest placebo p from delays below 60 s"], 2), least(smallest, 2)],
    ])


def simulation():
    return table(["λ", "p", "β", "simulated rate", "theory", "gap in standard errors"], [
        [f"{r['lam']}", f"{r['p']}", f"{r['beta']:g}", f"{r['simulated_rate']:.4f}",
         f"{r['theory']:.4f}", f"{(r['simulated_rate'] - r['theory']) / r['std_error']:+.1f}"]
        for r in load_results("study1_simulation")])


def estimation():
    rows = []
    for r in load_results("study2_estimation"):
        rows.append([f"{r['mean_events']:,.0f}"]
                    + [f"{r[k]['mean']:.3f} ± {r[k]['sd']:.3f}" for k in ("lam", "p", "beta")]
                    + [" / ".join(f"{100 * r[k]['coverage']:.1f}%" for k in ("lam", "p", "beta"))])
    return table(["expected events", "λ = 0.5", "p = 0.6", "β = 2", "coverage of 95% intervals"], rows)


def diagnostics():
    pvalue = lambda x: "< 0.001" if x < 1e-3 else f"{x:.2f}"
    return table(["fitted model", "distance to the exponential law", "p-value",
                  "correlation of consecutive residuals"], [
        [name, f"{c['ks_distance']:.3f}", pvalue(c["ks_pvalue"]), f"{c['lag1_correlation']:+.3f}"]
        for name, c in load_results("study3_diagnostics").items()])


def real_data():
    rows, data = [], load_results("study4_real_data")["rows"]
    for s in SYMBOLS:
        mean = lambda name, key="p": np.mean([r[name][key] for r in data if r["symbol"] == s])
        orders = np.mean([r["orders"] for r in data if r["symbol"] == s])
        rows.append([s, f"{orders:,.0f}"] + [f"{mean(k):.2f}" for k in ("raw", "merged", "clock",
                    "four_constant", "four_clock")] + [f"{mean('placebo'):.3f}"]
                    + [f"{mean(k, 'ks_distance'):.3f}" for k in ("clock", "four_clock")])
    return table(["symbol", "orders per session", "p, all executions", "p, merged",
                  "p, merged, time of day", "p, 4 kernels", "p, 4 kernels, time of day",
                  "p, placebo", "KS distance, 1 kernel", "KS distance, 4 kernels"], rows)


def buys_and_sells():
    data = load_results("study5_buys_and_sells")["rows"]
    rows = []
    for s in SYMBOLS:
        mean = lambda t, k: np.mean([r[t][k] for r in data if r["symbol"] == s])
        unknown = np.mean([r["left_out"] for r in data if r["symbol"] == s])
        delay = [np.median([1e3 / r[t][k] for r in data if r["symbol"] == s
                            for t in ("to_buys", "to_sells")]) for k in ("own_beta", "cross_beta")]
        rows.append([s] + [f"{mean(t, k):.2f}" for t, k in (
            ("to_buys", "own_p"), ("to_sells", "own_p"), ("to_sells", "cross_p"),
            ("to_buys", "cross_p"))] + [f"{d:.1f} ms" for d in delay] + [f"{100 * unknown:.0f}%"])
    return table(["symbol", "buy → buy", "sell → sell", "buy → sell", "sell → buy",
                  "delay, same side", "delay, opposite side", "side unknown, left out"], rows)


def likelihood_gain():
    gain = load_results("study6_out_of_sample")["summary"]["loglik_gain"]
    label = {"poisson": "Poisson, time-of-day rate", "ewma": "moving average",
             "ewma_clock": "moving average, corrected"}
    rows = []
    for rival, name in label.items():
        cells = [gain[f"{m} - {rival}"] for m in ("hawkes1", "hawkes4")]
        rows.append([name] + [x for c in cells for x in (interval(c), f"{c['better']}/{c['of']}")])
    return table(["competitor", "one kernel", "better in", "four kernels", "better in"], rows)


def count_forecasts():
    summary = load_results("study6_out_of_sample")["summary"]["deviance_reduction"]
    names = {"ewma vs poisson": "moving average", "ewma_clock vs poisson": "moving average, corrected",
             "hawkes1 vs poisson": "Hawkes, one kernel", "hawkes4 vs poisson": "Hawkes, four kernels"}
    return table(["model"] + [f"next {w.replace('s', ' s')}" for w in summary], [
        [name] + [interval(summary[w][key], 1, "%") for w in summary] for key, name in names.items()])


BLOCKS = {"answers": answers, "verdicts": verdicts, "placebo": placebo, "simulation": simulation, "estimation": estimation, "diagnostics": diagnostics,
          "real-data": real_data,
          "buys-and-sells": buys_and_sells, "likelihood": likelihood_gain, "counts": count_forecasts}


def main():
    old = new = README.read_text(encoding="utf-8")
    for name, build in BLOCKS.items():
        start, end = f"<!-- {name} -->\n", f"<!-- /{name} -->"
        if start not in new:  # a study without a table in the README yet
            print("no table for", name)
            continue
        head, rest = new.split(start)
        new = head + start + build() + "\n" + end + rest.split(end)[1]
    if "--check" in sys.argv:
        sys.exit("README tables are out of date" if new != old else 0)
    README.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
