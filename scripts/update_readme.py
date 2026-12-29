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
        rows.append([s] + [f"{mean(t, k):.2f}" for t, k in (
            ("to_buys", "own_p"), ("to_buys", "cross_p"), ("to_sells", "own_p"),
            ("to_sells", "cross_p"))])
    return table(["symbol", "buy → buy", "sell → buy", "sell → sell", "buy → sell"], rows)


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


BLOCKS = {"simulation": simulation, "estimation": estimation, "diagnostics": diagnostics,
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
