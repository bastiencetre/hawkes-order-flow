"""Step 1: simulated paths against theory (figure 1 and results/study1_simulation.json)."""

import numpy as np
from common import BLUE, MUTED, ORANGE, plt, save_figure, save_results

from hawkes.simulation import intensity, mean_intensity, simulate_hawkes

LAM, P, BETA = 0.5, 0.6, 2.0


def long_run_rates(horizon=100_000.0):
    rows = []
    for k, (lam, p, beta) in enumerate([(1.0, 0.0, 2.0), (0.5, 0.3, 2.0), (0.5, 0.6, 2.0),
                                        (0.5, 0.6, 20.0), (0.2, 0.8, 2.0)]):
        times = simulate_hawkes(lam, p, beta, horizon, np.random.default_rng(100 + k))
        rows.append({
            "lam": lam, "p": p, "beta": beta, "events": int(times.size),
            "simulated_rate": times.size / horizon, "theory": mean_intensity(lam, p),
            "std_error": float(np.sqrt(lam / (1 - p) ** 3 / horizon)),
        })
    return rows


def build_up(n_paths=20_000, horizon=8.0, step=0.25):
    """Mean intensity after an empty past, from the counts of many short paths."""
    rng = np.random.default_rng(1)
    edges = np.arange(0.0, horizon + step, step)
    counts = np.zeros(edges.size - 1)
    for _ in range(n_paths):
        counts += np.histogram(simulate_hawkes(LAM, P, BETA, horizon, rng), edges)[0]
    return (edges[1:] + edges[:-1]) / 2, counts / (n_paths * step)


def main():
    rows = long_run_rates()
    for r in rows:
        z = (r["simulated_rate"] - r["theory"]) / r["std_error"]
        print(f"lam={r['lam']} p={r['p']} beta={r['beta']:>4}: simulated {r['simulated_rate']:.4f}, "
              f"theory {r['theory']:.4f} ({z:+.1f} standard errors)")
    save_results("study1_simulation", rows)

    times = simulate_hawkes(LAM, P, BETA, 30.0, np.random.default_rng(12))
    grid = np.sort(np.concatenate([np.linspace(0, 30, 3001), times, times + 1e-9]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.2), width_ratios=(1.7, 1))
    left.plot(grid, [intensity(t, times, LAM, P, BETA) for t in grid], color=BLUE, lw=1.3)
    left.axhline(LAM, color=MUTED, lw=1, ls="--")
    left.plot(times, np.full(times.size, 0.08), "|", color=ORANGE, ms=9, mew=1.4)
    left.set(title="One path: each event raises the intensity", xlabel="time (s)",
             ylabel="intensity (events/s)", ylim=(0, None), xlim=(0, 30))
    left.annotate("background λ", (30, LAM), xytext=(-2, 3), textcoords="offset points",
                  ha="right", color=MUTED)

    centre, rate = build_up()
    t = np.linspace(0, 8, 200)
    m = mean_intensity(LAM, P)
    right.plot(centre, rate, "o", color=ORANGE, ms=4, label="20,000 simulated paths")
    right.plot(t, m * (1 - P * np.exp(-BETA * (1 - P) * t)), color=BLUE, label="theory")
    right.axhline(m, color=MUTED, lw=1, ls="--")
    right.annotate("λ / (1 − p)", (8, m), xytext=(-2, 4), textcoords="offset points", ha="right",
                   color=MUTED)
    right.set(title="Mean intensity after an empty past", xlabel="time (s)", ylim=(0, 1.5))
    right.legend(loc="lower right")
    fig.tight_layout()
    save_figure(fig, "1_simulation")


if __name__ == "__main__":
    main()
