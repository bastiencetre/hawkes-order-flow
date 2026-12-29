"""Step 2: bias of the maximum likelihood estimator and coverage of its 95% intervals."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import BLUE, MUTED, ORANGE, plt, save_figure, save_results

from hawkes.likelihood import confidence_intervals, fit, single_stream
from hawkes.simulation import simulate_hawkes

TRUTH = np.array([0.5, 0.6, 2.0])
HORIZONS = (400.0, 1_600.0, 6_400.0)  # about 500, 2,000 and 8,000 events
N_PATHS = 2_000


def one_path(args):
    horizon, seed = args
    rng = np.random.default_rng([int(horizon), seed])
    session = single_stream(simulate_hawkes(*TRUTH, horizon, rng), horizon)
    result = fit([session], beta_starts=[(0.5,), (8.0,)])
    estimate = np.concatenate([result.coef, result.p, result.beta])
    try:
        interval = confidence_intervals([session], result)
    except np.linalg.LinAlgError:
        interval = np.full((3, 2), np.nan)
    return estimate, interval


def main():
    rows, estimates = [], {}
    with ProcessPoolExecutor(8) as pool:
        for horizon in HORIZONS:
            out = list(pool.map(one_path, [(horizon, s) for s in range(N_PATHS)], chunksize=25))
            est = np.array([o[0] for o in out])
            ci = np.array([o[1] for o in out])
            hit = (ci[:, :, 0] <= TRUTH) & (TRUTH <= ci[:, :, 1])  # a missing interval is a miss
            estimates[horizon] = est
            row = {"horizon": horizon, "mean_events": float(TRUTH[0] / (1 - TRUTH[1]) * horizon),
                   "paths": N_PATHS}
            for i, name in enumerate(("lam", "p", "beta")):
                row[name] = {"truth": float(TRUTH[i]), "mean": float(est[:, i].mean()),
                             "sd": float(est[:, i].std(ddof=1)), "coverage": float(hit[:, i].mean())}
                print(f"T={horizon:>6.0f} {name:>4}: mean {est[:, i].mean():.4f}, "
                      f"sd {est[:, i].std():.4f}, coverage {hit[:, i].mean():.1%}")
            rows.append(row)
    save_results("study2_estimation", rows)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    names = ("λ, background", "p, branching ratio", "β, decay")
    for i, (ax, name) in enumerate(zip(axes, names)):
        for x, horizon in enumerate(HORIZONS):
            q = np.percentile(estimates[horizon][:, i], [2.5, 25, 75, 97.5])
            ax.plot([x, x], q[[0, 3]], color=BLUE, lw=1.5)
            ax.plot([x, x], q[[1, 2]], color=BLUE, lw=6, solid_capstyle="round")
            ax.plot(x, estimates[horizon][:, i].mean(), "o", color=ORANGE, ms=6, mec="white")
        ax.axhline(TRUTH[i], color=MUTED, lw=1, ls="--")
        ax.set_xticks(range(3), [f"{1.25 * h:,.0f}" for h in HORIZONS])
        ax.set(title=name, xlabel="expected events per path", xlim=(-0.5, 2.5))
        ax.grid(axis="x", visible=False)
    axes[0].plot([], [], "o", color=ORANGE, label="mean estimate")
    axes[0].plot([], [], color=BLUE, lw=6, label="middle 50%")
    axes[0].plot([], [], color=BLUE, lw=1.5, label="middle 95%")
    axes[0].plot([], [], color=MUTED, lw=1, ls="--", label="true value")
    axes[0].legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, "2_estimation")


if __name__ == "__main__":
    main()
