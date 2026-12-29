"""Step 3: residuals after time change, for the right model and for a wrong one."""

import numpy as np
from common import BLUE, MUTED, ORANGE, plt, save_figure, save_results

from hawkes.diagnostics import check_residuals, residuals
from hawkes.likelihood import Model, fit, single_stream
from hawkes.simulation import simulate_hawkes


def main():
    horizon = 8_000.0
    session = single_stream(
        simulate_hawkes(0.5, 0.6, 2.0, horizon, np.random.default_rng(31)), horizon)
    models = {
        "Hawkes": fit([session], beta_starts=[(0.5,), (8.0,)]),
        "Poisson": fit([session], Model(kernel_sources=()), beta_starts=[()]),
    }
    res = {name: residuals(session, result) for name, result in models.items()}
    checks = {name: check_residuals(r) for name, r in res.items()}
    for name, c in checks.items():
        print(f"{name:>8}: KS distance {c['ks_distance']:.4f} (p-value {c['ks_pvalue']:.2g}), "
              f"lag-1 correlation {c['lag1_correlation']:+.3f} (z = {c['lag1_z']:+.1f})")
    save_results("study3_diagnostics", checks)

    fig, ax = plt.subplots(figsize=(4.6, 4))
    for (name, r), color in zip(res.items(), (BLUE, ORANGE)):
        q = (np.arange(r.size) + 0.5) / r.size
        ax.plot(-np.log(1 - q), np.sort(r), color=color, label=f"{name} model")
    ax.plot([0, 9], [0, 9], color=MUTED, lw=1, ls="--", label="exponential law")
    ax.set(title="Residuals on simulated Hawkes data", xlabel="theoretical quantile",
           ylabel="residual quantile", xlim=(0, 9), ylim=(0, 14))
    ax.legend(loc="upper left")
    save_figure(fig, "3_residuals")


if __name__ == "__main__":
    main()
