"""Paths, figure style and result files shared by the studies."""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = Path(os.environ.get("HAWKES_DATA", Path.home() / "data" / "hawkes-order-flow"))
SYMBOLS = ("AAPL", "MSFT", "AMZN", "NVDA", "TSLA", "INTC", "CSCO", "QQQ", "SPY")
SESSIONS = {
    "development": {"2019-07-30": "07302019.NASDAQ_ITCH50.gz"},
    "study": {f"2025-12-{d:02d}": f"S12{d:02d}25-v50.txt.gz" for d in (8, 9, 10, 11, 12, 16, 17, 18)},
}

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": MUTED,
    "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.8,
})


def save_figure(fig, name):
    path = ROOT / "figures" / f"{name}.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))


def save_results(name, results):
    path = ROOT / "results" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("wrote", path.relative_to(ROOT))


def load_results(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def load_executions(date, symbol):
    """Executions of one symbol, extracted beforehand by fetch_sessions.py."""
    names = {**SESSIONS["development"], **SESSIONS["study"]}
    with np.load(DATA / "extracts" / f"{Path(names[date]).stem}_{symbol}.npz") as f:
        return f["executions"]
