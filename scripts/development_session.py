"""Settings chosen on the development session (30 July 2019), which is not used in any result."""

import numpy as np
from common import SYMBOLS, load_executions

from hawkes.orders import CLOSE, NS, OPEN, market_orders

DATE = "2019-07-30"


def main():
    print("symbol  executions  hidden  same-ns   <1us  <10us  <100us   <1ms  "
          "orders(gap 0)  no side  /s")
    for symbol in SYMBOLS:
        ex = load_executions(DATE, symbol)
        ex = ex[(ex["ts"] >= OPEN) & (ex["ts"] < CLOSE)]
        gaps = np.diff(ex["ts"])
        shares = [np.mean(gaps == 0)] + [np.mean((gaps > 0) & (gaps < g))
                                         for g in (1e3, 1e4, 1e5, 1e6)]
        times, side = market_orders(ex, OPEN + 900 * NS, CLOSE - 900 * NS)
        print(f"{symbol:<6} {ex.size:>11,} {np.mean(ex['kind'] == ord('P')):>7.1%} "
              + " ".join(f"{s:>7.1%}" for s in shares)
              + f" {times.size:>13,} {np.mean(side == 0):>8.1%} {times.size / 21_600:>5.2f}")


if __name__ == "__main__":
    main()
