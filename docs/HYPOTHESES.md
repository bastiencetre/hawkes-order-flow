# Hypotheses and protocol for the market data

Written on 29 December 2026, before downloading any file of the study sessions. The settings below
come from one development session, 30 July 2019, which is not used in the results
(`scripts/development_session.py`). Changes made afterwards are listed at the end.

## Data

- Nasdaq TotalView-ITCH 5.0 sample files. Study: the eight full sessions available for December
  2025 (8 to 12, 16 to 18). The shortened session of 28 November 2025 is left out.
- Nine liquid symbols, chosen beforehand: AAPL, MSFT, AMZN, NVDA, TSLA, INTC, CSCO, QQQ, SPY.
- Window: 9:45 to 15:45, to stay away from the opening and closing auctions. Every session starts
  with an empty past.
- **Event = market order**: executions with the same nanosecond timestamp are merged. On the
  development session, 26 to 54% of the executions share the timestamp of the previous one, while
  only 0.2 to 0.4% follow it by less than a microsecond.
- Side: opposite of the resting order. Against a hidden order the file does not give it, so it is
  deduced from the price relative to the middle of the quotes. Orders whose side stays unknown
  count as events in the one-stream models and are left out of the buy/sell model.

## Models

- **Background**: constant, or piecewise linear with a knot every 30 minutes.
- **Hawkes**: one exponential kernel (main model), or four (longer memory).
- **Competitors**: Poisson process with the time-of-day curve; exponential moving average of the
  order rate; the same moving average corrected by the time-of-day curve.

## Hypotheses

| | Hypothesis | How it is judged |
|---|---|---|
| H1 | Merging simultaneous executions lowers the branching ratio p. | One kernel, constant background, all executions kept in file order one nanosecond apart, against merged orders. Expected on all symbols. |
| H2 | A time-of-day background lowers p. The effect is small with one kernel, larger with four. | Same orders, constant against time-of-day background. |
| H3 | Placebo: on a Poisson process simulated with the fitted time-of-day curve, the same code finds p below 0.02. | One simulated path per symbol and session. |
| H4 | One exponential kernel does not describe the data: residuals are rejected everywhere, and four kernels at least halve the Kolmogorov distance. | Residuals after time change. With thousands of orders any model is rejected, so the distance matters more than the p-value. |
| H5 | Buys trigger buys and sells trigger sells more than they trigger each other. | Two-stream model, one kernel per pair. |
| H6 | Out of sample, the one-kernel model has a better log-likelihood than each competitor. | See below. |
| H7 | For the number of orders in the next 60 seconds, the one-kernel model does **not** beat the corrected moving average: its memory is a few milliseconds long. Four kernels may. | See below. |

## Out-of-sample protocol

- Walk forward: parameters are estimated on the three previous sessions, then frozen and scored on
  the next one. This gives five test sessions.
- Score 1: difference of log-likelihood per order, in nats.
- Score 2: forecasts of the number of orders in the next 1, 10 and 60 seconds, made at regular
  times without overlap, scored by the mean Poisson deviance. The decay of each moving average is
  tuned on the training sessions for each horizon and for this very score, an advantage that the
  Hawkes models do not get.
- Uncertainty: the orders of one day are not independent, nor are the symbols of one day. The
  difference is averaged over the nine symbols within a session, and a 95% Student interval is
  computed over the five sessions.
- The result is reported whatever it is.

## Changes after this date

None.
