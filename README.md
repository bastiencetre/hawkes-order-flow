# Hawkes processes for market order flow

**Do past market orders help to predict when the next ones arrive, better than a time-of-day curve
or a moving average?**

Market orders come in bursts. A Hawkes process describes them by an intensity that jumps at every
event, then decays:

```math
\lambda^*(t) = \lambda + p \sum_{t_i < t} \beta \, e^{-\beta (t - t_i)}
```

| Parameter | Meaning | Unit |
|---|---|---|
| λ | background intensity: rate of the events that nothing in the past explains | 1/s |
| p | branching ratio: mean number of events directly triggered by one event | none |
| β | decay rate: 1/β is the mean delay between an event and those it triggers | 1/s |

Many papers write (μ, α, β) for (λ, pβ, β).

**Short answer.** On sessions it has never seen, the Hawkes model says better than its competitors
*when* the next order comes. It does not say better *how many* orders come in the next second, ten
seconds or minute: there a plain moving average is as good or much better.

<!-- answers -->
| Step | Question | Answer |
| --- | --- | --- |
| 1. Simulation | Does the simulator match theory? | yes, on five parameter sets |
| 2. Estimation | Does maximum likelihood recover known parameters? | yes, with a small bias and intervals that cover as announced |
| 3. Diagnostics | Can we tell a right model from a wrong one? | yes, from the residuals after time change |
| 4. Real data | How much self-excitation is left once simultaneous executions and the time of day are handled? | p from 0.37 to 0.54 depending on the symbol, with a mean delay of about 0.3 ms; 0.57 to 0.77 with four kernels |
| 5. Buys and sells | Do buy orders trigger buys, sells, or both? | both, but mostly their own side: 0.35 against 0.12 |
| 6. Out of sample | Does the model beat a time-of-day Poisson process and an exponential moving average? | **when the next order comes: yes**, by 2.15 and 1.84 nats per order; **how many come in the next minute: no**, its deviance is 2.6 times that of the moving average |
<!-- /answers -->

The [hypotheses and the protocol](docs/HYPOTHESES.md) were committed before any study session was
extracted. Six hypotheses out of seven hold:

<!-- verdicts -->
|  | Hypothesis | Result | Verdict |
| --- | --- | --- | --- |
| H1 | Without merging, p is the share of executions that merging removes | 72/72 fits | holds |
| H2 | The time of day lowers p, a little with one kernel, more with four | 72/72 and 72/72 fits, by 0.003 and 0.18 on average | holds |
| H3 | Placebo: p below 0.02 on a Poisson process, in at least 85% of the fits | 56/72 fits, 78% | **fails** |
| H4 | One kernel is rejected everywhere, four at least halve the distance | 72/72 and 72/72 fits | holds |
| H5 | Orders trigger their own side more than the other | 144/144 comparisons | holds |
| H6 | Out of sample, one kernel has a better log-likelihood than each competitor | +1.84 [+1.71, +1.97] nats per order against the closest one, better in 45/45 | holds |
| H7 | Over 60 s, one kernel does not beat the corrected moving average; four may | deviance 2.6 times as large with one kernel, 1.8 times with four | holds |
<!-- /verdicts -->

## 1. Simulation

Thinning (Lewis and Shedler, Ogata): draw candidates at a rate that bounds the intensity, keep each
one with probability intensity / bound. The simulated rate is compared with λ / (1 − p):

<!-- simulation -->
| λ | p | β | simulated rate | theory | gap in standard errors |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 0.0 | 2 | 1.0028 | 1.0000 | +0.9 |
| 0.5 | 0.3 | 2 | 0.7093 | 0.7143 | -1.3 |
| 0.5 | 0.6 | 2 | 1.2573 | 1.2500 | +0.8 |
| 0.5 | 0.6 | 20 | 1.2475 | 1.2500 | -0.3 |
| 0.2 | 0.8 | 2 | 1.0095 | 1.0000 | +0.6 |
<!-- /simulation -->

![One simulated path, and mean intensity after an empty past against theory](figures/1_simulation.png)

The tests also check exact laws: first arrival, first waiting time after an event, mean and variance
of the counts, and the Poisson case p = 0.

## 2. Estimation

The log-likelihood is computed exactly in O(n) with the usual recursion, together with its gradient.
It is concave in (λ, p) but not in β, hence several starting points for β. Intervals come from the
observed information. Mean ± standard deviation of the estimates over 2,000 simulated paths per line:

<!-- estimation -->
| expected events | λ = 0.5 | p = 0.6 | β = 2 | coverage of 95% intervals |
| --- | --- | --- | --- | --- |
| 500 | 0.503 ± 0.055 | 0.595 ± 0.049 | 2.032 ± 0.302 | 95.5% / 95.2% / 94.6% |
| 2,000 | 0.501 ± 0.028 | 0.599 ± 0.025 | 2.007 ± 0.142 | 95.0% / 93.9% / 95.2% |
| 8,000 | 0.500 ± 0.015 | 0.600 ± 0.012 | 2.003 ± 0.072 | 93.8% / 94.8% / 94.7% |
<!-- /estimation -->

![Distribution of the estimates by sample size](figures/2_estimation.png)

## 3. Diagnostics

If the model is right, the integrated intensity between consecutive events follows an exponential
law with mean 1, independently of the past. On one simulated path:

<!-- diagnostics -->
| fitted model | distance to the exponential law | p-value | correlation of consecutive residuals |
| --- | --- | --- | --- |
| Hawkes | 0.008 | 0.57 | +0.005 |
| Poisson | 0.212 | < 0.001 | +0.284 |
<!-- /diagnostics -->

![Quantiles of the residuals for a Hawkes and a Poisson model](figures/3_residuals.png)

## 4. Real data

The data are the free sample files of Nasdaq TotalView-ITCH 5.0: eight sessions of December 2025 and
nine liquid symbols, from 9:45 to 15:45, plus one session of July 2019 used only to choose the
settings. The repository contains a reader that rebuilds the order book and deduces the side of each
market order. **No market data are included**; sizes and checksums of the files are in
`results/data_files.json`.

Two artefacts look like self-excitation. One large order that meets several resting orders is
reported as several executions at the same nanosecond, so they are merged into one event. And
activity changes during the day, so the background follows a curve with a knot every 30 minutes.

<!-- real-data -->
| symbol | orders per session | p, all executions | p, merged | p, merged, time of day | p, 4 kernels | p, 4 kernels, time of day | p, placebo | KS distance, 1 kernel | KS distance, 4 kernels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AAPL | 59,844 | 0.39 | 0.49 | 0.49 | 0.82 | 0.67 | 0.010 | 0.148 | 0.048 |
| MSFT | 57,610 | 0.37 | 0.54 | 0.54 | 0.81 | 0.69 | 0.011 | 0.154 | 0.039 |
| AMZN | 48,174 | 0.41 | 0.40 | 0.40 | 0.83 | 0.59 | 0.004 | 0.131 | 0.044 |
| NVDA | 173,848 | 0.53 | 0.45 | 0.45 | 0.90 | 0.76 | 0.014 | 0.128 | 0.043 |
| TSLA | 159,879 | 0.40 | 0.50 | 0.49 | 0.89 | 0.77 | 0.048 | 0.149 | 0.039 |
| INTC | 23,871 | 0.49 | 0.40 | 0.40 | 0.88 | 0.57 | 0.006 | 0.130 | 0.039 |
| CSCO | 16,337 | 0.50 | 0.41 | 0.41 | 0.81 | 0.58 | 0.015 | 0.142 | 0.044 |
| QQQ | 148,377 | 0.37 | 0.37 | 0.37 | 0.87 | 0.75 | 0.150 | 0.088 | 0.018 |
| SPY | 181,950 | 0.40 | 0.38 | 0.37 | 0.90 | 0.74 | 0.009 | 0.075 | 0.013 |
<!-- /real-data -->

![Branching ratio by symbol, with and without the two corrections, and placebo](figures/4_branching_ratio.png)

- **Without merging, p does not measure any reaction**: the kernel locks on the gap of one nanosecond
  used to separate simultaneous executions, and p is just the share of executions that merging removes.
- **With one kernel, the time of day hardly matters**, because the kernel lasts less than a millisecond.
  With four kernels, ignoring the time of day adds a lot of false excitation.
- **No model passes the test of step 3.** Four kernels come much closer than one.

**The placebo failed (H3).** On a Poisson process, where the true p is 0, the code finds more than 0.02
too often, and once 0.96. The checks below were added afterwards to understand why. The false p always
comes from a slow kernel, up to several hours, which cannot be told from the background curve and
hardly improves the likelihood. The excitation measured on market orders is of another kind, much
faster and with a huge gain in likelihood. But the total p of a model with a kernel about as long as
the session means nothing:

<!-- placebo -->
|  | simulated Poisson process | market orders |
| --- | --- | --- |
| gain in log-likelihood over Poisson, one kernel | at most 3.7 | at least 33,523 |
| mean delay of the kernel | at least 0.9 s when p ≥ 0.02 | at most 0.8 ms |
| four kernels, total p of 0.02 or more | 28/72 fits | 72/72 fits |
| four kernels, p from delays below one minute | at most 0.07 | at least 0.48 |
<!-- /placebo -->

## 5. Buys and sells

Mean number of orders triggered by one order, with one kernel per pair, and median of the mean delays:

<!-- buys-and-sells -->
| symbol | buy → buy | sell → sell | buy → sell | sell → buy | delay, same side | delay, opposite side | side unknown, left out |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AAPL | 0.41 | 0.41 | 0.11 | 0.09 | 0.2 ms | 2.3 ms | 13% |
| MSFT | 0.50 | 0.47 | 0.09 | 0.09 | 0.1 ms | 1.6 ms | 10% |
| AMZN | 0.33 | 0.31 | 0.10 | 0.10 | 0.2 ms | 3.0 ms | 14% |
| NVDA | 0.30 | 0.29 | 0.17 | 0.16 | 0.1 ms | 1.9 ms | 19% |
| TSLA | 0.43 | 0.43 | 0.08 | 0.08 | 0.2 ms | 1.5 ms | 7% |
| INTC | 0.40 | 0.38 | 0.09 | 0.09 | 0.1 ms | 3.5 ms | 32% |
| CSCO | 0.36 | 0.33 | 0.12 | 0.13 | 0.1 ms | 2.9 ms | 28% |
| QQQ | 0.25 | 0.25 | 0.17 | 0.17 | 0.3 ms | 6.0 ms | 2% |
| SPY | 0.24 | 0.24 | 0.17 | 0.17 | 0.2 ms | 3.3 ms | 3% |
<!-- /buys-and-sells -->

![Branching ratios on the same side and on the opposite side](figures/5_buys_and_sells.png)

The two sides are close to symmetric. The opposite side weighs more for the two index funds, QQQ and
SPY, and for NVDA. It also comes later than the same side.

## 6. Out of sample

Parameters are estimated on three sessions, frozen, then scored on the next one: five test sessions,
nine symbols. Brackets are 95% Student intervals over the five sessions.

**When does the next order come?** Gain in log-likelihood per order, in nats:

<!-- likelihood -->
| competitor | one kernel | better in | four kernels | better in |
| --- | --- | --- | --- | --- |
| Poisson, time-of-day rate | +2.15 [+2.05, +2.25] | 45/45 | +2.51 [+2.39, +2.63] | 45/45 |
| moving average | +1.84 [+1.71, +1.97] | 45/45 | +2.20 [+2.08, +2.33] | 45/45 |
| moving average, corrected | +1.84 [+1.71, +1.97] | 45/45 | +2.20 [+2.08, +2.33] | 45/45 |
<!-- /likelihood -->

**How many orders come next?** Reduction of the Poisson deviance of the counts, compared with the
time-of-day Poisson process (higher is better):

<!-- counts -->
| model | next 1 s | next 10 s | next 60 s |
| --- | --- | --- | --- |
| moving average | +18.3% [+5.9, +30.7] | +42.6% [+25.5, +59.8] | +58.5% [+45.2, +71.8] |
| moving average, corrected | +18.4% [+6.0, +30.8] | +43.3% [+26.3, +60.3] | +60.9% [+48.0, +73.8] |
| Hawkes, one kernel | +0.7% [-0.0, +1.5] | +1.8% [+0.1, +3.6] | +2.8% [+0.4, +5.2] |
| Hawkes, four kernels | +18.2% [+5.8, +30.5] | +35.1% [+16.4, +53.8] | +29.8% [+12.7, +46.9] |
<!-- /counts -->

![Deviance removed by each model at three horizons](figures/6_out_of_sample.png)

The two answers do not contradict each other. The likelihood rewards the model that knows an order is
likely within the next millisecond. One minute ahead this is useless: once its short memory has faded,
the one-kernel model falls back on the time-of-day pattern of the training sessions and cannot follow
a day that departs from it. The moving average, whose best memory is then a few minutes, can. Its
memory is also tuned for this very score, an advantage that the Hawkes models do not get.

## Limits

- Eight sessions of a single month, five of them for the test: the intervals are wide and say nothing
  about other periods.
- Nasdaq only. An order split over several exchanges is seen in part.
- Excitation is not causality. One trader who splits an order, or several who react to the same news,
  look the same as orders that trigger each other.
- The side of many orders that meet a hidden order is unknown (last column of step 5).
- On simulated sessions, four kernels overestimate p a little (0.41 to 0.48 for a true value of 0.41).
- The gain in likelihood is about delays below a millisecond. Nothing here shows that it can be traded.

## Reproduce

```bash
python3.12 -m venv ~/.venvs/hawkes-order-flow
source ~/.venvs/hawkes-order-flow/bin/activate
pip install -r requirements.txt
pytest

python scripts/study1_simulation.py
python scripts/study2_estimation.py
python scripts/study3_diagnostics.py
```

Market data go to `~/data/hawkes-order-flow`, or to the folder named by `HAWKES_DATA`:

```bash
python scripts/fetch_sessions.py development   # 3.7 GB
python scripts/fetch_sessions.py study         # 88 GB, one file at a time, deleted after extraction
python scripts/study4_real_data.py
python scripts/study5_buys_and_sells.py
python scripts/study6_out_of_sample.py
python scripts/update_readme.py                # tables of this page, from results/*.json
```

Steps 4 to 6 also run without market data, on simulated sessions whose parameters are known:

```bash
export HAWKES_DATA=/tmp/hawkes/data HAWKES_OUT=/tmp/hawkes
python scripts/simulate_sessions.py
python scripts/study4_real_data.py             # then study5 and study6
```

## Repository layout

```
hawkes/
├── simulation.py    # thinning, one or several streams
├── background.py    # constant or piecewise-linear background intensity
├── likelihood.py    # log-likelihood, gradient, maximum likelihood, intervals
├── diagnostics.py   # residuals after time change
├── forecast.py      # count forecasts, moving-average competitors
├── itch.py          # Nasdaq ITCH 5.0 reader and order book
└── orders.py        # from executions to market orders
scripts/             # one study per step, writes results/ and figures/
docs/HYPOTHESES.md   # written before opening the study sessions
```

## License

Code: MIT, see [LICENSE](LICENSE). The market data belong to Nasdaq and are not redistributed.
