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

> **Status:** steps 1 to 3 are done on simulated data. Steps 4 to 6 are coded, their
> [hypotheses and protocol](docs/HYPOTHESES.md) were committed before the market data were opened,
> and their results are not in yet.

| Step | Question | Answer |
|---|---|---|
| 1. Simulation | Does the simulator match theory? | yes, on five parameter sets |
| 2. Estimation | Does maximum likelihood recover known parameters? | yes, with a small bias and intervals that cover as announced |
| 3. Diagnostics | Can we tell a right model from a wrong one? | yes, from the residuals after time change |
| 4. Real data | How much self-excitation is left once simultaneous executions and the time of day are handled? | pending |
| 5. Buys and sells | Do buy orders trigger buys, sells, or both? | pending |
| 6. Out of sample | Does the model beat a time-of-day Poisson process and an exponential moving average? | pending |

The answer to step 6 will be published whatever it is.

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

## 4 to 6. Market data

The data are the free sample files of Nasdaq TotalView-ITCH 5.0: eight sessions of December 2025 and
nine liquid symbols, plus one session of July 2019 used only to choose the settings. The repository
contains a reader that rebuilds the order book and deduces the side of each market order. **No market
data are included**; sizes and checksums of the files are in `results/data_files.json`.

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
