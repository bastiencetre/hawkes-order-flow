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

> **Status:** started in December 2026, step 1 in progress. No result yet.

| Step | Question | Result |
|---|---|---|
| 1. Simulation | Does the simulator match the mean intensity λ / (1 − p) and the exact law of the first arrivals? | in progress |
| 2. Estimation | Does maximum likelihood recover known parameters, with what bias and interval coverage? | |
| 3. Diagnostics | After the time change, are the waiting times exponential with mean 1? | |
| 4. Real data | How much apparent self-excitation comes from identical timestamps and from the time of day? | |
| 5. Buys and sells | Do buy orders trigger buys, sells, or both? | |
| 6. Out of sample | Does the model beat a Poisson process with a time-of-day rate, and an exponential moving average? | |

The answer to step 6 will be published whatever it is.

## Quick start

```bash
python3.12 -m venv ~/.venvs/hawkes-order-flow
source ~/.venvs/hawkes-order-flow/bin/activate
pip install -r requirements.txt
pytest
```

## Repository layout

```
hawkes/
└── simulation.py       # conditional intensity, stationary mean, thinning
tests/
└── test_simulation.py  # exact laws, not only the mean
```

## License

MIT, see [LICENSE](LICENSE).
