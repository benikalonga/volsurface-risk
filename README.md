# Volsurface Risk

A derivatives pricing and risk engine in Python. It builds an arbitrage-checked volatility surface, calibrates a Heston model to it, prices European and American options, and measures portfolio risk by full revaluation.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/uvicorn volsurface.api:app --port 8100
```

Open http://localhost:8100. The first load takes a few seconds because it calibrates the model.

## What is inside

| Module | Purpose | How it is checked |
| --- | --- | --- |
| `black.py` | Prices, Greeks, implied volatility | Finite differences, parity, round trip |
| `heston.py` | Fourier pricing, calibration, QE simulation | Monte Carlo against Fourier, parameter recovery |
| `svi.py` | SVI slices, butterfly and calendar checks | Known arbitrageable slice |
| `pde.py` | Crank-Nicolson with penalty for early exercise | 2000-step binomial tree |
| `risk.py` | Scenarios, VaR, ES, Euler allocation | Allocation sums to portfolio ES |

All market data, positions and desk details are synthetic. Fake values are marked with `//demo value`.

See [docs/ROADMAP.md](docs/ROADMAP.md) for limits and planned work.
