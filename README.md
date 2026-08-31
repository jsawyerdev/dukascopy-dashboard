# Commodity Market Research

![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Open-source Python research by James Sawyer for commodity market data, regime
detection, market-profile analysis, and signal backtesting.

This repository combines three related projects into one research codebase:

- `dukascopy_dashboard`: fetches and persists Dukascopy OHLC data for gold,
  silver, WTI crude oil, and natural gas; engineers technical features; fits
  unsupervised market-regime models; and writes chart and JSON outputs.
- `bloomberg_terminal_analysis`: builds static terminal-style research charts
  with price structure, TPO/Market Profile, relative regression, and a
  pre-specified next-session bias backtest.
- `commodity_feature_backtest`: tests short-horizon commodity feature families
  including Kalman slope, variance ratio, semivariance, directional change,
  SSA, DMD, analogue forecasts, ordinal transition models, and walk-forward
  model selection.

The aim is reproducible research code, not trading advice. Outputs are
diagnostics for evaluating hypotheses against market data. Any result in this
repo should be treated as sample-specific unless it is backed by an explicit
out-of-sample or walk-forward test.

## Install

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

`uv` also works:

```bash
uv sync --extra dev
```

## Run

Update persisted Dukascopy data, refit regimes, and write the summary snapshot:

```bash
./run.sh
```

Run the individual research tracks:

```bash
.venv/bin/python -m dukascopy_dashboard.cli
.venv/bin/python -m dukascopy_dashboard.regime.cli
.venv/bin/python -m dukascopy_dashboard.summary --write output/summary.json

.venv/bin/python -m bloomberg_terminal_analysis.cli --all
.venv/bin/python -m bloomberg_terminal_analysis.backtest --all

.venv/bin/python -m commodity_feature_backtest.cli --start 2024-01-03 --end 2024-01-10
.venv/bin/python -m commodity_feature_backtest.kalman_research --start 2024-01-03 --end 2024-02-01 --bar-minutes 15
.venv/bin/python -m commodity_feature_backtest.forecast_research --help
.venv/bin/python -m commodity_feature_backtest.ordinal_research --help
.venv/bin/python -m commodity_feature_backtest.walk_forward_research --help
```

Installed console scripts are declared in `pyproject.toml` for the same entry
points.

## Repository Layout

```text
dukascopy_dashboard/            Incremental OHLC store, feature dashboard, HMM regimes
bloomberg_terminal_analysis/    Terminal-style TPO, regression, price-structure dashboard
commodity_feature_backtest/     Feature library, forecasts, and commodity backtests
tests/                          Namespaced regression tests for imported research modules
docs/                           Detailed methodology notes from the original projects
assets/                         Small example images used by the documentation
data/                           Local generated data, ignored by git
output*/                        Local generated reports and charts, ignored by git
```

## Method Notes

Detailed notes are kept per research track:

- [Dukascopy dashboard and regime detector](docs/dukascopy-dashboard.md)
- [Terminal-style market analysis](docs/terminal-analysis.md)
- [Commodity feature backtest](docs/commodity-feature-backtest.md)

## Data

Market data is fetched from Dukascopy through `dukascopy-python` or direct CSV
requests depending on the module. Local caches and generated reports are ignored
by git. The repository is intended to publish source, tests, methodology, and
small example assets rather than large downloaded market-data snapshots.

## Development

```bash
uv run pytest -q
uv run ruff check .
uv run black --check .
python3.13 -m compileall -q dukascopy_dashboard bloomberg_terminal_analysis commodity_feature_backtest tests
```

## License

MIT. See [LICENSE](LICENSE).
