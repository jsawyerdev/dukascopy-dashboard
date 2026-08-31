# Terminal-Style Market Analysis

Static, terminal-styled market analysis dashboard for commodities (gold,
silver, oil, natural gas), combining three analytical families in one image,
each with its computed statistics printed on the chart:

- **Price panel** (top) - raw close price, local swing highs/lows
  (`scipy.signal.argrelextrema`), running drawdown/retracement shading, and
  event markers. No indicator overlay (no moving average, RSI, MACD, etc).
- **TPO / Market Profile panel** (lower-left) - one session's Time Price
  Opportunity profile: Point of Control (POC), Value Area High/Low
  (VAH/VAL), Initial Balance, range extension, single prints, poor
  high/low, and a balanced-vs-directional read, rendered as an actual
  letter-column TPO chart.
- **Regression panel** (lower-right) - OLS regression of the security's
  daily returns on a benchmark's daily returns (`scipy.stats.linregress`):
  beta, alpha, correlation, R^2, p-value, scatter with fitted line, and
  marginal return histograms.
- **Relative performance strip** (bottom) - rebased cumulative performance,
  security vs benchmark, plus a **next-session bias** box (see below).

All statistics are computed with numpy/pandas/scipy; matplotlib only
renders precomputed arrays.

## Next-session bias

`session_bias.py` turns classical Market Profile "day type" reasoning into
a directional score across the last `--bias-sessions` complete sessions.
This is **not a validated trading signal** - it is a codified heuristic,
shown with its full reasoning so it can be judged rather than trusted:

- **POC migration** - sign of the linear-fit slope of POC across the
  recent sessions.
- **Value-area acceptance/rejection** - did the latest session close above
  the prior session's VAH, below its VAL, or inside it.
- **Range-extension direction** - did the latest session extend one-sided
  beyond its own initial balance.

Each rule casts one vote in `{-1, 0, +1}`; the summed score (`-3` to `+3`)
maps to Bullish / Bearish / Neutral. Separately, the fraction of recent
sessions that were directional (vs. balanced) sets a **regime** read
(Trending / Rotational / Mixed), since the same score means more in a
trending regime than a rotational one. See `tests/test_session_bias.py`
for hand-traced bullish, bearish, and regime-classification examples.

## Backtest: does the bias engine actually predict anything?

`backtest.py` walk-forward tests the pre-specified `session_bias` label
(Bullish/Bearish/Neutral -> +1/-1/0) against real history, with no lookahead
(day T's bias uses only sessions complete by day T, predicting T -> T+1's
return) and no retuning of the existing thresholds - that would be exactly
the data-snooping trap this README warns about elsewhere. For each
instrument it reports: hit rate, gross/net annualized Sharpe (cost is the
instrument's own real bid/ask spread, not assumed), a buy-and-hold and
plain-momentum control, a joint OLS regression testing whether the bias
score adds anything beyond momentum, and a permutation-test p-value.

```bash
uv run python -m bloomberg_terminal_analysis.backtest --all
```

**Result as of 2026-08-29** (2 years, ~600-620 sessions/instrument):

| Security | N | Hit% | Sharpe net | Buy&Hold Sharpe | Bias t-stat | Perm. p-value |
|---|---|---|---|---|---|---|
| gold | 618 | 50.3% | +0.02 | +1.19 | +1.74 | 0.447 |
| silver | 618 | 47.1% | -0.65 | +1.00 | +1.55 | 0.600 |
| oil | 596 | 45.8% | -0.94 | +0.40 | +0.66 | 0.804 |
| natgas | 617 | 48.2% | -1.52 | +0.49 | +1.03 | 0.708 |

No instrument's hit rate clears 50.3%; net Sharpe is negative in three of
four and negligible in the fourth; no bias t-stat reaches conventional
significance; every permutation p-value is far above 0.05. Buy-and-hold
beat every directional call by a wide margin, because all four commodities
trended up over this window - a reminder that "the market went up" has to
be beaten before a long/short signal is worth anything. This is the
empirical answer to "is there alpha in Value Area alone": no, not in this
pre-specified form, over this sample, net of realistic costs.

What this does **not** establish: ~600 observations per instrument can't
rule out a small effect at conventional confidence; this is one ~2-year
window, not a claim about all regimes; and the momentum control's 5-day
lookback lands in short-horizon-reversal territory (not the multi-month
academic momentum literature) - its coefficient was significantly negative
in three of four instruments, an interesting side-finding this backtest
was not designed to validate, so treat it as exploratory, not confirmed.

## Usage

One-time setup:

```bash
uv sync --extra dev
```

One instrument:

```bash
uv run python -m bloomberg_terminal_analysis.cli --security gold --benchmark silver
```

**All four instruments in one command** (the "run everything, fresh" case) -
runs all four canonical pairs and writes four PNGs to `output/`:

```bash
uv run python -m bloomberg_terminal_analysis.cli --all
```

Each fetch is cached locally (`.cache/`, TTL 12h daily / 1h intraday), so
re-running is fast and doesn't hit Dukascopy again unless the cache has
expired. Add `--refresh` to force a fresh pull regardless of cache age -
this is what you want for "give me today's data right now":

```bash
uv run python -m bloomberg_terminal_analysis.cli --all --refresh
```

One instrument in the batch failing (e.g. a transient network error) does
not stop the others - `--all` logs and continues, then reports a
saved/failed count at the end; it only raises if every pair failed.

Output PNG defaults to `output/<security>_<tpo-session-date>.png`. Key flags:

| Flag | Default | Meaning |
|---|---|---|
| `--security` | `gold` | Instrument to analyze: `gold`, `silver`, `oil`, `natgas` |
| `--benchmark` | `silver` | Instrument to regress `--security` against |
| `--all` | off | Run all four canonical pairs; ignores `--security`/`--benchmark`/`--output` |
| `--refresh` | off | Bypass the cache and force a fresh fetch |
| `--daily-lookback-days` | `730` | Daily history window for price/regression |
| `--intraday-interval` | `30m` | TPO bracket size: `15m`, `30m`, `1h` |
| `--tpo-tick-size` | per-instrument | TPO price bin size (see below); override to set explicitly |
| `--value-area-fraction` | `0.70` | Value area target (70% is convention, not a proven optimum) |
| `--initial-balance-brackets` | `2` | Leading brackets forming the initial balance |
| `--swing-order` | `5` | Bars each side required to count as a swing high/low |
| `--bias-sessions` | `5` | Recent complete sessions used for the next-session bias |
| `--intraday-lookback-days` | `12` | Intraday history window (must comfortably cover `--bias-sessions`) |

Run `uv run python -m bloomberg_terminal_analysis.cli --help` for the full list.

There is no single natural "benchmark" for a set of commodities the way an
equity has an index; `--all` (and `config.CANONICAL_PAIRS`) pairs each
instrument with the other member of its own complex (precious metals,
energy) rather than inventing a synthetic composite benchmark. Any of the
four can be `--security` or `--benchmark`; regression stats (correlation,
R^2, p, n) are symmetric either way, beta/alpha are not.

## Data

Market data comes from Dukascopy via `dukascopy-python`, cached locally
(`.cache/`, pickle, TTL-based: 12h daily / 1h intraday) to avoid repeated
network calls. Commodities trade close to 24h/day, so a TPO "session" here
is one UTC calendar date; the panel uses the most recent **complete** one
(the in-progress day is skipped). `Volume` is Dukascopy's tick-volume
liquidity proxy, not a real futures contract volume figure.

Per-instrument default TPO tick sizes (`config.DEFAULT_TICK_SIZES`) were
picked so a typical session's range spans roughly 20-40 price bins - gold
at ~$4600 needs a much coarser tick (5.0) than natgas at ~$3 (0.005).

## Methodology notes / known limitations

- **Value area expansion** starts at the POC and repeatedly adds whichever
  adjacent price level has more TPOs, stopping once the accumulated
  fraction reaches `--value-area-fraction`; a tie adds both neighboring
  levels together in the same step. This is the standard TPO-count method;
  see `tests/test_tpo_profile.py` for a fully hand-verified example.
- **Balanced vs. directional** is a simplified heuristic (value area width /
  session range >= 0.5 => balanced), not a formal statistical test.
- **Poor high/low** is inferred from whether the extreme price row has more
  than one TPO (a flat edge, i.e. no single-print rejection tail).
- **Initial Balance** uses the first N brackets of the UTC day as a stand-in
  for the traditional "first hour of the pit session" - there is no
  COMEX/NYMEX session-hours calendar here, just the UTC day boundary.
- Regression uses **simple daily returns**, not log returns, and an
  ordinary (non-robust) least-squares fit; a zero-variance benchmark
  (constant returns) is rejected rather than silently producing NaN.
- Swing detection (`argrelextrema` with strict `order=N` comparators) finds
  *local* extrema over the given window; it is not a fractal/ZigZag filter
  and will mark more swings on noisier series or lower `--swing-order`.
- For backtesting or any use of the TPO profile as a live/causal signal,
  recompute developing POC/VAH/VAL using only data available at each
  decision point - using a completed session's values earlier in that same
  session is lookahead bias. This project only builds the completed-session
  profile.

## Development

```bash
uv run pytest -q
uv run ruff check src tests
uv run black src tests
uv run mypy src
```

## Layout

```
src/bloomberg_terminal_analysis/
  config.py             # Dukascopy instrument map, default tick sizes, intervals
  data.py                # dukascopy-python fetch + local cache + session/alignment helpers
  tpo_profile.py          # TPO profile, value area, letter grid, session stats (numpy)
  regression.py            # OLS return regression: beta/alpha/r/R^2 (numpy/scipy)
  price_analysis.py        # swing highs/lows + drawdown (numpy/scipy)
  session_bias.py           # rule-based next-session bias across recent TPO sessions
  backtest.py               # walk-forward test of session_bias against real returns
  terminal_style.py        # matplotlib "Bloomberg terminal" rcParams + chrome helpers
  dashboard.py              # composes the four panels into one static figure
  cli.py                    # argparse entry point wiring it all together
tests/                      # hand-verified numeric tests for the analysis modules
```
