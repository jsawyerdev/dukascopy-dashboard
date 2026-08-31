# Commodity Feature Backtest

NumPy-first research project for causal short-horizon commodity indicators.

The command-line backtest downloads Dukascopy candle data, caches it as CSV, scores each signal
against the next candle direction, and writes a CSV report plus PNG graphs.

Implemented feature families:

- Kalman local-linear trend
- Variance ratio
- Realized semivariance and RSJ
- Directional change and overshoot
- Singular Spectrum Analysis terminal trend
- L1 trend filtering
- Autoregressive Yule-Walker forecast
- DFA/Hurst persistence estimate
- Theil-Sen robust slope
- Regression slope t-statistic
- Price-path overreaction
- Shannon entropy
- Microprice
- Queue imbalance
- Order Flow Imbalance
- Hawkes intensity imbalance

The default backtest uses Dukascopy 5-minute candles for:

- `GOLD` -> `XAU/USD`
- `SILVER` -> `XAG/USD`
- `BRENT` -> `E_Brent`
- `CRUDE` -> `E_Light`
- `NATGAS` -> `GAS.CMD/USD`

Microprice, queue imbalance, OFI, and Hawkes functions are implemented in the library, but they
are not included in the default candle backtest because they require tick/order-book event data.

## Quick Start

```bash
cd commodity-market-research
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
commodity-feature-backtest --start 2024-01-03 --end 2024-01-10
```

The same run can be launched without installing the console script:

```bash
cd commodity-market-research
.venv/bin/python -m commodity_feature_backtest.cli --start 2024-01-03 --end 2024-01-10
```

## Outputs

Generated reports are written to `outputs/`:

- `metrics.csv`
- `summary.txt`
- `accuracy_by_signal.png`
- `equity_curves.png`
- `accuracy_heatmap.png`
- `accuracy_return_scatter.png`
- `best_signal_equity_by_symbol.png`
- `best_strategy_by_commodity.png`
- `rolling_accuracy.png`

Cached Dukascopy candles are written to `data/cache/`. Delete a cache file if you want to force a
fresh download for the same symbol/date/interval.

## Latest Sample Run

Command:

```bash
.venv/bin/python -m commodity_feature_backtest.cli --start 2024-01-03 --end 2024-01-10
```

Result:

```text
Backtest window: 2024-01-03T00:00:00+00:00 to 2024-01-10T00:00:00+00:00
Bar size: 5 minutes
Cost model: 0.500 bps per position change
Most accurate overall: kalman_slope_z accuracy=52.27% coverage=45.19% total_return=29.03% sharpe=7.09

Overall ranking by directional accuracy:
strategy                      accuracy  coverage    return   sharpe     obs
kalman_slope_z                 52.27%   45.19%   29.03%     7.09    3061
entropy_gated_regression       52.02%   47.39%    6.08%     2.10    3210
ar_4                           51.36%   91.94%  -20.03%    -5.59    6227
regression_tstat               51.21%   85.43%   20.23%     4.76    5786
theil_sen                      51.06%   91.23%   19.93%     4.55    6179
dfa_hurst                      50.85%   65.19%    6.21%     1.75    4415
rsj                            50.53%   78.22%   16.64%     4.10    5298
trend_consensus                50.22%   26.93%    2.01%     0.76    1824
ssa_forecast                   50.13%   91.95%   10.99%     2.61    6228
vr_4                           49.57%   80.22%  -20.41%    -6.23    5433
vr_16                          49.42%   88.54%  -21.27%    -6.11    5997
vr_8                           49.17%   83.66%  -20.94%    -6.15    5666
directional_change             48.85%   96.71%  -28.46%    -8.32    6550
l1_trend                       48.49%   91.95%  -19.51%    -5.42    6228
path_overreaction              47.94%   89.71%  -34.90%   -10.94    6076
```

The most accurate signal in this sample was `kalman_slope_z`. Treat this as an exploratory
result, not live-trading evidence: the sample is one week, and the strategy rules are deliberately
simple one-feature tests.

The graph pack shows:

- `accuracy_by_signal.png`: overall directional accuracy ranking.
- `accuracy_heatmap.png`: signal accuracy by commodity.
- `equity_curves.png`: pooled equity curves for the top-ranked signals.
- `accuracy_return_scatter.png`: directional accuracy versus return, colored by Sharpe.
- `best_signal_equity_by_symbol.png`: the best overall signal split by commodity.
- `best_strategy_by_commodity.png`: the winning signal for each commodity.
- `rolling_accuracy.png`: rolling hit-rate stability for the top-ranked signals.

## Longer January Graph Run

Command:

```bash
.venv/bin/python -m commodity_feature_backtest.cli \
  --start 2024-01-03 \
  --end 2024-02-01 \
  --bar-minutes 15 \
  --output-dir outputs_jan_2024_15m
```

Result:

```text
Most accurate overall: dfa_hurst accuracy=51.20% coverage=73.35% total_return=-7.91% sharpe=-0.45
```

This longer sample is deliberately useful because it disagrees with the one-week result:

- `dfa_hurst` was most accurate by hit rate, but lost money after costs.
- `directional_change` was below 50% hit rate, but had the strongest return in this sample.
- `kalman_slope_z` led the shorter 5-minute run, but did not lead the longer 15-minute run.

That is the main research lesson so far: rank signals by multiple dimensions and stability, not
only by one headline accuracy number.

## Kalman Slope-Z Research

Run the focused Kalman research pack:

```bash
cd commodity-market-research
.venv/bin/python -m commodity_feature_backtest.kalman_research \
  --start 2024-01-03 \
  --end 2024-02-01 \
  --bar-minutes 15 \
  --output-dir outputs_kalman_jan_2024_15m
```

Or, after installing the project:

```bash
kalman-slope-research --start 2024-01-03 --end 2024-02-01 --bar-minutes 15
```

The local-linear Kalman model treats observed log price as a noisy measurement of a hidden level
and hidden slope:

```text
state[t] = [level[t], slope[t]]
level[t] = level[t-1] + slope[t-1] + process noise
slope[t] = slope[t-1] + process noise
price[t] = level[t] + observation noise
```

The one-step forecast is:

```text
forecast_log_price[t+1] = level[t] + slope[t]
forecast_log_return[t+1] = slope[t]
```

`kalman_slope_z` is the slope divided by its posterior uncertainty:

```text
kalman_slope_z[t] = slope[t] / sqrt(slope_variance[t])
```

Interpretation:

- Positive z means the latent slope estimate is upward.
- Negative z means the latent slope estimate is downward.
- Larger absolute z means the slope is large relative to the filter's uncertainty.
- A threshold such as `abs(z) >= 1` filters out weak or noisy slope estimates.

The predictive hypothesis is not that the Kalman filter sees the future. It is that a hidden slope
estimated at candle `t` may persist into candles `t+1`, `t+2`, and beyond. The focused research
command tests exactly that by sweeping z-thresholds and forward horizons.

Generated Kalman outputs:

- `kalman_summary.txt`
- `kalman_signal_note.md`
- `kalman_metrics.csv`
- `kalman_buckets.csv`
- `kalman_threshold_horizon_accuracy.png`
- `kalman_threshold_horizon_edge.png`
- `kalman_z_bucket_forward_returns.png`
- `kalman_symbol_accuracy.png`
- `kalman_price_z_panels.png`

Latest focused result:

```text
Best accuracy: horizon=1 threshold=3 accuracy=50.33% coverage=25.55% mean_edge=-0.681 bps
Best mean signed edge: horizon=2 threshold=0 accuracy=49.80% coverage=98.93% mean_edge=0.506 bps
```

This is a useful caution: higher hit rate did not mean better signed return edge in the January
15-minute sample.

Primary references:

- Eric Benhamou, "Kalman filter demystified: from intuition to probabilistic graphical model to
  real case in financial markets": https://arxiv.org/abs/1811.11618
- Eric Benhamou, "Trend without hiccups: a Kalman filter approach":
  https://arxiv.org/abs/1808.03297
- Ahmed Bel Hadj Ayed, Gregoire Loeper, Frederic Abergel, "Forecasting trends with asset prices":
  https://arxiv.org/abs/1504.03934

## Horizon-Matched Feature Research

Run the horizon-matched UP/HOLD/DOWN classifier benchmark:

```bash
cd commodity-market-research
.venv/bin/python -m commodity_feature_backtest.horizon_research \
  --start 2024-01-03 \
  --end 2024-02-01 \
  --bar-minutes 15 \
  --output-dir outputs_horizon_jan_2024_15m
```

Or, after installing the project:

```bash
horizon-feature-research --start 2024-01-03 --end 2024-02-01 --bar-minutes 15
```

This command builds each feature set around the forecast horizon `H`. For every tested horizon it
uses windows approximately equal to:

```text
H / 2
H
2H
```

The model target is three-class:

```text
UP   = forward log return > adaptive no-trade threshold
HOLD = forward log return inside the threshold
DOWN = forward log return < negative threshold
```

The no-trade threshold is the maximum of a volatility-scaled threshold, an ATR-scaled threshold,
and the configured cost floor. This keeps the label definition tied to expected movement and
execution friction rather than fixed percentages.

Generated horizon outputs:

- `horizon_summary.txt`
- `horizon_model_metrics.csv`
- `horizon_class_balance.csv`
- `horizon_model_classification_accuracy.png`
- `horizon_model_signed_edge.png`
- `horizon_no_trade_class_balance.png`
- `horizon_trade_accuracy_coverage.png`
- `horizon_best_confusion.png`
- `horizon_best_edge_confusion.png`

Latest horizon run:

```text
Horizon-matched feature research: 2024-01-03T00:00:00+00:00 to 2024-02-01T00:00:00+00:00
Bar size: 15 minutes
Best classification accuracy: baseline_majority h=4 accuracy=41.09% coverage=100.00% edge=-1.315 bps
Best mean signed edge: svm_linear h=8 accuracy=37.29% coverage=93.11% edge=0.816 bps
```

Current interpretation:

- The adaptive threshold created a real HOLD class around 19-23% of observations.
- The majority-class baseline beat SVM on raw UP/HOLD/DOWN classification accuracy.
- The linear SVM at `H=8` had the best average signed edge despite lower raw classification
  accuracy.
- `kalman_z_rule` alone was weak in this three-class horizon test, which supports using
  `kalman_slope_z` as one feature inside a horizon-matched model rather than as a standalone
  trigger.

## Analogue, SSA, And DMD Forecast Research

Run the direct forecasting research pack:

```bash
cd commodity-market-research
.venv/bin/python -m commodity_feature_backtest.forecast_research \
  --spans 2025_q1:2025-01-02:2025-04-01,2026_ytd:2026-01-02:2026-08-01 \
  --symbols GOLD,SILVER,BRENT,CRUDE,NATGAS \
  --bar-minutes 15,60 \
  --horizons 1,4,8 \
  --history-bars 384,1536 \
  --max-origins-per-symbol 120 \
  --output-dir outputs_forecast_2025_2026
```

Or, after installing the project:

```bash
forecast-research \
  --spans 2025_q1:2025-01-02:2025-04-01,2026_ytd:2026-01-02:2026-08-01 \
  --bar-minutes 15,60 \
  --horizons 1,4,8 \
  --history-bars 384,1536
```

This command tests direct return forecasts from:

- Gaussian Nadaraya-Watson analogue forecasting
- SSA recurrent forecasting
- Hankel-DMD forecasting
- Kalman slope forecast baseline
- Recent-return persistence baseline
- Zero-return random-walk baseline

Generated forecast outputs:

- `forecast_summary.txt`
- `forecast_run_manifest.txt`
- `forecast_model_metrics.csv`
- `forecast_best_by_coverage_floor.csv`
- `forecast_best_by_symbol.csv`
- `forecast_best_edge_by_model.png`
- `forecast_best_accuracy_by_model.png`
- `forecast_best_rmse_by_model.png`
- `forecast_accuracy_edge_scatter.png`
- `forecast_edge_heatmap_by_timeframe.png`
- `forecast_edge_by_coverage_floor.png`
- `forecast_top_signed_edge_configs.png`

Latest forecast run:

```text
Analogue/SSA/DMD forecast research
Spans: 2025_q1=2025-01-02..2025-04-01, 2026_ytd=2026-01-02..2026-08-01
Bar sizes: 15m, 60m
Max origins per symbol/config: 120
Best signed edge: dmd_w12_r2 span=2025_q1 bar=15m h=8 history=1536 accuracy=66.67% coverage=1.50% edge=91.686bps rmse=56.959bps
Best directional accuracy: dmd_w12_r2 span=2026_ytd bar=60m h=8 history=1536 accuracy=100.00% coverage=0.17% edge=43.356bps rmse=178.834bps
Best return RMSE: random_walk span=2025_q1 bar=15m h=1 history=384 accuracy=nan% coverage=0.00% edge=nanbps rmse=19.758bps
```

Current interpretation:

- DMD produced the strongest signed-edge candidates, especially at longer horizons, but the
  largest winners had very low coverage.
- Nadaraya-Watson with 12 lags and bandwidth 2.0 was the most interesting analogue result in the
  first sweep, especially on 2026 hourly data.
- Random-walk still won short-horizon RMSE, which reinforces that price-error accuracy and
  tradable directional edge are different objectives.
- FCVAR is not included in this candle-only run because it needs paired spot/futures or curve
  instruments. Hilbert-phase forecasting is also left out of the default run until a defensible
  narrow-band component selection step is added.

### DMD Robustness Run

Run the focused DMD robustness test:

```bash
cd commodity-market-research
.venv/bin/python -m commodity_feature_backtest.forecast_research \
  --spans 2025_q1:2025-01-02:2025-04-01,2025_q2:2025-04-01:2025-07-01,2025_q3:2025-07-01:2025-10-01,2025_q4:2025-10-01:2026-01-01,2026_q1:2026-01-02:2026-04-01,2026_q2:2026-04-01:2026-07-01,2026_q3td:2026-07-01:2026-08-28 \
  --symbols GOLD,SILVER,BRENT,CRUDE,NATGAS \
  --bar-minutes 15,30,60 \
  --horizons 8 \
  --history-bars 384,768,1536,3072 \
  --models random_walk,persistence,kalman,dmd \
  --dmd-windows 8,12,16,24 \
  --dmd-ranks 2 \
  --max-origins-per-symbol 100 \
  --coverage-floors 0.01,0.05,0.10,0.20,0.40 \
  --output-dir outputs_dmd_robustness_2025_2026
```

Latest DMD robustness result:

```text
Spans: 2025_q1, 2025_q2, 2025_q3, 2025_q4, 2026_q1, 2026_q2, 2026_q3td
Bar sizes: 15m, 30m, 60m
Horizon: 8 bars
Best unrestricted signed edge: dmd_w24_r2 2026_q1 30m history=1536 accuracy=66.67% coverage=0.60% edge=610.686bps
Best signed edge at >=5% coverage: dmd_w24_r2 2026_q1 15m history=384 accuracy=64.29% coverage=5.60% edge=164.519bps
Best signed edge at >=10% coverage: persistence 2026_q1 60m history=384 accuracy=52.73% coverage=88.00% edge=17.851bps
```

Robustness interpretation:

- The earlier `dmd_w12_r2 15m h8 history=1536` result did not survive as a stable winner.
- DMD still produced the highest edge candidates, but most of the huge results were very sparse.
- Once coverage is required to be 10% or higher, the simple persistence baseline was strongest in
  this sweep.
- The most interesting DMD candidate after this pass is broader than the first winner:
  `15m h8`, rank `2`, short DMD windows, and shorter history such as `384` bars.

### Walk-Forward DMD Robustness Run

After running the DMD robustness command above, run the no-lookahead walk-forward selector:

```bash
cd commodity-market-research
.venv/bin/python -m commodity_feature_backtest.walk_forward_research \
  --metrics outputs_dmd_robustness_2025_2026/forecast_model_metrics.csv \
  --span-order 2025_q1,2025_q2,2025_q3,2025_q4,2026_q1,2026_q2,2026_q3td \
  --symbol ALL \
  --train-spans 2 \
  --min-train-trades 5 \
  --coverage-floors 0.01,0.05,0.10,0.20,0.40 \
  --output-dir outputs_dmd_walk_forward_2025_2026
```

Or, after installing the project:

```bash
walk-forward-research \
  --metrics outputs_dmd_robustness_2025_2026/forecast_model_metrics.csv \
  --span-order 2025_q1,2025_q2,2025_q3,2025_q4,2026_q1,2026_q2,2026_q3td
```

The selector uses only prior spans to choose the next test span's best configuration. With
`--train-spans 2`, the first forward test is `2025_q3`, selected from `2025_q1` and `2025_q2`.

Generated walk-forward outputs:

- `walk_forward_summary.txt`
- `walk_forward_manifest.txt`
- `walk_forward_results.csv`
- `walk_forward_selections.csv`
- `walk_forward_edge_by_floor.png`
- `walk_forward_edge_by_test_span.png`
- `walk_forward_selected_configs.png`

Latest walk-forward result:

```text
Walk-forward result by training coverage floor:
  floor tests  trades  coverage  accuracy       edge  total_edge
  1.0%     5      42    1.68%   35.71%  -134.841  -5663.330
  5.0%     5     931   37.24%   48.76%     4.240   3946.975
 10.0%     5    2108   84.32%   48.15%    -3.915  -8253.536
 20.0%     5    2108   84.32%   48.15%    -3.915  -8253.536
 40.0%     5    2108   84.32%   48.15%    -3.915  -8253.536
```

Walk-forward interpretation:

- The sparse 1% coverage selections failed badly out of sample.
- The 5% coverage floor was the only positive walk-forward edge in this run.
- `dmd_w24_r2 15m h8 history=384` was selected in three of the five 5% floor test spans.
- At 10% coverage and above, the selector mostly fell back to `persistence` and `kalman_slope`,
  but the combined forward edge was negative.
- This weakens the original `dmd_w12 15m h8` winner claim. The more defensible current finding is
  that DMD has interesting sparse edge pockets, with `dmd_w24_r2 15m h8 history=384` the best
  walk-forward candidate in this particular 2025-2026 sweep.

## Bayesian Ordinal Transition Forecast Research

Run the BOTF ordinal-pattern probability experiment:

```bash
cd commodity-market-research
.venv/bin/python -m commodity_feature_backtest.ordinal_research \
  --spans 2025_q1:2025-01-02:2025-04-01,2025_q2:2025-04-01:2025-07-01,2025_q3:2025-07-01:2025-10-01,2025_q4:2025-10-01:2026-01-01,2026_q1:2026-01-02:2026-04-01,2026_q2:2026-04-01:2026-07-01,2026_q3td:2026-07-01:2026-08-28 \
  --symbols GOLD,SILVER,BRENT,CRUDE,NATGAS \
  --bar-minutes 15,30,60 \
  --horizons 1 \
  --dimensions 3 \
  --depths 1,2 \
  --decays 0.99,0.995,0.999 \
  --probability-thresholds 0.55,0.60,0.65 \
  --entropy-max 0.75,0.85,1.0 \
  --min-effective-counts 10,30 \
  --confidence-thresholds 0.0,0.90,0.95 \
  --min-irreversibility 0.0 \
  --coverage-floors 0.01,0.05,0.10,0.20,0.40 \
  --train-spans 2 \
  --min-train-trades 5 \
  --cost-bps 0.5 \
  --output-dir outputs_ordinal_2025_2026
```

Or, after installing the project:

```bash
ordinal-research --bar-minutes 15,30,60 --horizons 1
```

The implementation uses rank-per-position ordinal states. For example, `100, 102, 101` becomes
`021`. The probability engine is causal:

```text
price -> ordinal state -> exponentially decayed state counts -> Beta posterior P(up)
      -> transition entropy -> time irreversibility -> BOTF edge
```

Generated BOTF outputs:

- `ordinal_summary.txt`
- `ordinal_run_manifest.txt`
- `ordinal_model_metrics.csv`
- `ordinal_best_by_coverage_floor.csv`
- `ordinal_walk_forward_results.csv`
- `ordinal_walk_forward_selections.csv`
- `ordinal_walk_forward_edge_by_floor.png`
- `ordinal_walk_forward_edge_by_test_span.png`
- `ordinal_walk_forward_selected_configs.png`
- `ordinal_best_edge_by_timeframe.png`
- `ordinal_best_edge_by_probability_threshold.png`
- `ordinal_accuracy_edge_scatter.png`

Latest BOTF walk-forward result:

```text
Walk-forward result by training coverage floor:
  floor tests  trades  coverage  accuracy       edge  total_edge
  1.0%     5     577    1.10%   49.22%     4.028   2324.191
  5.0%     5    1865    5.55%   50.51%     0.930   1734.885
 10.0%     5    5369   15.98%   51.85%     2.624  14088.374
 20.0%     5    8651   25.75%   50.95%     0.868   7505.774
 40.0%     5   15506   46.13%   50.89%     0.124   1926.958
```

BOTF interpretation:

- The best in-sample row had 100% accuracy but only 0.01% coverage, so it is a sparse artifact.
- The best walk-forward floor was 10% minimum training coverage.
- The 10% floor selected the same configuration in all five forward spans:
  `60m h1 d3 depth=2 decay=0.995 probability=0.60 entropy<=1.0 min_count=10 confidence>=0`.
- That configuration had positive forward edge in four of five test spans and a combined
  walk-forward edge of `2.624` bps per trade after the `0.5` bps cost assumption.
- The useful research result is not a headline 67-68% hit rate. It is that an adaptive ordinal
  probability state produced a small but persistent walk-forward edge on this cached 2025-2026
  commodity sweep.

## Locked 1H BOTF Signal Generator

Run the locked signal generator selected by the BOTF walk-forward sweep:

```bash
cd commodity-market-research
.venv/bin/python -m commodity_feature_backtest.botf_signal \
  --symbols GOLD,SILVER,BRENT,CRUDE,NATGAS \
  --start 2026-07-01 \
  --end 2026-08-28 \
  --output-dir outputs_botf_signal_1h_locked
```

Or, after installing the project:

```bash
botf-signal --start 2026-07-01 --end 2026-08-28
```

Locked config:

```text
60m h1 d3 s2 l0.995 p0.6 H1 n10 c0 I0
```

Timeframe interpretation:

- `60m` means 1-hour candles.
- `h1` means forecast the next 1-hour close-to-close direction.
- `d3` means ordinal dimension 3, not day 3.
- `s2` means two consecutive ordinal patterns, so the current state covers 4 hourly closes.
- `l0.995` gives a decay half-life of 138.3 hourly bars, or about 5.8 days.
- `1 / (1 - 0.995)` gives an effective memory scale near 200 hourly bars, or about 8.3 days.
- Use 60-90 calendar days of 1H candles as warmup. A 72-hour sample is enough to form states,
  but it is usually too short to build reliable state-specific posterior counts.

Generated locked-signal outputs:

- `botf_signal_summary.txt`
- `botf_signal_manifest.txt`
- `botf_signals.csv`
- `botf_signal_snapshot.png`

Latest locked 1H snapshot from cached Dukascopy data:

```text
symbol   signal latest                       close    P(up)    conf    effN       H       I      edge state
SILVER   HOLD   2026-08-27T23:00:00+00:00    69.12900    0.653   0.845     8.8   0.959   0.017   0.00022 201>120
CRUDE    HOLD   2026-08-27T23:00:00+00:00    83.47400    0.607   0.709     4.7   0.878   0.007   0.00018 201>120
NATGAS   HOLD   2026-08-27T23:00:00+00:00     2.89640    0.448   0.643    10.6   0.936   0.016  -0.00010 210>201
GOLD     HOLD   2026-08-27T23:00:00+00:00  4594.13500    0.547   0.601     5.4   0.967   0.017   0.00005 102>120
BRENT    HOLD   2026-08-27T20:00:00+00:00    88.54400    0.512   0.556    30.5   0.890   0.017   0.00005 210>210
```

At that snapshot all symbols are HOLD. Silver and crude are closest to LONG by probability, but
the locked rule blocks them because their effective state counts are below 10.

## Common Runs

Run only gold and silver:

```bash
commodity-feature-backtest --symbols GOLD,SILVER --start 2024-01-03 --end 2024-02-01
```

Run energy products only:

```bash
commodity-feature-backtest --symbols BRENT,CRUDE,NATGAS --start 2024-01-03 --end 2024-02-01
```

Use 15-minute candles:

```bash
commodity-feature-backtest --bar-minutes 15 --start 2024-01-03 --end 2024-02-01
```

Change the rolling feature window:

```bash
commodity-feature-backtest --window 144 --start 2024-01-03 --end 2024-02-01
```

Increase or remove the transaction-cost assumption:

```bash
commodity-feature-backtest --cost-bps 1.0 --start 2024-01-03 --end 2024-02-01
commodity-feature-backtest --cost-bps 0.0 --start 2024-01-03 --end 2024-02-01
```

## Validate

```bash
.venv/bin/python -m pytest -q
python3 -m ruff check .
python3 -m ruff format --check .
python3 -m compileall -q src tests
```

## Notes

- The backtest is causal: signal at candle `t` is scored against the next close-to-close return.
- Directional accuracy ignores bars where the signal is neutral.
- Equity curves include the configured cost per position change.
- The Dukascopy instrument names used by the downloader are listed near the top of
  `src/commodity_feature_backtest/dukascopy.py`.
