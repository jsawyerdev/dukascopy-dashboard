# Dukascopy Dashboard And Regime Detector

![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A standalone Python pipeline that turns free Dukascopy 1-minute OHLC data for
gold, silver, WTI crude oil and natural gas into: a persisted, incrementally
-updated price history; ~20 engineered technical features and indicators
overlaid on price; an unsupervised market-regime detector (direction,
persistence, and volatility, per instrument); and a JSON snapshot of all of
it, timestamped relative to the moment you ask.

## What it is

Three pieces, each runnable on its own or all together via `./run.sh`:

1. **Data + feature dashboard** (`dukascopy_dashboard.cli`) -- fetches only
   the gap since the last run (never a full re-download), persists to
   Parquet forever, computes bar-level features (return, range, body/wick
   shape, realised vol, ATR, Kaufman trend efficiency, autocorrelation, ...)
   and five classic technical indicators (Fisher Transform, Vortex, Mass
   Index, KST, rolling Hurst exponent), and renders one overlay PNG per
   instrument.
2. **Regime detector** (`dukascopy_dashboard.regime.cli`) -- fits a Gaussian
   HMM per instrument on the full feature set (regimes are temporally
   persistent, not i.i.d. clusters), with SMAC3 tuning the state count and
   covariance type against held-out likelihood. Each discovered state gets
   a human-readable label built from three independent, honestly-caveated
   axes -- direction (uptrend/downtrend/sideways), character
   (trending/choppy/mixed), and volatility (calm/normal/volatile) -- plus a
   calibrated novelty flag for bars that don't fit any known state, and a
   causal (not hindsight-smoothed) decode for measuring real detection
   latency. See the "Regime detector" section below for exactly what these
   numbers do and don't mean.
3. **JSON summary** (`dukascopy_dashboard.summary`) -- read-only wrapper that
   reports the latest price bar and regime state per instrument, each aged
   relative to now.

![Silver price and regime timeline](assets/example_regime_timeline.png)

Real output, not a mockup. Silver had a genuine overnight rally (65.7 -> 69+)
that the 2-state model -- fit on the calmer period before it -- had never
seen. Two things are both true and both correct at once: the state label
still says "calm" (it's the nearest known state to fall back to) *and*
nearly every bar in that stretch is flagged `novel_regime_candidate` (the
model is being honest that its nearest label doesn't actually fit well).
That's the intended behavior, not a bug -- a sustained run of novelty flags
like this is the actual signal that something the model wasn't trained on
is happening, which is a more useful and more honest answer than forcing a
confident-sounding new label onto ~1 day of data.

This is a personal data-engineering/exploration project, not investment
advice or a trading signal generator -- see "Known limitations" throughout
for what the numbers can and can't support given how little history is
accumulated so far.

## Setup

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e .
```

## Quick start: run everything

```bash
./run.sh
```

Runs, in order: (1) fetch/update all four instruments' persisted data,
backfilling any gap since the last run, and redraw the overlay plots; (2)
refit the regime detector and redraw the timeline plots; (3) print a JSON
snapshot of both (`output/summary.json`) -- see "JSON summary" below. Safe to
run repeatedly (by hand, cron, launchd, a loop) since every step is
incremental against the persisted store, never a full recompute from
scratch. Takes the four instruments and every default as-is; for anything
else (a subset of instruments, a different lookback, `--resample`, ...) call
the three commands below directly instead of `run.sh` -- their flag sets
differ enough that forwarding arguments through one script to all three
would silently break on several combinations.

## Run (the pieces individually)

```bash
.venv/bin/python -m dukascopy_dashboard.cli
```

Each run:

1. Loads `data/<instrument>.parquet` if it exists.
2. Fetches only the gap between the last persisted bar (minus a 5-minute
   overlap, to pick up any late-revised bars) and now.
3. Merges, de-duplicates, and atomically rewrites the Parquet file -- so
   history accumulates across runs and any missed window gets backfilled on
   the next run.
4. Computes features over the full persisted history (so rolling windows
   have proper warm-up context), slices to the requested lookback window,
   and writes `output/<instrument>.png`.

Options: `--instruments gold,silver,oil,natgas`, `--lookback-hours 24`,
`--data-dir data`, `--output-dir output`, `--window-vol 20`,
`--window-atr 14`, `--window-autocorr 30`, `--autocorr-lag 1`, `--show`,
`--verbose`.

## Features (per 1-minute bar)

| Feature | Formula |
|---|---|
| return | `log(Ct / Ct-1)` |
| range | `log(H / L)` |
| body | `\|C - O\|` |
| body_range_ratio | `\|C-O\| / (H-L)` |
| upper_wick | `H - max(O,C)` |
| lower_wick | `min(O,C) - L` |
| gap | `O_t - C_t-1` |
| realised_vol | rolling std(return), window `--window-vol` |
| atr_normalized | SMA(True Range, `--window-atr`) / C -- simple ATR, not Wilder-smoothed |
| trend_efficiency | `\|C_t - C_t-n\| / sum(\|dC\|)` (Kaufman efficiency ratio), window `--window-vol` |
| vol_of_vol | rolling std of realised_vol, window `--window-vol` |
| autocorrelation | rolling corr(r_t, r_t-k), window `--window-autocorr`, lag `--autocorr-lag` |

Bars with non-positive OHLC are dropped before computing (return/range are
log ratios). `body_range_ratio` on a flat bar (H==L) is NaN, not inf.

## Indicators

Added on top of the bar-level features via `pandas-ta-classic` (Fisher, Vortex,
Mass Index, KST) and `nolds.hurst_rs` applied on a rolling window (Hurst):
`fisher`, `fisher_signal`, `vortex_plus`, `vortex_minus`, `mass_index`, `kst`,
`kst_signal`, `hurst`. Their classic periods (designed for daily bars) are
reused as bar-count windows on 1-minute data -- an explicit simplification,
see `FeatureWindows` in `config.py`. They're included in the same overlay plot
as the other features.

## Regime detector

```bash
.venv/bin/python -m dukascopy_dashboard.regime.cli --instruments gold
```

Reads whatever history is already in `data/<instrument>.parquet` (run the main
CLI first/regularly to accumulate it), fits a Gaussian HMM per instrument, and
writes `output/<instrument>_regimes.csv` (one row per bar: discovered state
and label, plus a *filtered* (causal) state/label pair, novelty score, and
train/holdout split) and `output/<instrument>_regime_timeline.png`.

Design, in one paragraph: regimes are treated as temporally persistent latent
states (an HMM's transition matrix captures that), not i.i.d. clusters, so a
Gaussian HMM is fit on the standardized feature+indicator+lag matrix plus a
cyclical day-of-year encoding. SMAC3 (`automl/SMAC3`) tunes the state count
(2-6) and covariance type against out-of-sample average log-likelihood on a
*chronological* train/holdout split (a random split would leak a persistent
regime's later bars into training). The trial budget always equals the exact
size of the (state count x covariance type) grid -- small enough to fully
enumerate, so every combination is guaranteed evaluated rather than left to
chance; there's no `--n-trials` knob because there's nothing meaningful left
for it to control. Two guards keep the search from picking something
statistically unsupportable: a minimum per-state occupancy floor, and a
minimum-samples-per-feature-dimension floor scaled to whichever covariance
type is being considered (a full covariance matrix needs far more samples per
state than a diagonal one to avoid a near-singular fit that can report
spuriously high likelihood on a handful of collinear points without
generalizing at all -- confirmed on this project's own data, not theoretical).
EM only finds a local optimum, and a single restart was observed to pick a
different winning config between otherwise-identical runs on this project's
own data, so every fit does 5 restarts and keeps the best.

States are unordered; `regime/labels.py` names each one post-hoc from its own
feature statistics along three independent axes -- **direction**
(uptrend/downtrend/sideways, from mean return vs. its own standard error),
**character** (trending/choppy/mixed, from the Hurst exponent cross-checked
against Kaufman trend efficiency), and **volatility** (calm/normal/volatile
tercile) -- plus a calendar-derived winter/summer tag for natgas and a
heuristic risk-off-vs-normal tag for gold. *These are naming heuristics, not
formal hypothesis tests* -- see the warning at the top of `labels.py` for why
(state selection and the labeling test use the same data, and returns within
a state are autocorrelated by construction).

**Detecting moves early, and the smoothed/filtered distinction.**
`model.predict()`'s usual Viterbi decode is *smoothed*: it picks the most
likely state sequence using the whole series, so a bar's assigned state can
be influenced by bars that come after it. That's fine for a historical chart
but tells you nothing about how fast a live system would actually catch a
transition, since hindsight is always clean. `regime/model.py` also computes
a *filtered* (causal, forward-pass-only) decode using only observations up to
and including each bar -- what a live system genuinely sees -- and the CLI
logs the median number of bars between a smoothed transition and the filtered
decode agreeing with it (`filtered_state`/`filtered_label` columns in the
CSV). Two short lags (`return_lag1`, `return_lag2`) are included in the
feature matrix specifically to give the model unsmoothed, immediate access to
the last couple of bars' direction, on top of the rolling features that are
smoothed by construction and can't react as fast.

**Does it find genuinely unseen regimes?** Per-bar novelty is a calibrated
signal, not a guess: the model is fit on the training split only, and each
row's negative log-density under its assigned state's Gaussian is compared
against the 99th-percentile of that same density on the *training* data. A
row exceeding that bound -- most informatively, one in the holdout split,
which the model never saw -- is flagged `novel_regime_candidate=True`. The
CLI logs what fraction of holdout bars get flagged this way per run; that
number is the honest, current-data answer to the question, not a claim about
what the model would do with more history.

**Known issue, not swept under the rug**: natgas's holdout state assignment
has been observed to flip on nearly every consecutive bar (264 transitions in
271 holdout bars in one run) -- that contradicts the entire premise of a
persistent-regime model and means at least one of its states isn't well
separated for that period. The likely cause is 1-minute bid-bounce
microstructure noise dominating the genuine regime signal for a less liquid
instrument; `--resample 15min` (below) exists specifically to address this,
but doesn't yet have enough accumulated history to produce output at all.

**Practical limitation, stated plainly**: the Parquet store currently holds
about a day of history, and a regime fit requires at least
`5 x number_of_features` usable bars post-warm-up (currently ~120) or it's
skipped with a warning -- below that, no covariance type can be estimated
reliably regardless of tuning. The store is never truncated, so history --
and regime quality -- grows every time the main CLI runs. Some labels are
structurally unreachable until there's enough of it: natgas winter/summer
needs a full year of data to mean anything (right now every state's calendar
mean lands on "summer" because that's the only season on record); gold
risk-off vs. normal is a same-caveat-as-above OHLC-only proxy for a concept
that properly needs cross-asset data this pipeline doesn't fetch.

`--resample 15min` (or any pandas offset alias) resamples persisted 1-minute
OHLC to a coarser bar before fitting -- collection always stays at 1-minute
resolution (`storage.resample_ohlc` never touches what's persisted), only the
regime model's input does. Raises signal-to-noise per bar at the cost of
fewer total bars; with the ~1 day of history currently accumulated, 15-minute
resampling yields ~94 bars, and the 100-bar rolling Hurst warm-up alone
consumes more than that -- it produces zero usable rows right now. Needs a
few more days of accumulated 1-minute history (via the main CLI) before it
has enough bars to fit anything; not a default yet for that reason.

## JSON summary

```bash
.venv/bin/python -m dukascopy_dashboard.summary --write output/summary.json
```

Read-only wrapper -- fetches nothing, fits nothing. Reads whatever the main
CLI and the regime CLI have already written to `data/` and `output/`, and
prints one JSON object with a block per instrument:

```json
{
  "generated_at": "2026-08-20T21:32:54+00:00",
  "instruments": {
    "gold": {
      "price": {
        "bar_timestamp": "2026-08-20T20:59:00+00:00",
        "age_seconds": 1993.7,
        "age_human": "33m 13s ago",
        "open": 4518.9, "high": 4519.0, "low": 4514.0, "close": 4514.0, "volume": 0.004
      },
      "regime": {
        "bar_timestamp": "2026-08-20T20:59:00+00:00",
        "age_human": "33m 13s ago",
        "label": "gold_sideways_mixed_calm",
        "filtered_label": "gold_sideways_mixed_calm",
        "novel_regime_candidate": false,
        "emission_neg_log_density": 12.3,
        "split": "holdout",
        "model": {
          "n_states": 2, "covariance_type": "tied",
          "holdout_novel_candidate_fraction": 0.132,
          "median_detection_latency_bars": 1.0
        }
      },
      "artifacts": {
        "overlay_png": "output/gold.png",
        "regime_timeline_png": "output/gold_regime_timeline.png",
        "regimes_csv": "output/gold_regimes.csv"
      }
    }
  }
}
```

Every timestamp is reported alongside its age relative to the moment
`summary.py` runs, not the moment the data was fetched -- given the
Dukascopy free-feed lag (see below), a 20-40 minute age on the latest bar is
normal, not a bug. `regime.model.n_states`/`covariance_type` come from
`output/<instrument>_regime_meta.json`, a small sidecar the regime CLI writes
alongside each `_regimes.csv` specifically so this doesn't have to re-derive
them. If a regime fit was skipped (not enough history yet, see above),
`"regime"` is `null` for that instrument rather than missing or fabricated.

`novel_regime_candidate: true` means that bar's features fit its assigned
state's distribution worse than 99% of the data the model was trained on --
a calibrated outlier flag, not a price-direction signal. See the regime
detector section above for what `label`/`filtered_label`/detection latency
mean.

## Known limitations

- Dukascopy's free historical candle feed lags real time by roughly an hour
  (the library's own static `fetch()` warns of this) -- "latest 24h" means
  latest 24h of *available* data, not wall-clock-current.
- Weekend/session closures show up as real gaps in the data, not missing
  data to backfill.
- The single-axis overlay (all 20 features + price, robust-z-scored) is
  dense by design, per the requirement to see everything on one plot; a
  faceted (price / candle-shape / volatility / dependence) layout would read
  more cleanly if that's ever preferred instead.

## License

MIT -- see [LICENSE](LICENSE).
