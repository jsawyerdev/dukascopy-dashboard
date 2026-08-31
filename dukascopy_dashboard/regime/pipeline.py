# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""End-to-end regime detection for one instrument: tune, fit, label, score novelty."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .. import storage
from ..config import FeatureWindows
from ..features import compute as compute_features
from ..indicators import compute as compute_indicators
from . import labels, plotting, tuning
from .features import build_matrix
from .model import chronological_split, fit_final
from .tuning import MIN_SAMPLES_PER_DIM

logger = logging.getLogger(__name__)

MAX_LATENCY_SEARCH_BARS = 50
# 1-minute bars are mostly bid-bounce microstructure noise for a slower
# concept like "market regime" -- confirmed on this project's own natgas
# fit, whose holdout state assignment flickered on ~97% of consecutive
# bars, contradicting the entire premise of a persistent-regime model.
# Resampling to a coarser bar before fitting (collection itself stays at
# 1-minute resolution, see storage.resample_ohlc) raises the
# signal-to-noise ratio per bar at the cost of fewer total bars -- verified
# to cost too many, right now: with ~1 day of accumulated history, 15-min
# resampling yields ~94 bars, and the 100-bar rolling Hurst warm-up alone
# consumes more than that, leaving zero usable rows. Defaulting to None
# (no resample) so the pipeline keeps producing output today; pass
# --resample 15min once the persisted store holds a few days of history.
DEFAULT_RESAMPLE_RULE = None


def _detection_latency_bars(
    smoothed_states: np.ndarray, filtered_states: np.ndarray
) -> float:
    """Median number of bars between a (hindsight-smoothed) regime transition
    and the first bar at which the causal/filtered decode -- which only sees
    data up to that bar, like a live system would -- agrees with it. This is
    the actual "how fast do we catch a move" number; it is not measurable
    from the smoothed decode alone, since the smoothed decode is clean by
    construction (it already knows what happens next)."""
    transition_indices = np.flatnonzero(np.diff(smoothed_states) != 0) + 1
    lags = []
    for idx in transition_indices:
        target_state = smoothed_states[idx]
        window = filtered_states[idx : idx + MAX_LATENCY_SEARCH_BARS]
        match = np.flatnonzero(window == target_state)
        if len(match):
            lags.append(match[0])
    return float(np.median(lags)) if lags else float("nan")


def load_feature_matrix(
    data_dir: Path,
    instrument: str,
    windows: FeatureWindows,
    resample_rule: str | None = DEFAULT_RESAMPLE_RULE,
) -> tuple[pd.DataFrame, pd.Series]:
    history = storage.load(data_dir, instrument)
    if resample_rule:
        history = storage.resample_ohlc(history, resample_rule)
    featured = compute_features(history, windows)
    featured = compute_indicators(featured, windows)
    matrix = build_matrix(featured)
    return matrix, featured.loc[matrix.index, "close"]


def run(
    instrument: str,
    data_dir: Path,
    output_dir: Path,
    windows: FeatureWindows,
    seed: int = 0,
    train_frac: float = 0.7,
    min_states: int = 2,
    max_states: int = 6,
    resample_rule: str | None = DEFAULT_RESAMPLE_RULE,
) -> pd.DataFrame | None:
    matrix, close = load_feature_matrix(data_dir, instrument, windows, resample_rule)
    # Even the cheapest ("diag") covariance needs several times as many
    # bars as feature dimensions to mean anything (see tuning.py's
    # per-covariance-type sample-size guard) -- below that, no amount of
    # SMAC3 tuning produces a trustworthy fit, so don't attempt one.
    min_bars = MIN_SAMPLES_PER_DIM * matrix.shape[1]
    if len(matrix) < min_bars:
        logger.warning(
            "%s: only %d usable bars after warm-up/resampling (need >=%d for %d features); "
            "skipping regime fit -- let the persisted store accumulate more history first",
            instrument,
            len(matrix),
            min_bars,
            matrix.shape[1],
        )
        return None

    X = matrix.to_numpy()
    best = tuning.search(
        X,
        instrument,
        seed=seed,
        train_frac=train_frac,
        min_states=min_states,
        max_states=max_states,
    )
    n_states, covariance_type = best["n_states"], best["covariance_type"]

    regime_model = fit_final(
        X, n_states, covariance_type, seed=seed, train_frac=train_frac
    )
    smoothed_states, filtered_states, nld, is_novel = regime_model.predict(X)

    X_train, _ = chronological_split(X, train_frac)
    train_matrix = matrix.iloc[: len(X_train)]
    train_states = smoothed_states[: len(X_train)]
    stats = labels.state_stats(train_matrix, train_states, n_states)
    state_labels = labels.label_states(instrument, stats)

    result = pd.DataFrame(
        {
            "state": smoothed_states,
            "label": [state_labels[s] for s in smoothed_states],
            "filtered_state": filtered_states,
            "filtered_label": [state_labels[s] for s in filtered_states],
            "emission_neg_log_density": nld,
            "novel_regime_candidate": is_novel,
            "split": ["train"] * len(X_train) + ["holdout"] * (len(X) - len(X_train)),
        },
        index=matrix.index,
    )
    detection_latency_bars = _detection_latency_bars(smoothed_states, filtered_states)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{instrument}_regimes.csv"
    result.to_csv(out_path)

    holdout_novel = result.loc[result["split"] == "holdout", "novel_regime_candidate"]
    meta = {
        "instrument": instrument,
        "fitted_at": datetime.now(UTC).isoformat(),
        "n_states": n_states,
        "covariance_type": covariance_type,
        "resample_rule": resample_rule,
        "n_bars_fitted": len(matrix),
        "holdout_novel_candidate_fraction": (
            float(holdout_novel.mean()) if len(holdout_novel) else None
        ),
        "median_detection_latency_bars": (
            detection_latency_bars if not np.isnan(detection_latency_bars) else None
        ),
    }
    meta_path = output_dir / f"{instrument}_regime_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    logger.info(
        "%s: n_states=%d covariance_type=%s | labels=%s | "
        "holdout novel-candidate bars: %d/%d (%.1f%%) "
        "| median detection latency: %.1f bars",
        instrument,
        n_states,
        covariance_type,
        dict(result["label"].value_counts()),
        int(holdout_novel.sum()),
        len(holdout_novel),
        100 * holdout_novel.mean() if len(holdout_novel) else 0.0,
        detection_latency_bars,
    )
    logger.info("%s: wrote %s", instrument, out_path)

    plotting.plot_regime_timeline(instrument, close, result, output_dir)

    return result
