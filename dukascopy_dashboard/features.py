# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Bar-level and rolling features computed from OHLC candles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FeatureWindows

FEATURE_COLUMNS = [
    "return",
    "range",
    "body",
    "body_range_ratio",
    "upper_wick",
    "lower_wick",
    "gap",
    "realised_vol",
    "atr_normalized",
    "trend_efficiency",
    "vol_of_vol",
    "autocorrelation",
]


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def _rolling_autocorr(returns: pd.Series, window: int, lag: int) -> pd.Series:
    shifted = returns.shift(lag)
    return returns.rolling(window).corr(shifted)


def _trend_efficiency(close: pd.Series, window: int) -> pd.Series:
    net_change = (close - close.shift(window)).abs()
    path_length = close.diff().abs().rolling(window).sum()
    return net_change / path_length


def compute(df: pd.DataFrame, windows: FeatureWindows) -> pd.DataFrame:
    """Return df's OHLC columns joined with every feature in FEATURE_COLUMNS.

    Rows with non-positive open/high/low/close are dropped before computing:
    return and range are log ratios and are undefined for zero/negative prices.
    """
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    o, h, low, c = df["open"], df["high"], df["low"], df["close"]
    prev_close = c.shift(1)

    out = df.copy()
    out["return"] = np.log(c / prev_close)
    out["range"] = np.log(h / low)
    out["body"] = (c - o).abs()
    # 0/0 (a flat bar, H==L==O==C) is a true NaN; only a non-zero body over a
    # zero range is a data anomaly, also normalized to NaN rather than +-inf.
    out["body_range_ratio"] = (out["body"] / (h - low)).replace(
        [np.inf, -np.inf], np.nan
    )
    out["upper_wick"] = h - pd.concat([o, c], axis=1).max(axis=1)
    out["lower_wick"] = pd.concat([o, c], axis=1).min(axis=1) - low
    out["gap"] = o - prev_close
    out["realised_vol"] = out["return"].rolling(windows.volatility).std()

    # Simple (SMA-based) ATR, not Wilder-smoothed.
    atr = _true_range(df).rolling(windows.atr).mean()
    out["atr_normalized"] = atr / c

    out["trend_efficiency"] = _trend_efficiency(c, windows.trend_efficiency)
    out["vol_of_vol"] = out["realised_vol"].rolling(windows.vol_of_vol).std()
    out["autocorrelation"] = _rolling_autocorr(
        out["return"], windows.autocorr, windows.autocorr_lag
    )

    return out
