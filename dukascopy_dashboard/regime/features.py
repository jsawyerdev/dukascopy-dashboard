# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Assemble the numeric feature matrix the regime HMM is fit on."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import FEATURE_COLUMNS
from ..indicators import INDICATOR_COLUMNS

# Cyclical day-of-year encoding: lets the model discover a seasonal split
# (e.g. natgas winter vs summer) from accumulated history if one exists in the
# price data, instead of a hard-coded calendar rule. With only days of history
# this carries almost no information; it becomes informative as the persisted
# store accumulates a full year.
CALENDAR_COLUMNS = ["day_of_year_sin", "day_of_year_cos"]

# The rolling features (realised_vol: 20 bars, ATR: 14, Hurst: 100, ...) are
# smoothed by construction, so a genuine move takes several bars to shift
# them -- that lag is inherent to using a rolling window at all, and no
# amount of HMM tuning removes it. A couple of very short lags of the raw
# signed 1-bar return give the model direct, un-smoothed access to the most
# recent bars' direction, which can shift the model's read of "which state
# is this" a few bars sooner than waiting on the smoothed features alone.
# Kept to 2, not more: dimensionality is already tight against the ~900
# training bars available right now (see tuning.py's covariance-type
# sample-size guard), and short lags of a noisy 1-minute return carry
# diminishing signal past lag 2.
RETURN_LAG_COLUMNS = ["return_lag1", "return_lag2"]

MODEL_COLUMNS = (
    FEATURE_COLUMNS + INDICATOR_COLUMNS + CALENDAR_COLUMNS + RETURN_LAG_COLUMNS
)


def build_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return df's feature/indicator/calendar/lag columns, warm-up rows dropped."""
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        raise TypeError("regime feature matrix requires a DatetimeIndex")
    index = out.index
    day_of_year = index.dayofyear.to_numpy(dtype=float)
    year_length = np.where(index.is_leap_year, 366.0, 365.0)
    angle = 2 * np.pi * day_of_year / year_length
    out["day_of_year_sin"] = np.sin(angle)
    out["day_of_year_cos"] = np.cos(angle)
    out["return_lag1"] = out["return"].shift(1)
    out["return_lag2"] = out["return"].shift(2)
    return out[MODEL_COLUMNS].dropna()
