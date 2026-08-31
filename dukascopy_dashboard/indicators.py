# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Fisher Transform, Vortex, Mass Index, KST and rolling Hurst exponent.

Fisher/Vortex/Mass Index/KST are computed via pandas-ta-classic (a maintained
fork of the stalled pandas-ta) rather than reimplemented by hand. Hurst uses
nolds' rescaled-range estimator, applied over a rolling window since nolds has
no rolling primitive of its own.
"""

from __future__ import annotations

import logging

import nolds
import pandas as pd
import pandas_ta_classic as pta

from .config import FeatureWindows

logger = logging.getLogger(__name__)

INDICATOR_COLUMNS = [
    "fisher",
    "fisher_signal",
    "vortex_plus",
    "vortex_minus",
    "mass_index",
    "kst",
    "kst_signal",
    "hurst",
]


def _rolling_hurst(close: pd.Series, window: int) -> pd.Series:
    def safe_hurst(values: pd.Series) -> float:
        try:
            return float(nolds.hurst_rs(values.to_numpy()))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            return float("nan")

    return close.rolling(window).apply(safe_hurst, raw=False)


def compute(df: pd.DataFrame, windows: FeatureWindows) -> pd.DataFrame:
    """Return df joined with every column in INDICATOR_COLUMNS."""
    out = df.copy()
    high, low, close = df["high"], df["low"], df["close"]

    fisher = pta.fisher(
        high, low, length=windows.fisher_length, signal=windows.fisher_signal
    )
    out["fisher"] = fisher.iloc[:, 0]
    out["fisher_signal"] = fisher.iloc[:, 1]

    vortex = pta.vortex(high, low, close, length=windows.vortex_length)
    out["vortex_plus"] = vortex.iloc[:, 0]
    out["vortex_minus"] = vortex.iloc[:, 1]

    out["mass_index"] = pta.massi(
        high, low, fast=windows.massi_fast, slow=windows.massi_slow
    )

    roc1, roc2, roc3, roc4 = windows.kst_roc
    sma1, sma2, sma3, sma4 = windows.kst_sma
    kst = pta.kst(
        close,
        roc1=roc1,
        roc2=roc2,
        roc3=roc3,
        roc4=roc4,
        sma1=sma1,
        sma2=sma2,
        sma3=sma3,
        sma4=sma4,
        signal=windows.kst_signal,
    )
    out["kst"] = kst.iloc[:, 0]
    out["kst_signal"] = kst.iloc[:, 1]

    out["hurst"] = _rolling_hurst(close, windows.hurst_window)

    return out
