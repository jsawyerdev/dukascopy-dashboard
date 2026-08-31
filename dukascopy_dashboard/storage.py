# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Per-instrument Parquet persistence for OHLC candles."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

OHLC_COLUMNS = ["open", "high", "low", "close", "volume"]


def parquet_path(data_dir: Path, label: str) -> Path:
    return data_dir / f"{label}.parquet"


def load(data_dir: Path, label: str) -> pd.DataFrame:
    """Return persisted OHLC candles for label, or an empty frame if none exist."""
    path = parquet_path(data_dir, label)
    if not path.exists():
        return pd.DataFrame(columns=OHLC_COLUMNS).astype(float)
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def save(data_dir: Path, label: str, df: pd.DataFrame) -> None:
    """Persist OHLC candles for label, sorted and de-duplicated by timestamp.

    Writes to a temp file and atomically replaces the target so a crash or
    concurrent run mid-write never leaves a truncated Parquet file behind.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    out = df[~df.index.duplicated(keep="last")].sort_index()
    target = parquet_path(data_dir, label)
    fd, tmp_name = tempfile.mkstemp(dir=data_dir, suffix=".parquet.tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        out.to_parquet(tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    logger.info("saved %d bars for %s to %s", len(out), label, target)


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Downsample 1-minute OHLC candles to a coarser bar (e.g. "15min").

    Collection stays at 1-minute resolution always -- that data can be
    resampled to any coarser bar on demand, but never recovered once
    collected coarse. This is for callers (the regime detector) that want a
    higher signal-to-noise ratio per bar than 1-minute microstructure gives,
    at the cost of fewer bars overall; it does not touch what's persisted.
    """
    if df.empty:
        return df
    return (
        df.resample(rule)
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
    )


def merge(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Combine existing and freshly fetched candles, de-duplicating on timestamp."""
    if existing.empty:
        combined = new
    elif new.empty:
        combined = existing
    else:
        combined = pd.concat([existing, new])
    return combined[~combined.index.duplicated(keep="last")].sort_index()
