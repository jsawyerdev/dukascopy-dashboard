# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Incremental Dukascopy fetch: pull only the gap between persisted data and now."""

from __future__ import annotations

import logging
from datetime import UTC
from pathlib import Path

import dukascopy_python
import pandas as pd

from . import storage
from .config import INTERVAL, OFFER_SIDE

logger = logging.getLogger(__name__)


def update_instrument(
    data_dir: Path,
    label: str,
    instrument: str,
    lookback_hours: int,
) -> pd.DataFrame:
    """Fetch missing candles since the last persisted bar, merge, persist, return full history."""
    existing = storage.load(data_dir, label)
    now = pd.Timestamp.now(tz=UTC).floor("min")
    lookback_start = now - pd.Timedelta(hours=lookback_hours)

    # Re-fetch a few bars before the last persisted one: Dukascopy can revise the
    # most recent bars after they first appear, so a hard cutoff would freeze in
    # a stale/partial value for them.
    overlap = pd.Timedelta(minutes=5)
    fetch_start = (
        existing.index.max() - overlap if not existing.empty else lookback_start
    )

    if fetch_start >= now:
        logger.info("%s: already up to date (last bar %s)", label, existing.index.max())
        return existing

    logger.info("%s: fetching %s -> %s", label, fetch_start, now)
    fresh = dukascopy_python.fetch(
        instrument,
        INTERVAL,
        OFFER_SIDE,
        fetch_start.to_pydatetime(),
        now.to_pydatetime(),
    )
    fresh.index = pd.to_datetime(fresh.index, utc=True)
    fresh = fresh[["open", "high", "low", "close", "volume"]]

    combined = storage.merge(existing, fresh)
    storage.save(data_dir, label, combined)
    return combined


def latest_window(df: pd.DataFrame, lookback_hours: int) -> pd.DataFrame:
    """Slice persisted history down to the most recent lookback_hours for plotting."""
    if df.empty:
        return df
    cutoff = pd.Timestamp.now(tz=UTC) - pd.Timedelta(hours=lookback_hours)
    return df[df.index >= cutoff]
