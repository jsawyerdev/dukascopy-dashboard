"""Market data acquisition via Dukascopy: daily history and intraday session brackets.

Wraps ``dukascopy_python`` with a small on-disk cache (pickle, TTL-based) so
repeated runs during development don't re-fetch, and normalizes the two
shapes the rest of the pipeline needs: a multi-year daily OHLCV history for
price/regression analysis, and one session's worth of intraday bars for the
TPO profile.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import dukascopy_python
import pandas as pd

from .config import INSTRUMENTS

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"
_DAILY_TTL_SECONDS = 12 * 60 * 60
_INTRADAY_TTL_SECONDS = 60 * 60
_OFFER_SIDE = dukascopy_python.OFFER_SIDE_BID


def _resolve_instrument(label: str) -> str:
    try:
        return INSTRUMENTS[label]
    except KeyError:
        raise ValueError(
            f"unknown instrument label {label!r}; choose from {sorted(INSTRUMENTS)}"
        ) from None


def _cache_path(label: str, interval: str, lookback_days: int) -> Path:
    return _CACHE_DIR / f"{label}_{interval}_{lookback_days}d.pkl"


def _read_cache(path: Path, ttl_seconds: int) -> pd.DataFrame | None:
    if not path.exists():
        return None
    age = time.time() - path.stat().st_mtime
    if age > ttl_seconds:
        return None
    logger.debug("cache hit: %s (age=%.0fs)", path.name, age)
    loaded = pd.read_pickle(path)
    if not isinstance(loaded, pd.DataFrame):
        raise TypeError(
            f"expected a DataFrame in cache file {path}, got {type(loaded)}"
        )
    return loaded


def _write_cache(path: Path, frame: pd.DataFrame) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(path)


def _fetch(
    label: str,
    *,
    interval: str,
    lookback_days: int,
    ttl_seconds: int,
    force_refresh: bool = False,
) -> pd.DataFrame:
    path = _cache_path(label, interval, lookback_days)
    cached = None if force_refresh else _read_cache(path, ttl_seconds)
    if cached is not None:
        return cached

    instrument = _resolve_instrument(label)
    end = datetime.now(UTC)
    start = end - timedelta(days=lookback_days)
    logger.info(
        "fetching history: label=%s interval=%s lookback_days=%d",
        label,
        interval,
        lookback_days,
    )
    frame: pd.DataFrame = dukascopy_python.fetch(
        instrument, interval, _OFFER_SIDE, start, end
    )
    if frame.empty:
        raise RuntimeError(
            f"no data returned for label={label!r} interval={interval!r}"
        )

    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.rename(columns=str.capitalize)[
        ["Open", "High", "Low", "Close", "Volume"]
    ]

    incomplete = frame[["Open", "High", "Low", "Close"]].isna().any(axis=1)
    if incomplete.any():
        logger.warning(
            "dropping %d bar(s) with missing OHLC for label=%s: %s",
            int(incomplete.sum()),
            label,
            list(frame.index[incomplete]),
        )
        frame = frame.loc[~incomplete]
    if frame.empty:
        raise RuntimeError(f"all bars had missing OHLC for label={label!r}")

    _write_cache(path, frame)
    return frame


def _drop_in_progress_day(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop the final daily bar if it is today's still-forming UTC day."""
    if frame.empty:
        return frame
    today = datetime.now(UTC).date()
    if frame.index[-1].date() == today:
        logger.info("dropping in-progress daily bar for %s", frame.index[-1].date())
        return frame.iloc[:-1]
    return frame


def fetch_daily_history(
    label: str, *, lookback_days: int = 730, force_refresh: bool = False
) -> pd.DataFrame:
    """Daily OHLCV history for price-action and regression analysis."""
    frame = _fetch(
        label,
        interval=dukascopy_python.INTERVAL_DAY_1,
        lookback_days=lookback_days,
        ttl_seconds=_DAILY_TTL_SECONDS,
        force_refresh=force_refresh,
    )
    return _drop_in_progress_day(frame)


def fetch_intraday_history(
    label: str,
    *,
    lookback_days: int = 5,
    interval: str = dukascopy_python.INTERVAL_MIN_30,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Recent intraday OHLCV bars for TPO bracket construction."""
    return _fetch(
        label,
        interval=interval,
        lookback_days=lookback_days,
        ttl_seconds=_INTRADAY_TTL_SECONDS,
        force_refresh=force_refresh,
    )


def split_into_sessions(
    intraday: pd.DataFrame, *, max_sessions: int | None = None
) -> list[tuple[str, pd.DataFrame]]:
    """Split intraday bars into complete per-session bar groups, oldest first.

    Commodities trade close to 24h/day, so a "session" here is one UTC
    calendar date. The still-open current UTC day is always excluded, so
    every returned session is complete. ``max_sessions`` keeps only the most
    recent ones when given.
    """
    if intraday.empty:
        raise ValueError("intraday frame is empty")

    index = pd.DatetimeIndex(intraday.index)
    session_dates = pd.Index(index.date)
    unique_dates = sorted(session_dates.unique())
    if not unique_dates:
        raise ValueError("intraday frame has no session dates")

    now = pd.Timestamp.now(tz=index.tz)
    complete_dates = [d for d in unique_dates if d != now.date()]
    if not complete_dates:
        raise ValueError("no complete session available in intraday frame")
    if max_sessions is not None:
        complete_dates = complete_dates[-max_sessions:]

    return [(str(d), intraday.loc[session_dates == d]) for d in complete_dates]


def select_last_complete_session(intraday: pd.DataFrame) -> pd.DataFrame:
    """Return the bars for the most recent *complete* trading session."""
    date, session = split_into_sessions(intraday, max_sessions=1)[0]
    logger.info("selected TPO session %s (%d brackets)", date, len(session))
    return session


def align_close_prices(security: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    """Inner-join daily closes on shared trading dates for return regression."""
    merged = pd.DataFrame(
        {"security_close": security["Close"], "benchmark_close": benchmark["Close"]}
    ).dropna()
    if len(merged) < 3:
        raise ValueError(
            "fewer than 3 overlapping trading dates between security and benchmark"
        )
    return merged
