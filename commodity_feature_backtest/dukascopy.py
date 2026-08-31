from __future__ import annotations

import csv
import json
import logging
import re
import string
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from random import Random
from typing import Final

import numpy as np
import requests
from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)

DUKASCOPY_URL: Final = "https://freeserv.dukascopy.com/2.0/index.php"
OFFER_SIDE_BID: Final = "B"
DEFAULT_INTERVAL: Final = "5MIN"

INSTRUMENTS: Final[dict[str, str]] = {
    "GOLD": "XAU/USD",
    "SILVER": "XAG/USD",
    "BRENT": "E_Brent",
    "CRUDE": "E_Light",
    "NATGAS": "GAS.CMD/USD",
}

INTERVAL_MS: Final[dict[str, int]] = {
    "1MIN": 60_000,
    "5MIN": 5 * 60_000,
    "15MIN": 15 * 60_000,
    "30MIN": 30 * 60_000,
    "1HOUR": 60 * 60_000,
    "4HOUR": 4 * 60 * 60_000,
    "1DAY": 24 * 60 * 60_000,
}


@dataclass(frozen=True)
class CandleData:
    symbol: str
    instrument: str
    timestamp_ms: NDArray[np.int64]
    open: NDArray[np.float64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]
    volume: NDArray[np.float64]

    @property
    def size(self) -> int:
        return int(self.close.size)


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def resolve_instrument(symbol_or_instrument: str) -> tuple[str, str]:
    key = symbol_or_instrument.strip().upper()
    if key in INSTRUMENTS:
        return key, INSTRUMENTS[key]
    if not symbol_or_instrument.strip():
        raise ValueError("symbol must not be empty")
    symbol = re.sub(r"[^A-Za-z0-9]+", "_", symbol_or_instrument).strip("_").upper()
    return symbol, symbol_or_instrument.strip()


def load_or_fetch_candles(
    symbol_or_instrument: str,
    *,
    start: datetime,
    end: datetime,
    cache_dir: Path,
    interval: str = DEFAULT_INTERVAL,
    offer_side: str = OFFER_SIDE_BID,
    limit: int = 30_000,
    timeout: float = 20.0,
) -> CandleData:
    symbol, instrument = resolve_instrument(symbol_or_instrument)
    cache_path = candle_cache_path(cache_dir, symbol, interval, start, end)
    if cache_path.exists():
        LOGGER.info("loading cached candles for %s from %s", symbol, cache_path)
        candles = read_candles_csv(cache_path, symbol=symbol, instrument=instrument)
        if candles_cover_request(candles, start=start, end=end, interval=interval):
            return candles
        LOGGER.warning(
            "cached candles for %s do not cover requested range; refetching", symbol
        )

    candles = fetch_candles(
        symbol,
        instrument,
        start=start,
        end=end,
        interval=interval,
        offer_side=offer_side,
        limit=limit,
        timeout=timeout,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    write_candles_csv(cache_path, candles)
    return candles


def fetch_candles(
    symbol: str,
    instrument: str,
    *,
    start: datetime,
    end: datetime,
    interval: str = DEFAULT_INTERVAL,
    offer_side: str = OFFER_SIDE_BID,
    limit: int = 30_000,
    timeout: float = 20.0,
) -> CandleData:
    if interval not in INTERVAL_MS:
        raise ValueError(f"unsupported interval: {interval}")
    start_utc = start.astimezone(UTC)
    end_utc = end.astimezone(UTC)
    if end_utc <= start_utc:
        raise ValueError("end must be after start")

    start_ms = int(start_utc.timestamp() * 1000)
    end_ms = int(end_utc.timestamp() * 1000)
    interval_ms = INTERVAL_MS[interval]
    cursor = start_ms
    rows: list[list[float]] = []
    last_seen = -1
    random = Random(f"{symbol}-{start_ms}-{end_ms}-{interval}")

    with requests.Session() as session:
        while cursor < end_ms:
            callback = _callback_name(random)
            batch = _fetch_batch(
                session,
                callback=callback,
                instrument=instrument,
                interval=interval,
                offer_side=offer_side,
                cursor_ms=cursor,
                limit=limit,
                timeout=timeout,
            )
            if not batch:
                break
            accepted = 0
            for row in batch:
                timestamp_ms = int(row[0])
                if (
                    timestamp_ms < start_ms
                    or timestamp_ms >= end_ms
                    or timestamp_ms <= last_seen
                ):
                    continue
                rows.append(row)
                last_seen = timestamp_ms
                accepted += 1
            if accepted == 0:
                break
            cursor = last_seen + interval_ms
            if int(batch[-1][0]) >= end_ms:
                break

    LOGGER.info("fetched %s %s candles for %s", len(rows), interval, symbol)
    return rows_to_candles(symbol, instrument, rows)


def candles_cover_request(
    candles: CandleData,
    *,
    start: datetime,
    end: datetime,
    interval: str,
) -> bool:
    if interval not in INTERVAL_MS:
        raise ValueError(f"unsupported interval: {interval}")
    if candles.size == 0:
        return False
    start_ms = int(start.astimezone(UTC).timestamp() * 1000)
    end_ms = int(end.astimezone(UTC).timestamp() * 1000)
    duration_ms = max(0, end_ms - start_ms)
    tolerance_ms = max(
        INTERVAL_MS[interval] * 3,
        min(7 * 24 * 60 * 60 * 1000, duration_ms // 10),
    )
    return (
        int(candles.timestamp_ms[0]) <= start_ms + tolerance_ms
        and int(candles.timestamp_ms[-1]) >= end_ms - tolerance_ms
    )


def rows_to_candles(
    symbol: str, instrument: str, rows: list[list[float]]
) -> CandleData:
    if not rows:
        empty_float = np.array([], dtype=np.float64)
        return CandleData(
            symbol=symbol,
            instrument=instrument,
            timestamp_ms=np.array([], dtype=np.int64),
            open=empty_float.copy(),
            high=empty_float.copy(),
            low=empty_float.copy(),
            close=empty_float.copy(),
            volume=empty_float.copy(),
        )
    array = np.asarray(rows, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 6:
        raise ValueError("Dukascopy candle rows must have six columns")
    order = np.argsort(array[:, 0], kind="stable")
    array = array[order]
    timestamp_ms = array[:, 0].astype(np.int64)
    if np.unique(timestamp_ms).size != timestamp_ms.size:
        raise ValueError(f"duplicate candle timestamps for {symbol}")
    if np.any(array[:, 1:5] <= 0.0):
        raise ValueError(f"non-positive OHLC value for {symbol}")
    return CandleData(
        symbol=symbol,
        instrument=instrument,
        timestamp_ms=timestamp_ms,
        open=array[:, 1].astype(np.float64),
        high=array[:, 2].astype(np.float64),
        low=array[:, 3].astype(np.float64),
        close=array[:, 4].astype(np.float64),
        volume=array[:, 5].astype(np.float64),
    )


def candle_cache_path(
    cache_dir: Path,
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
) -> Path:
    start_key = start.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    end_key = end.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    return cache_dir / f"{symbol}_{interval}_{start_key}_{end_key}.csv"


def read_candles_csv(path: Path, *, symbol: str, instrument: str) -> CandleData:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["timestamp_ms", "open", "high", "low", "close", "volume"]
        if reader.fieldnames != expected:
            raise ValueError(f"{path} has invalid columns: {reader.fieldnames}")
        for row in reader:
            rows.append([float(row[name]) for name in expected])
    return rows_to_candles(symbol, instrument, rows)


def write_candles_csv(path: Path, candles: CandleData) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp_ms", "open", "high", "low", "close", "volume"])
        for row in zip(
            candles.timestamp_ms,
            candles.open,
            candles.high,
            candles.low,
            candles.close,
            candles.volume,
            strict=True,
        ):
            writer.writerow(row)


def _fetch_batch(
    session: requests.Session,
    *,
    callback: str,
    instrument: str,
    interval: str,
    offer_side: str,
    cursor_ms: int,
    limit: int,
    timeout: float,
) -> list[list[float]]:
    response = session.get(
        DUKASCOPY_URL,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0 Safari/537.36"
            ),
            "Referer": "https://freeserv.dukascopy.com/2.0/?path=chart/index",
        },
        params={
            "path": "chart/json3",
            "splits": "true",
            "stocks": "true",
            "time_direction": "N",
            "jsonp": callback,
            "last_update": str(cursor_ms),
            "offer_side": offer_side,
            "instrument": instrument,
            "interval": interval,
            "limit": str(limit),
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = _strip_jsonp(response.text, callback)
    decoded = json.loads(payload)
    if not isinstance(decoded, list):
        raise ValueError(f"Dukascopy returned non-list payload for {instrument}")
    return decoded


def _strip_jsonp(text: str, callback: str) -> str:
    prefix = f"{callback}("
    suffix = ");"
    if not text.startswith(prefix) or not text.endswith(suffix):
        raise ValueError("Dukascopy returned an unexpected JSONP wrapper")
    return text[len(prefix) : -len(suffix)]


def _callback_name(random: Random) -> str:
    alphabet = string.ascii_letters + string.digits
    return "callbacks____" + "".join(random.choices(alphabet, k=12))
