import numpy as np

from commodity_feature_backtest.backtest import evaluate_signal, rolling_nanmean
from commodity_feature_backtest.dukascopy import (
    CandleData,
    candles_cover_request,
    parse_utc,
    rows_to_candles,
)


def test_evaluate_signal_scores_next_bar_direction() -> None:
    close = np.array([100.0, 101.0, 102.0, 103.0])
    signal = np.array([1.0, 1.0, 1.0, 0.0])

    result = evaluate_signal(
        "TEST",
        "always_long",
        close,
        signal,
        bar_minutes=5,
        cost_bps=0.0,
    )

    assert result.metric.observations == 3
    assert result.metric.accuracy == 1.0
    assert result.metric.total_return > 0.0


def test_rows_to_candles_sorts_and_validates_rows() -> None:
    rows = [
        [2, 101.0, 102.0, 100.0, 101.5, 7.0],
        [1, 100.0, 101.0, 99.0, 100.5, 5.0],
    ]

    candles = rows_to_candles("TEST", "TEST", rows)

    assert isinstance(candles, CandleData)
    assert candles.timestamp_ms.tolist() == [1, 2]
    assert candles.close.tolist() == [100.5, 101.5]


def test_candles_cover_request_rejects_partial_long_cache() -> None:
    rows = [
        [1735776000000, 100.0, 101.0, 99.0, 100.5, 5.0],
        [1738368000000, 101.0, 102.0, 100.0, 101.5, 7.0],
    ]
    candles = rows_to_candles("TEST", "TEST", rows)

    assert not candles_cover_request(
        candles,
        start=parse_utc("2025-01-02"),
        end=parse_utc("2025-08-01"),
        interval="1HOUR",
    )


def test_rolling_nanmean_ignores_neutral_nan_values() -> None:
    values = np.array([1.0, np.nan, 0.0, 1.0])

    result = rolling_nanmean(values, window=2)
    delayed = rolling_nanmean(values, window=2, min_count=2)

    assert np.allclose(result, np.array([1.0, 1.0, 0.0, 0.5]))
    assert np.allclose(delayed, np.array([np.nan, np.nan, np.nan, 0.5]), equal_nan=True)
