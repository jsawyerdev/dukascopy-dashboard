from datetime import UTC, datetime

import numpy as np

from commodity_feature_backtest.botf_signal import (
    LockedBotfConfig,
    latest_signal_row,
    state_label,
)
from commodity_feature_backtest.dukascopy import CandleData


def make_candles(close: np.ndarray) -> CandleData:
    timestamps = np.arange(close.size, dtype=np.int64) * 60 * 60 * 1000
    return CandleData(
        symbol="TEST",
        instrument="TEST",
        timestamp_ms=timestamps,
        open=close.copy(),
        high=close * 1.001,
        low=close * 0.999,
        close=close.copy(),
        volume=np.ones_like(close),
    )


def test_locked_config_uses_ordinal_dimension_not_three_days() -> None:
    config = LockedBotfConfig()

    assert config.bar_minutes == 60
    assert config.horizon_bars == 1
    assert config.dimension == 3
    assert config.state_span_bars == 4
    assert round(config.half_life_bars, 1) == 138.3
    assert round(config.effective_memory_bars, 1) == 200.0


def test_state_label_decodes_depth_two_pattern_pair() -> None:
    assert state_label(0, dimension=3, depth=2) == "012>012"


def test_latest_signal_row_forecasts_from_latest_candle() -> None:
    close = np.exp(np.linspace(0.0, 0.1, 80))
    config = LockedBotfConfig()

    row = latest_signal_row(make_candles(close), config)

    assert row.latest_candle_time == datetime.fromtimestamp(79 * 60 * 60, tz=UTC)
    assert row.forecast_time == datetime.fromtimestamp(80 * 60 * 60, tz=UTC)
    assert row.state == "012>012"
    assert row.probability_up > 0.95
    assert row.effective_count >= config.min_effective_count
    assert row.signal_label == "LONG"
