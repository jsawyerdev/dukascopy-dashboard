import numpy as np

from commodity_feature_backtest.forecasting import (
    hankel_dmd_return_forecast,
    nadaraya_watson_return_forecast,
    persistence_return_forecast,
    return_forecast_confidence,
    ssa_recurrent_forecast,
)


def test_nadaraya_watson_forecasts_repeated_return_analogue() -> None:
    pattern = np.array([0.01, -0.004, 0.006, 0.002])
    returns = np.tile(pattern, 30)

    forecast = nadaraya_watson_return_forecast(
        returns,
        lags=3,
        bandwidth=0.5,
        horizon=1,
    )

    assert forecast.mean_return > 0.0
    assert forecast.probability_up > 0.5
    assert forecast.effective_neighbors > 1.0


def test_ssa_recurrent_forecast_projects_linear_trend_forward() -> None:
    values = np.linspace(1.0, 2.0, 80)

    forecast = ssa_recurrent_forecast(values, window=20, components=2, horizon=1)

    assert forecast > 0.0


def test_hankel_dmd_forecast_returns_finite_cumulative_return() -> None:
    returns = np.sin(np.linspace(0.0, 10.0, 120)) * 0.001

    forecast = hankel_dmd_return_forecast(returns, window=20, rank=2, horizon=4)

    assert np.isfinite(forecast)


def test_persistence_repeats_recent_horizon_move() -> None:
    returns = np.array([0.001, 0.002, 0.003, 0.004])

    forecast = persistence_return_forecast(returns, horizon=2)

    assert forecast == 0.007


def test_return_forecast_confidence_is_volatility_normalized() -> None:
    confidence = return_forecast_confidence(
        0.002,
        np.array([0.001, -0.001, 0.001, -0.001]),
        horizon=1,
    )

    assert confidence > 1.0
