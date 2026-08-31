from types import SimpleNamespace

import numpy as np

from commodity_feature_backtest.dukascopy import CandleData
from commodity_feature_backtest.forecast_research import (
    ForecastMetric,
    ForecastSpec,
    best_by_coverage_floor,
    build_specs,
    metric_from_forecasts,
    parse_model_kinds,
    run_forecast_research,
    sample_origin_indices,
)


def make_candles(close: np.ndarray) -> CandleData:
    return CandleData(
        symbol="TEST",
        instrument="TEST",
        timestamp_ms=np.arange(close.size, dtype=np.int64),
        open=close.copy(),
        high=close * 1.001,
        low=close * 0.999,
        close=close.copy(),
        volume=np.ones_like(close),
    )


def test_sample_origin_indices_caps_evenly() -> None:
    origins = sample_origin_indices(10, 110, 5)

    assert origins.tolist() == [10, 34, 59, 84, 109]


def test_build_specs_can_focus_on_dmd_and_baselines() -> None:
    args = SimpleNamespace(
        nw_lags="12",
        nw_bandwidths="2.0",
        ssa_windows="24",
        ssa_components="2",
        dmd_windows="12,24",
        dmd_ranks="2",
    )

    specs = build_specs(
        args,
        model_kinds=parse_model_kinds("random_walk,persistence,kalman,dmd"),
    )

    assert [spec.name for spec in specs] == [
        "random_walk",
        "persistence",
        "kalman_slope",
        "dmd_w12_r2",
        "dmd_w24_r2",
    ]


def test_metric_from_forecasts_scores_trade_edge_after_cost() -> None:
    metric = metric_from_forecasts(
        span="sample",
        symbol="TEST",
        bar_minutes=60,
        horizon=1,
        history_bars=10,
        model="model",
        actual=np.array([0.001, -0.001, 0.001]),
        forecast=np.array([0.002, -0.002, 0.0]),
        thresholds=np.array([0.0001, 0.0001, 0.0001]),
        confidences=np.array([1.0, 1.0, 0.0]),
        cost_bps=0.5,
    )

    assert metric.trades == 2
    assert metric.directional_accuracy == 1.0
    assert metric.mean_signed_edge_bps == 9.5


def test_best_by_coverage_floor_requires_minimum_coverage() -> None:
    low_coverage = ForecastMetric(
        span="sample",
        symbol="ALL",
        bar_minutes=15,
        horizon_bars=8,
        history_bars=1536,
        model="dmd_w12_r2",
        observations=100,
        trades=1,
        coverage=0.01,
        directional_accuracy=1.0,
        mean_signed_edge_bps=100.0,
        total_signed_edge_bps=100.0,
        rmse_bps=50.0,
        mae_bps=25.0,
        correlation=0.1,
        mean_forecast_bps=1.0,
        mean_actual_bps=1.0,
        mean_confidence=0.1,
    )
    higher_coverage = ForecastMetric(
        span="sample",
        symbol="ALL",
        bar_minutes=15,
        horizon_bars=8,
        history_bars=384,
        model="dmd_w12_r2",
        observations=100,
        trades=20,
        coverage=0.20,
        directional_accuracy=0.55,
        mean_signed_edge_bps=10.0,
        total_signed_edge_bps=200.0,
        rmse_bps=55.0,
        mae_bps=30.0,
        correlation=0.0,
        mean_forecast_bps=1.0,
        mean_actual_bps=1.0,
        mean_confidence=0.1,
    )

    rows = best_by_coverage_floor([low_coverage, higher_coverage], [0.01, 0.05])

    assert rows[0][1] == low_coverage
    assert rows[1][1] == higher_coverage


def test_run_forecast_research_produces_symbol_metrics() -> None:
    close = np.exp(np.cumsum(np.sin(np.linspace(0.0, 16.0, 120)) * 0.001))
    candles = make_candles(close)

    evaluations = run_forecast_research(
        span="sample",
        candles_by_symbol={"TEST": candles},
        bar_minutes=60,
        horizons=[1],
        history_bars=[40],
        specs=[
            ForecastSpec("random_walk", "random_walk"),
            ForecastSpec("persistence", "persistence"),
            ForecastSpec("nw_l4_b1", "nw", lags=4, bandwidth=1.0),
            ForecastSpec("ssa_w12_r2", "ssa", window=12, components=2),
            ForecastSpec("dmd_w8_r2", "dmd", window=8, rank=2),
        ],
        max_origins_per_symbol=10,
        threshold_sigma=0.0,
        cost_bps=0.0,
    )

    assert {evaluation.metric.model for evaluation in evaluations} == {
        "random_walk",
        "persistence",
        "nw_l4_b1",
        "ssa_w12_r2",
        "dmd_w8_r2",
    }
    assert all(evaluation.metric.observations == 10 for evaluation in evaluations)
