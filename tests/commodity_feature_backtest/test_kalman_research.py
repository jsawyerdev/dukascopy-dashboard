import numpy as np

from commodity_feature_backtest.kalman_research import (
    KalmanForecastMetric,
    best_edge_metric,
    bucket_forward_returns,
    evaluate_thresholds,
    forward_log_returns,
    weighted_average,
)


def test_forward_log_returns_uses_requested_horizon() -> None:
    close = np.array([100.0, 101.0, 102.0, 104.0])

    result = forward_log_returns(close, horizon=2)

    assert np.isclose(result[0], np.log(102.0 / 100.0))
    assert np.isclose(result[1], np.log(104.0 / 101.0))
    assert np.isnan(result[-1])
    assert np.isnan(result[-2])


def test_evaluate_thresholds_scores_direction_and_coverage() -> None:
    close = np.array([100.0, 101.0, 100.0, 99.0, 98.0])
    slope_z = np.array([2.0, 1.2, -1.4, -2.0, 0.0])

    metrics = evaluate_thresholds(
        "TEST",
        close,
        slope_z,
        thresholds=[1.0],
        horizon=1,
    )

    metric = metrics[0]
    assert metric.observations == 4
    assert metric.accuracy == 0.75
    assert metric.coverage == 1.0
    assert metric.long_share == 0.5
    assert metric.short_share == 0.5


def test_bucket_forward_returns_groups_by_slope_z_range() -> None:
    close = np.array([100.0, 101.0, 102.0, 101.0, 100.0])
    slope_z = np.array([-2.5, -0.75, 0.25, 1.5, 3.2])

    buckets = bucket_forward_returns("TEST", close, slope_z, horizon=1)
    populated = {bucket.bucket: bucket for bucket in buckets if bucket.observations}

    assert populated["-3_to_-2"].observations == 1
    assert populated["1_to_2"].observations == 1
    assert "gte_3" not in populated


def test_weighted_average_ignores_nan_values() -> None:
    result = weighted_average([1.0, np.nan, 3.0], [1, 10, 3])

    assert result == 2.5


def test_best_edge_metric_prefers_mean_signed_edge() -> None:
    metrics = [
        KalmanForecastMetric(
            "ALL", 1, 1.0, 10, 10, 1.0, 0.6, -1.0, -1.0, 0.0, 0.5, 0.5
        ),
        KalmanForecastMetric("ALL", 2, 0.0, 10, 10, 1.0, 0.5, 2.0, 2.0, 0.0, 0.5, 0.5),
    ]

    assert best_edge_metric(metrics).horizon_bars == 2
