import numpy as np

from commodity_feature_backtest.dukascopy import CandleData
from commodity_feature_backtest.horizon_research import (
    HorizonModelMetric,
    build_horizon_dataset,
    class_balance,
    evaluate_prediction,
    horizon_windows,
    kalman_rule_predictions,
    majority_class,
    no_trade_thresholds,
    plot_trade_accuracy_vs_coverage,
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


def test_horizon_windows_are_relative_to_forecast_horizon() -> None:
    assert horizon_windows(8) == [4, 8, 16]


def test_no_trade_threshold_uses_cost_floor() -> None:
    candles = make_candles(np.full(20, 100.0))

    thresholds = no_trade_thresholds(
        candles,
        horizon=4,
        sigma_multiplier=0.0,
        atr_multiplier=0.0,
        cost_bps=2.0,
    )

    assert np.nanmax(thresholds) == 0.0002


def test_kalman_rule_predictions_can_hold() -> None:
    slope_z = np.array([-2.0, -0.5, 0.25, 1.5])

    result = kalman_rule_predictions(slope_z, threshold=1.0)

    assert result.tolist() == [-1, 0, 0, 1]


def test_majority_class_uses_most_common_training_label() -> None:
    assert majority_class(np.array([-1, 0, 1, 1, 1])) == 1


def test_evaluate_prediction_reports_hold_and_trade_metrics() -> None:
    truth = np.array([-1, 0, 1, 1])
    predicted = np.array([-1, 0, 0, 1])
    forward_returns = np.array([-0.01, 0.0, 0.01, 0.02])

    metric = evaluate_prediction(
        "model",
        1,
        train_rows=10,
        truth=truth,
        predicted=predicted,
        forward_returns=forward_returns,
        cost_bps=0.0,
    )

    assert metric.classification_accuracy == 0.75
    assert metric.directional_trade_accuracy == 1.0
    assert metric.coverage == 0.5
    assert metric.hold_rate == 0.5


def test_build_horizon_dataset_creates_three_class_labels() -> None:
    close = 100.0 + np.sin(np.linspace(0.0, 12.0, 120)).cumsum()
    candles = make_candles(close)

    dataset = build_horizon_dataset(
        candles,
        horizon=4,
        no_trade_sigma=0.10,
        no_trade_atr=0.05,
        cost_bps=0.5,
    )
    balance = class_balance(4, dataset.labels)

    assert dataset.features.shape[0] == dataset.labels.size
    assert dataset.features.shape[1] == len(dataset.feature_names)
    assert balance.down_share > 0.0
    assert balance.up_share > 0.0
    assert balance.hold_share > 0.0


def test_trade_accuracy_plot_skips_zero_trade_metrics(tmp_path) -> None:
    path = tmp_path / "trade_accuracy.png"
    metrics = [
        HorizonModelMetric(
            model="always_hold",
            horizon_bars=1,
            train_rows=10,
            test_rows=4,
            observations=4,
            trade_count=0,
            classification_accuracy=0.25,
            directional_trade_accuracy=float("nan"),
            coverage=0.0,
            hold_rate=1.0,
            mean_signed_edge_bps=float("nan"),
            total_signed_edge_bps=0.0,
        ),
        HorizonModelMetric(
            model="active",
            horizon_bars=1,
            train_rows=10,
            test_rows=4,
            observations=4,
            trade_count=3,
            classification_accuracy=0.5,
            directional_trade_accuracy=2.0 / 3.0,
            coverage=0.75,
            hold_rate=0.25,
            mean_signed_edge_bps=0.1,
            total_signed_edge_bps=0.3,
        ),
    ]

    plot_trade_accuracy_vs_coverage(metrics, path)

    assert path.exists()
