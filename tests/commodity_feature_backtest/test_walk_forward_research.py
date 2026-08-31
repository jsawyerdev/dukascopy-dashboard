from commodity_feature_backtest.forecast_research import ForecastMetric
from commodity_feature_backtest.walk_forward_research import (
    WalkForwardSelection,
    summarize_walk_forward,
    walk_forward_select,
)


def make_metric(
    *,
    span: str,
    model: str,
    edge: float,
    trades: int = 20,
    observations: int = 100,
    accuracy: float = 0.55,
    bar_minutes: int = 15,
    history_bars: int = 384,
) -> ForecastMetric:
    return ForecastMetric(
        span=span,
        symbol="ALL",
        bar_minutes=bar_minutes,
        horizon_bars=8,
        history_bars=history_bars,
        model=model,
        observations=observations,
        trades=trades,
        coverage=trades / observations,
        directional_accuracy=accuracy,
        mean_signed_edge_bps=edge,
        total_signed_edge_bps=edge * trades,
        rmse_bps=10.0,
        mae_bps=5.0,
        correlation=0.0,
        mean_forecast_bps=1.0,
        mean_actual_bps=1.0,
        mean_confidence=0.5,
    )


def test_walk_forward_select_uses_only_prior_spans() -> None:
    metrics = [
        make_metric(span="s1", model="dmd_a", edge=10.0),
        make_metric(span="s2", model="dmd_a", edge=20.0),
        make_metric(span="s3", model="dmd_a", edge=-50.0),
        make_metric(span="s1", model="dmd_b", edge=1.0),
        make_metric(span="s2", model="dmd_b", edge=1.0),
        make_metric(span="s3", model="dmd_b", edge=100.0),
    ]

    selections = walk_forward_select(
        metrics,
        span_order=["s1", "s2", "s3"],
        coverage_floors=[0.10],
        train_span_count=2,
        min_train_trades=1,
        symbol="ALL",
    )

    assert len(selections) == 1
    assert selections[0].config[0] == "dmd_a"
    assert selections[0].test_metric.mean_signed_edge_bps == -50.0


def test_walk_forward_select_applies_training_coverage_floor() -> None:
    metrics = [
        make_metric(span="s1", model="sparse", edge=100.0, trades=1),
        make_metric(span="s2", model="sparse", edge=100.0, trades=1),
        make_metric(span="s3", model="sparse", edge=100.0, trades=1),
        make_metric(span="s1", model="active", edge=5.0, trades=20),
        make_metric(span="s2", model="active", edge=5.0, trades=20),
        make_metric(span="s3", model="active", edge=5.0, trades=20),
    ]

    selections = walk_forward_select(
        metrics,
        span_order=["s1", "s2", "s3"],
        coverage_floors=[0.10],
        train_span_count=2,
        min_train_trades=1,
        symbol="ALL",
    )

    assert len(selections) == 1
    assert selections[0].config[0] == "active"


def test_summarize_walk_forward_weights_test_trade_results() -> None:
    first = make_metric(span="s3", model="first", edge=100.0, trades=1, accuracy=1.0)
    second = make_metric(
        span="s4", model="second", edge=-10.0, trades=3, accuracy=1.0 / 3.0
    )
    selections = [
        WalkForwardSelection(
            coverage_floor=0.10,
            train_spans=("s1", "s2"),
            test_span="s3",
            config=("first", 15, 8, 384),
            train_metric=first,
            test_metric=first,
        ),
        WalkForwardSelection(
            coverage_floor=0.10,
            train_spans=("s2", "s3"),
            test_span="s4",
            config=("second", 15, 8, 384),
            train_metric=second,
            test_metric=second,
        ),
    ]

    result = summarize_walk_forward(selections)[0]

    assert result.trades == 4
    assert result.mean_signed_edge_bps == 17.5
    assert result.directional_accuracy == 0.5
