import numpy as np

from commodity_feature_backtest.ordinal import (
    bayesian_ordinal_transition_forecast,
    botf_signals,
)
from commodity_feature_backtest.ordinal_research import (
    OrdinalMetric,
    OrdinalSpec,
    build_specs,
    evaluate_signal,
    summarize_walk_forward,
    walk_forward_select,
)


def make_metric(
    *,
    span: str,
    edge: float,
    threshold: float,
    trades: int = 20,
    observations: int = 100,
) -> OrdinalMetric:
    return OrdinalMetric(
        span=span,
        symbol="ALL",
        bar_minutes=15,
        horizon_bars=1,
        model=f"botf_p{threshold}",
        dimension=3,
        depth=2,
        decay=0.995,
        probability_threshold=threshold,
        entropy_max=0.85,
        min_effective_count=10.0,
        confidence_threshold=0.0,
        min_irreversibility=0.0,
        observations=observations,
        trades=trades,
        coverage=trades / observations,
        directional_accuracy=0.55,
        mean_signed_edge_bps=edge,
        total_signed_edge_bps=edge * trades,
        mean_probability_up=0.60,
        mean_transition_entropy=0.80,
        mean_irreversibility=0.10,
        mean_botf_edge=0.01,
        mean_posterior_confidence=0.70,
    )


def test_build_specs_expands_ordinal_grid() -> None:
    args = type(
        "Args",
        (),
        {
            "dimensions": "3",
            "depths": "1,2",
            "decays": "0.995",
            "probability_thresholds": "0.6",
            "entropy_max": "0.8,1.0",
            "min_effective_counts": "10",
            "confidence_thresholds": "0.0",
            "min_irreversibility": "0.0",
        },
    )()

    specs = build_specs(args)

    assert len(specs) == 4
    assert {spec.depth for spec in specs} == {1, 2}
    assert {spec.entropy_max for spec in specs} == {0.8, 1.0}


def test_evaluate_signal_scores_probability_trades_after_cost() -> None:
    close = np.exp(np.linspace(0.0, 0.1, 80))
    forecast = bayesian_ordinal_transition_forecast(
        close,
        dimension=3,
        depth=1,
        horizon=1,
        decay=1.0,
    )
    signal = botf_signals(
        forecast,
        probability_threshold=0.60,
        entropy_max=1.0,
        min_effective_count=10.0,
        confidence_threshold=0.90,
    )
    spec = OrdinalSpec(
        dimension=3,
        depth=1,
        decay=1.0,
        probability_threshold=0.60,
        entropy_max=1.0,
        min_effective_count=10.0,
        confidence_threshold=0.90,
        min_irreversibility=0.0,
    )

    metric = evaluate_signal(
        span="sample",
        symbol="TEST",
        bar_minutes=15,
        horizon=1,
        spec=spec,
        close=close,
        forecast=forecast,
        signal=signal,
        cost_bps=0.5,
    )

    assert metric.trades > 0
    assert metric.directional_accuracy == 1.0
    assert metric.mean_signed_edge_bps > 0.0


def test_walk_forward_select_uses_past_spans_not_future_winner() -> None:
    metrics = [
        make_metric(span="s1", edge=10.0, threshold=0.55),
        make_metric(span="s2", edge=20.0, threshold=0.55),
        make_metric(span="s3", edge=-30.0, threshold=0.55),
        make_metric(span="s1", edge=1.0, threshold=0.65),
        make_metric(span="s2", edge=1.0, threshold=0.65),
        make_metric(span="s3", edge=100.0, threshold=0.65),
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
    assert selections[0].test_metric.probability_threshold == 0.55
    assert selections[0].test_metric.mean_signed_edge_bps == -30.0


def test_summarize_walk_forward_weights_test_edges_by_trade_count() -> None:
    selections = [
        make_selection(make_metric(span="s3", edge=100.0, threshold=0.55, trades=1)),
        make_selection(make_metric(span="s4", edge=-10.0, threshold=0.60, trades=3)),
    ]

    result = summarize_walk_forward(selections)[0]

    assert result.trades == 4
    assert result.mean_signed_edge_bps == 17.5


def make_selection(metric: OrdinalMetric):
    return type(
        "Selection",
        (),
        {
            "coverage_floor": 0.10,
            "test_metric": metric,
        },
    )()
