import numpy as np

from commodity_feature_backtest.ordinal import (
    bayesian_ordinal_transition_forecast,
    beta_probability_greater_than_half,
    botf_signals,
    legal_successors,
    ordinal_labels,
    ordinal_pattern_codes,
    ordinal_state_codes,
)


def test_ordinal_pattern_codes_match_price_geometry() -> None:
    labels = ordinal_labels(3)
    codes = ordinal_pattern_codes(np.array([100.0, 102.0, 101.0]), dimension=3)

    assert labels[int(codes[0])] == "021"


def test_ordinal_successors_apply_overlap_constraint() -> None:
    labels = ordinal_labels(3)
    successors = legal_successors(3)
    rising = labels.index("012")

    assert {labels[index] for index in successors[rising]} == {"012", "021", "120"}


def test_ordinal_state_codes_combine_consecutive_patterns() -> None:
    states = ordinal_state_codes(np.array([1, 2, 3]), depth=2, pattern_count=6)

    assert states.tolist() == [8, 15]


def test_beta_probability_greater_than_half_reflects_evidence_strength() -> None:
    weak = beta_probability_greater_than_half(np.array([3.5]), np.array([1.5]))[0]
    strong = beta_probability_greater_than_half(np.array([700.5]), np.array([300.5]))[0]

    assert 0.5 < weak < strong <= 1.0


def test_botf_forecast_learns_repeated_up_direction() -> None:
    prices = np.exp(np.linspace(0.0, 0.1, 80))

    forecast = bayesian_ordinal_transition_forecast(
        prices,
        dimension=3,
        depth=1,
        horizon=1,
        decay=1.0,
    )

    assert forecast.probability_up[-2] > 0.95
    assert forecast.posterior_direction_confidence[-2] > 0.95
    assert forecast.irreversibility[-2] > 0.0


def test_botf_forecast_includes_latest_completed_candle() -> None:
    prices = np.exp(np.linspace(0.0, 0.1, 80))

    forecast = bayesian_ordinal_transition_forecast(
        prices,
        dimension=3,
        depth=1,
        horizon=1,
        decay=1.0,
    )

    assert np.isfinite(forecast.probability_up[-1])
    assert forecast.probability_up[-1] > 0.95


def test_botf_signals_require_probability_entropy_and_evidence() -> None:
    prices = np.exp(np.linspace(0.0, 0.1, 80))
    forecast = bayesian_ordinal_transition_forecast(
        prices,
        dimension=3,
        depth=1,
        horizon=1,
        decay=1.0,
    )

    active = botf_signals(
        forecast,
        probability_threshold=0.60,
        entropy_max=1.0,
        min_effective_count=10.0,
        confidence_threshold=0.90,
    )
    inactive = botf_signals(
        forecast,
        probability_threshold=0.60,
        entropy_max=1.0,
        min_effective_count=10_000.0,
        confidence_threshold=0.90,
    )

    assert active[-2] == 1.0
    assert np.count_nonzero(inactive) == 0
