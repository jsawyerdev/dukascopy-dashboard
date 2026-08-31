import numpy as np

from commodity_feature_backtest.features import (
    autoregressive_yule_walker,
    dfa_hurst,
    directional_change,
    hawkes_intensity_imbalance,
    l1_trend_filter,
    local_linear_kalman,
    microprice,
    order_flow_imbalance,
    queue_imbalance,
    realized_semivariance,
    realized_semivariance_jump,
    regression_slope_tstat,
    shannon_entropy,
    singular_spectrum_trend,
    theil_sen_slope,
    variance_ratio,
)


def test_realized_semivariance_jump_is_directional() -> None:
    prices = np.array([100.0, 101.0, 102.0, 101.5, 103.0])

    positive, negative = realized_semivariance(prices)
    rsj = realized_semivariance_jump(prices)

    assert positive > negative
    assert 0.0 < rsj <= 1.0


def test_variance_ratio_detects_positive_serial_dependence() -> None:
    returns = np.sin(np.linspace(0.0, 12.0, 120)) * 0.001
    prices = np.exp(np.cumsum(returns))

    assert variance_ratio(prices, q=4) > 1.0


def test_directional_change_records_causal_state_transitions() -> None:
    prices = np.array([100.0, 100.4, 101.2, 100.9, 99.8, 99.5, 100.7])

    result = directional_change(prices, threshold=0.01)

    assert result.event.tolist() == [0, 0, 1, 0, -1, 0, 1]
    assert result.state[-1] == 1
    assert result.overshoot_ratio[5] < 0.0


def test_microstructure_features_handle_zero_depth() -> None:
    bid = np.array([99.0, 99.1])
    ask = np.array([99.2, 99.3])
    bid_size = np.array([10.0, 0.0])
    ask_size = np.array([5.0, 0.0])

    mp = microprice(bid, ask, bid_size, ask_size)
    qi = queue_imbalance(bid_size, ask_size)

    assert mp[0] > (bid[0] + ask[0]) / 2.0
    assert mp[1] == (bid[1] + ask[1]) / 2.0
    assert qi.tolist() == [1.0 / 3.0, 0.0]


def test_order_flow_imbalance_matches_best_quote_formula() -> None:
    bid = np.array([100.0, 100.1, 100.1])
    ask = np.array([100.2, 100.2, 100.15])
    bid_size = np.array([5.0, 7.0, 6.0])
    ask_size = np.array([8.0, 7.0, 4.0])

    ofi = order_flow_imbalance(bid, ask, bid_size, ask_size)

    assert ofi[0] == 0.0
    assert ofi[1] == 7.0 - 7.0 + 8.0
    assert ofi[2] == 6.0 - 7.0 - 4.0


def test_entropy_is_normalized() -> None:
    entropy = shannon_entropy(np.array([-1.0, -1.0, 1.0, 1.0]), bins=2)

    assert entropy == 1.0


def test_trend_estimators_return_positive_slope_for_linear_series() -> None:
    values = np.linspace(1.0, 2.0, 40)

    kalman = local_linear_kalman(values)
    regression = regression_slope_tstat(values)

    assert kalman.slope[-1] > 0.0
    assert theil_sen_slope(values) > 0.0
    assert regression.slope > 0.0
    assert regression.t_stat > 0.0


def test_ssa_and_l1_trend_filter_preserve_shape() -> None:
    values = np.sin(np.linspace(0.0, 6.0, 50)) + np.linspace(0.0, 1.0, 50)

    ssa = singular_spectrum_trend(values, window=20, components=2)
    filtered = l1_trend_filter(values, penalty=0.01, max_iter=10)

    assert ssa.shape == values.shape
    assert filtered.shape == values.shape
    assert np.all(np.isfinite(ssa))
    assert np.all(np.isfinite(filtered))


def test_ar_dfa_and_hawkes_return_finite_values() -> None:
    returns = np.tile(np.array([0.01, 0.005, -0.002, 0.004, -0.001]), 20)
    ar = autoregressive_yule_walker(returns, order=3)
    hurst = dfa_hurst(returns)
    hawkes = hawkes_intensity_imbalance(
        np.array([0.0, 1.0, 2.0, 4.0]),
        np.array([1, 1, -1, 1]),
    )

    assert np.isfinite(ar.forecast)
    assert np.all(np.isfinite(ar.coefficients))
    assert np.isfinite(hurst)
    assert hawkes.imbalance[-1] > 0.0
