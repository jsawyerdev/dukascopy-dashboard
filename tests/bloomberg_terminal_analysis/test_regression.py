"""Tests for the return-regression module."""

import numpy as np
import pytest

from bloomberg_terminal_analysis.regression import calculate_regression, compute_returns


def test_compute_returns_matches_manual_pct_change() -> None:
    prices = np.array([100.0, 110.0, 99.0])
    returns = compute_returns(prices)
    assert returns.tolist() == pytest.approx([0.10, -0.10])


@pytest.mark.parametrize("prices", [[100.0], [], [100.0, -1.0], [100.0, float("nan")]])
def test_compute_returns_rejects_invalid_input(prices: list[float]) -> None:
    with pytest.raises(ValueError):
        compute_returns(prices)


def test_calculate_regression_recovers_exact_linear_relationship() -> None:
    x = np.linspace(-0.02, 0.02, 50)
    y = 2.0 * x + 0.001  # noiseless: beta=2, alpha=0.001

    result = calculate_regression(y, x)

    assert result.beta == pytest.approx(2.0, abs=1e-9)
    assert result.alpha == pytest.approx(0.001, abs=1e-9)
    assert result.correlation == pytest.approx(1.0, abs=1e-9)
    assert result.r_squared == pytest.approx(1.0, abs=1e-9)
    assert np.allclose(result.residuals, 0.0, atol=1e-9)
    assert np.allclose(result.predicted, y, atol=1e-9)


def test_calculate_regression_on_noisy_but_correlated_data() -> None:
    rng = np.random.default_rng(seed=7)
    x = rng.normal(0, 0.01, size=500)
    y = 1.5 * x + rng.normal(0, 0.001, size=500)  # true beta=1.5, small noise

    result = calculate_regression(y, x)

    assert result.beta == pytest.approx(1.5, abs=0.05)
    assert 0.9 < result.r_squared <= 1.0
    assert result.p_value < 1e-6


@pytest.mark.parametrize(
    ("y", "x"),
    [
        ([0.1, 0.2], [0.1, 0.2, 0.3]),  # length mismatch
        ([0.1, 0.2], [0.1, 0.2]),  # fewer than 3 observations
        ([0.1, 0.2, float("nan")], [0.1, 0.2, 0.3]),
        ([0.01, 0.02, 0.03], [0.0, 0.0, 0.0]),  # zero-variance benchmark
    ],
)
def test_calculate_regression_rejects_invalid_input(
    y: list[float], x: list[float]
) -> None:
    with pytest.raises(ValueError):
        calculate_regression(y, x)
