"""Tests for the backtest module's pure numeric helpers.

Data-fetching (run_backtest, estimate_spread_bps) is not unit-tested here -
it is I/O-boundary code exercised by running the tool for real, same as
data.py elsewhere in this project.
"""

import numpy as np
import pytest

from bloomberg_terminal_analysis.backtest import (
    annualized_sharpe,
    apply_transaction_cost,
    ols_regression,
    permutation_pvalue,
)


def test_annualized_sharpe_zero_mean_is_zero() -> None:
    returns = np.array([0.01, -0.01, 0.01, -0.01])
    assert annualized_sharpe(returns) == pytest.approx(0.0, abs=1e-12)


def test_annualized_sharpe_constant_series_is_zero() -> None:
    returns = np.full(10, 0.005)
    assert annualized_sharpe(returns) == 0.0


def test_apply_transaction_cost_charges_only_on_position_change() -> None:
    positions = np.array([0.0, 1.0, 1.0, -1.0, -1.0, 0.0])
    gross = np.zeros(6)
    net = apply_transaction_cost(
        positions, gross, cost_bps=100.0
    )  # 1% per unit turnover
    assert net.tolist() == pytest.approx([0.0, -0.01, 0.0, -0.02, 0.0, -0.01])


def test_ols_regression_recovers_relevant_coefficient_and_rejects_irrelevant_one() -> (
    None
):
    rng = np.random.default_rng(0)
    n = 500
    relevant = rng.normal(0, 1, n)
    irrelevant = rng.normal(0, 1, n)  # independent of y by construction
    y = 0.5 * relevant + rng.normal(0, 0.1, n)
    design = np.column_stack([np.ones(n), relevant, irrelevant])

    coefs, tstats = ols_regression(design, y)

    assert coefs[1] == pytest.approx(0.5, abs=0.05)
    assert abs(tstats[1]) > 10  # clearly significant
    assert (
        abs(tstats[2]) < 2
    )  # no reason to reject the null for an independent regressor


def test_permutation_pvalue_detects_perfect_signal() -> None:
    returns = np.array([0.02, -0.02, 0.02, -0.02, 0.02, -0.02, 0.02, -0.02])
    positions = np.sign(returns)  # perfectly matches every day
    rng = np.random.default_rng(0)

    p_value = permutation_pvalue(positions, returns, cost_bps=0.0, n_perm=2000, rng=rng)

    assert p_value < 0.05


def test_permutation_pvalue_does_not_flag_unrelated_positions() -> None:
    positions = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    returns = np.array([0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01])
    rng = np.random.default_rng(0)

    p_value = permutation_pvalue(positions, returns, cost_bps=0.0, n_perm=2000, rng=rng)

    assert p_value > 0.3
