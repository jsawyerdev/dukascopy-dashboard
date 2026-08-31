"""Historical regression / relative-value analysis of a security vs a benchmark.

Computes an ordinary least squares regression of daily security returns on
daily benchmark returns: beta (slope), alpha (intercept), correlation, R^2,
and residuals, matching the standard "security vs SPX Index" regression
screen (beta/alpha, scatter, marginal return distributions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats


@dataclass(frozen=True)
class RegressionResult:
    """OLS regression of security returns (y) on benchmark returns (x)."""

    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]
    beta: float
    alpha: float
    correlation: float
    r_squared: float
    p_value: float
    std_err: float
    predicted: npt.NDArray[np.float64]
    residuals: npt.NDArray[np.float64]


def compute_returns(prices: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Simple period-over-period returns: (p[t] - p[t-1]) / p[t-1]."""
    prices = np.asarray(prices, dtype=np.float64)
    if prices.ndim != 1:
        raise ValueError("prices must be one-dimensional")
    if prices.size < 2:
        raise ValueError("prices must contain at least two observations")
    if not np.all(np.isfinite(prices)):
        raise ValueError("prices must contain only finite values")
    if np.any(prices <= 0):
        raise ValueError("prices must be strictly positive")
    returns: npt.NDArray[np.float64] = np.diff(prices) / prices[:-1]
    return returns


def calculate_regression(
    security_returns: npt.ArrayLike, benchmark_returns: npt.ArrayLike
) -> RegressionResult:
    """Regress security returns on benchmark returns and report beta/alpha/R^2."""
    x = np.asarray(benchmark_returns, dtype=np.float64)
    y = np.asarray(security_returns, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if x.size != y.size:
        raise ValueError("security_returns and benchmark_returns must be equal length")
    if x.size < 3:
        raise ValueError("at least three paired observations are required")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("returns must contain only finite values")
    if np.std(x) == 0:
        raise ValueError("benchmark_returns has zero variance; beta is undefined")

    fit = stats.linregress(x, y)
    predicted = fit.intercept + fit.slope * x
    residuals = y - predicted

    return RegressionResult(
        x=x,
        y=y,
        beta=float(fit.slope),
        alpha=float(fit.intercept),
        correlation=float(fit.rvalue),
        r_squared=float(fit.rvalue**2),
        p_value=float(fit.pvalue),
        std_err=float(fit.stderr),
        predicted=predicted,
        residuals=residuals,
    )
