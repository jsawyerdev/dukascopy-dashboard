from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class KernelForecast:
    mean_return: float
    probability_up: float
    variance: float
    confidence: float
    effective_neighbors: float


def nadaraya_watson_return_forecast(
    returns: ArrayLike,
    *,
    lags: int = 12,
    bandwidth: float = 2.0,
    horizon: int = 1,
) -> KernelForecast:
    """Forecast an h-period return from weighted historical analogue states."""
    if lags < 1:
        raise ValueError("lags must be positive")
    if bandwidth <= 0.0:
        raise ValueError("bandwidth must be positive")
    if horizon < 1:
        raise ValueError("horizon must be positive")

    values = _finite_1d(returns, name="returns", min_size=lags + horizon)
    current = values[-lags:]
    historical = values[: values.size - horizon]
    states = np.lib.stride_tricks.sliding_window_view(historical, lags)
    end_indices = np.arange(lags - 1, values.size - horizon)
    cumulative = np.r_[0.0, np.cumsum(values)]
    targets = cumulative[end_indices + horizon + 1] - cumulative[end_indices + 1]

    if states.shape[0] != targets.size:
        raise RuntimeError("kernel state and target construction drifted")

    mean = np.mean(states, axis=0)
    scale = np.std(states, axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    standardized_states = (states - mean) / scale
    standardized_current = (current - mean) / scale
    squared_distance = np.sum((standardized_states - standardized_current) ** 2, axis=1)
    log_weights = -0.5 * squared_distance / (bandwidth * bandwidth)
    log_weights -= float(np.max(log_weights))
    weights = np.exp(log_weights)
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0:
        return KernelForecast(0.0, 0.5, 0.0, 0.0, 0.0)

    forecast = float(weights @ targets / weight_sum)
    centered = targets - forecast
    variance = float(weights @ (centered * centered) / weight_sum)
    probability_up = float(weights @ (targets > 0.0) / weight_sum)
    effective_neighbors = float(weight_sum * weight_sum / np.sum(weights * weights))
    confidence = _return_confidence(forecast, variance)
    return KernelForecast(
        forecast, probability_up, variance, confidence, effective_neighbors
    )


def ssa_recurrent_forecast(
    values: ArrayLike,
    *,
    window: int = 24,
    components: int = 2,
    horizon: int = 1,
) -> float:
    """Forecast the h-step change implied by the SSA linear recurrent formula."""
    if window < 3:
        raise ValueError("window must be at least 3")
    if components < 1:
        raise ValueError("components must be positive")
    if horizon < 1:
        raise ValueError("horizon must be positive")

    series = _finite_1d(values, name="values", min_size=window + 1)
    columns = series.size - window + 1
    trajectory = np.column_stack(
        [series[index : index + window] for index in range(columns)]
    )
    u_matrix, singular_values, _ = np.linalg.svd(trajectory, full_matrices=False)
    rank = min(components, singular_values.size, window - 1)
    signal_vectors = u_matrix[:, :rank]
    pi = signal_vectors[-1]
    nu_squared = float(pi @ pi)
    if nu_squared >= 1.0 - 1e-10:
        return 0.0

    coefficients = signal_vectors[:-1] @ pi / (1.0 - nu_squared)
    history = series[-(window - 1) :].copy()
    forecast_value = float(series[-1])
    for _ in range(horizon):
        forecast_value = float(coefficients @ history)
        history[:-1] = history[1:]
        history[-1] = forecast_value
    return forecast_value - float(series[-1])


def hankel_dmd_return_forecast(
    returns: ArrayLike,
    *,
    window: int = 24,
    rank: int = 2,
    horizon: int = 1,
) -> float:
    """Forecast cumulative future return from a low-rank Hankel-DMD operator."""
    if window < 2:
        raise ValueError("window must be at least 2")
    if rank < 1:
        raise ValueError("rank must be positive")
    if horizon < 1:
        raise ValueError("horizon must be positive")

    values = _finite_1d(returns, name="returns", min_size=window + 2)
    states = np.lib.stride_tricks.sliding_window_view(values, window).T
    left = states[:, :-1]
    right = states[:, 1:]
    u_matrix, singular_values, vt_matrix = np.linalg.svd(left, full_matrices=False)
    usable = int(np.count_nonzero(singular_values > 1e-12))
    if usable == 0:
        return 0.0
    truncation = min(rank, usable)
    inverse = (
        vt_matrix[:truncation].T
        @ np.diag(1.0 / singular_values[:truncation])
        @ u_matrix[:, :truncation].T
    )
    operator = right @ inverse

    state = values[-window:].copy()
    total = 0.0
    for _ in range(horizon):
        state = operator @ state
        next_return = float(state[-1])
        if not np.isfinite(next_return):
            return 0.0
        total += next_return
    return total


def persistence_return_forecast(returns: ArrayLike, *, horizon: int = 1) -> float:
    """Repeat the most recent same-horizon return as a simple causal baseline."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    values = _finite_1d(returns, name="returns", min_size=1)
    if values.size >= horizon:
        return float(np.sum(values[-horizon:]))
    return float(values[-1] * horizon)


def return_forecast_confidence(
    forecast_return: float,
    history_returns: ArrayLike,
    *,
    horizon: int = 1,
) -> float:
    if horizon < 1:
        raise ValueError("horizon must be positive")
    values = _finite_1d(history_returns, name="history_returns", min_size=2)
    volatility = float(np.std(values, ddof=1) * np.sqrt(float(horizon)))
    if volatility <= 1e-12:
        return 0.0
    return float(abs(forecast_return) / volatility)


def _return_confidence(mean_return: float, variance: float) -> float:
    if variance <= 1e-18:
        return 0.0
    return float(abs(mean_return) / np.sqrt(variance))


def _finite_1d(values: ArrayLike, *, name: str, min_size: int) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size < min_size:
        raise ValueError(f"{name} must contain at least {min_size} values")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array
