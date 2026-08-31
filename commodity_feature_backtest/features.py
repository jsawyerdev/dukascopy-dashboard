from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]


@dataclass(frozen=True)
class KalmanTrendResult:
    level: FloatArray
    slope: FloatArray
    slope_variance: FloatArray
    slope_z: FloatArray
    forecast: FloatArray


@dataclass(frozen=True)
class DirectionalChangeResult:
    state: IntArray
    event: IntArray
    confirmation_price: FloatArray
    extreme_price: FloatArray
    overshoot_ratio: FloatArray
    duration: IntArray


@dataclass(frozen=True)
class ARForecast:
    coefficients: FloatArray
    intercept: float
    forecast: float


@dataclass(frozen=True)
class RegressionTrend:
    slope: float
    intercept: float
    t_stat: float
    r_squared: float


@dataclass(frozen=True)
class HawkesIntensityResult:
    buy_intensity: FloatArray
    sell_intensity: FloatArray
    imbalance: FloatArray


def _one_dimensional(values: ArrayLike, *, name: str, min_size: int = 1) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size < min_size:
        raise ValueError(f"{name} must contain at least {min_size} values")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _positive_prices(prices: ArrayLike, *, min_size: int = 2) -> FloatArray:
    array = _one_dimensional(prices, name="prices", min_size=min_size)
    if np.any(array <= 0.0):
        raise ValueError("prices must be positive")
    return array


def log_returns(prices: ArrayLike) -> FloatArray:
    values = _positive_prices(prices, min_size=2)
    return np.diff(np.log(values))


def realized_semivariance(prices: ArrayLike) -> tuple[float, float]:
    returns = log_returns(prices)
    positive = returns[returns > 0.0]
    negative = returns[returns < 0.0]
    return float(np.sum(positive * positive)), float(np.sum(negative * negative))


def realized_semivariance_jump(prices: ArrayLike) -> float:
    positive, negative = realized_semivariance(prices)
    total = positive + negative
    if total == 0.0:
        return 0.0
    return (positive - negative) / total


def variance_ratio(prices: ArrayLike, q: int = 8) -> float:
    if q < 2:
        raise ValueError("q must be at least 2")
    values = np.log(_positive_prices(prices, min_size=q + 2))
    one_period = np.diff(values)
    q_period = values[q:] - values[:-q]
    if one_period.size <= q or q_period.size < 2:
        return float("nan")
    one_variance = np.var(one_period, ddof=1)
    q_variance = np.var(q_period, ddof=1)
    if one_variance <= 0.0:
        return float("nan")
    return float(q_variance / (q * one_variance))


def rate_of_change(prices: ArrayLike) -> float:
    values = _positive_prices(prices, min_size=2)
    return float(np.log(values[-1] / values[0]))


def true_range(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> FloatArray:
    high_array = _positive_prices(high, min_size=1)
    low_array = _positive_prices(low, min_size=1)
    close_array = _positive_prices(close, min_size=1)
    if not (high_array.size == low_array.size == close_array.size):
        raise ValueError("high, low, and close must have matching lengths")
    previous_close = np.r_[close_array[0], close_array[:-1]]
    ranges = np.column_stack(
        [
            high_array - low_array,
            np.abs(high_array - previous_close),
            np.abs(low_array - previous_close),
        ]
    )
    return np.max(ranges, axis=1).astype(np.float64)


def average_true_range(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> float:
    return float(np.mean(true_range(high, low, close)))


def relative_strength_index(prices: ArrayLike) -> float:
    returns = np.diff(_positive_prices(prices, min_size=2))
    gains = np.maximum(returns, 0.0)
    losses = np.maximum(-returns, 0.0)
    average_gain = float(np.mean(gains))
    average_loss = float(np.mean(losses))
    if average_loss == 0.0:
        return 100.0 if average_gain > 0.0 else 50.0
    relative_strength = average_gain / average_loss
    return float(100.0 - 100.0 / (1.0 + relative_strength))


def commodity_channel_index(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> float:
    high_array = _positive_prices(high, min_size=2)
    low_array = _positive_prices(low, min_size=2)
    close_array = _positive_prices(close, min_size=2)
    if not (high_array.size == low_array.size == close_array.size):
        raise ValueError("high, low, and close must have matching lengths")
    typical = (high_array + low_array + close_array) / 3.0
    mean_typical = float(np.mean(typical))
    mean_deviation = float(np.mean(np.abs(typical - mean_typical)))
    if mean_deviation == 0.0:
        return 0.0
    return float((typical[-1] - mean_typical) / (0.015 * mean_deviation))


def stochastic_k(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> float:
    high_array = _positive_prices(high, min_size=1)
    low_array = _positive_prices(low, min_size=1)
    close_array = _positive_prices(close, min_size=1)
    if not (high_array.size == low_array.size == close_array.size):
        raise ValueError("high, low, and close must have matching lengths")
    highest = float(np.max(high_array))
    lowest = float(np.min(low_array))
    if highest == lowest:
        return 50.0
    return float(100.0 * (close_array[-1] - lowest) / (highest - lowest))


def williams_r(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> float:
    return stochastic_k(high, low, close) - 100.0


def directional_movement_index(
    high: ArrayLike, low: ArrayLike, close: ArrayLike
) -> float:
    high_array = _positive_prices(high, min_size=2)
    low_array = _positive_prices(low, min_size=2)
    close_array = _positive_prices(close, min_size=2)
    if not (high_array.size == low_array.size == close_array.size):
        raise ValueError("high, low, and close must have matching lengths")

    high_delta = np.diff(high_array)
    low_delta = -np.diff(low_array)
    positive_dm = np.where(
        (high_delta > low_delta) & (high_delta > 0.0), high_delta, 0.0
    )
    negative_dm = np.where((low_delta > high_delta) & (low_delta > 0.0), low_delta, 0.0)
    ranges = true_range(high_array, low_array, close_array)[1:]
    range_sum = float(np.sum(ranges))
    if range_sum == 0.0:
        return 0.0
    positive_di = 100.0 * float(np.sum(positive_dm)) / range_sum
    negative_di = 100.0 * float(np.sum(negative_dm)) / range_sum
    denominator = positive_di + negative_di
    if denominator == 0.0:
        return 0.0
    return float(100.0 * abs(positive_di - negative_di) / denominator)


def shannon_entropy(returns: ArrayLike, bins: int = 8) -> float:
    if bins < 2:
        raise ValueError("bins must be at least 2")
    values = _one_dimensional(returns, name="returns", min_size=1)
    counts, _ = np.histogram(values, bins=bins)
    counts = counts[counts > 0]
    if counts.size == 0:
        return 0.0
    probabilities = counts / counts.sum()
    entropy = -np.sum(probabilities * np.log(probabilities))
    return float(entropy / np.log(bins))


def path_overreaction(
    open_: ArrayLike,
    high: ArrayLike,
    low: ArrayLike,
    close: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    open_array = np.asarray(open_, dtype=np.float64)
    high_array = np.asarray(high, dtype=np.float64)
    low_array = np.asarray(low, dtype=np.float64)
    close_array = np.asarray(close, dtype=np.float64)
    up = 2.0 * (high_array - open_array) * (high_array - close_array)
    down = 2.0 * (low_array - open_array) * (low_array - close_array)
    return up.astype(np.float64), down.astype(np.float64)


def microprice(
    bid: ArrayLike,
    ask: ArrayLike,
    bid_size: ArrayLike,
    ask_size: ArrayLike,
) -> FloatArray:
    bid_array = np.asarray(bid, dtype=np.float64)
    ask_array = np.asarray(ask, dtype=np.float64)
    bid_size_array = np.asarray(bid_size, dtype=np.float64)
    ask_size_array = np.asarray(ask_size, dtype=np.float64)
    total = bid_size_array + ask_size_array
    midpoint = (bid_array + ask_array) / 2.0
    weighted = (bid_array * ask_size_array + ask_array * bid_size_array) / np.where(
        total > 0.0,
        total,
        1.0,
    )
    return np.where(total > 0.0, weighted, midpoint).astype(np.float64)


def queue_imbalance(bid_size: ArrayLike, ask_size: ArrayLike) -> FloatArray:
    bid_array = np.asarray(bid_size, dtype=np.float64)
    ask_array = np.asarray(ask_size, dtype=np.float64)
    total = bid_array + ask_array
    return np.divide(
        bid_array - ask_array,
        total,
        out=np.zeros_like(total, dtype=np.float64),
        where=total > 0.0,
    )


def order_flow_imbalance(
    bid: ArrayLike,
    ask: ArrayLike,
    bid_size: ArrayLike,
    ask_size: ArrayLike,
) -> FloatArray:
    bid_array = _one_dimensional(bid, name="bid", min_size=2)
    ask_array = _one_dimensional(ask, name="ask", min_size=2)
    bid_size_array = _one_dimensional(bid_size, name="bid_size", min_size=2)
    ask_size_array = _one_dimensional(ask_size, name="ask_size", min_size=2)
    if not (
        bid_array.size == ask_array.size == bid_size_array.size == ask_size_array.size
    ):
        raise ValueError("bid, ask, bid_size, and ask_size must have matching lengths")

    contribution = np.zeros_like(bid_array, dtype=np.float64)
    contribution[1:] = (
        (bid_array[1:] >= bid_array[:-1]) * bid_size_array[1:]
        - (bid_array[1:] <= bid_array[:-1]) * bid_size_array[:-1]
        - (ask_array[1:] <= ask_array[:-1]) * ask_size_array[1:]
        + (ask_array[1:] >= ask_array[:-1]) * ask_size_array[:-1]
    )
    return contribution


def hawkes_intensity_imbalance(
    event_times: ArrayLike,
    event_sides: ArrayLike,
    *,
    baseline: float = 1.0,
    excitation: float = 0.5,
    decay: float = 1.0,
) -> HawkesIntensityResult:
    if baseline < 0.0:
        raise ValueError("baseline must be non-negative")
    if excitation < 0.0:
        raise ValueError("excitation must be non-negative")
    if decay <= 0.0:
        raise ValueError("decay must be positive")

    times = _one_dimensional(event_times, name="event_times", min_size=1)
    sides = np.asarray(event_sides, dtype=np.int_)
    if sides.ndim != 1 or sides.size != times.size:
        raise ValueError("event_sides must be one-dimensional and match event_times")
    if not np.all(np.isin(sides, [-1, 1])):
        raise ValueError("event_sides must contain only -1 or 1")
    if np.any(np.diff(times) < 0.0):
        raise ValueError("event_times must be sorted")

    buy = np.empty_like(times, dtype=np.float64)
    sell = np.empty_like(times, dtype=np.float64)
    buy_level = baseline
    sell_level = baseline
    previous_time = times[0]
    for index, (time, side) in enumerate(zip(times, sides, strict=True)):
        elapsed = time - previous_time if index else 0.0
        decay_factor = np.exp(-decay * elapsed)
        buy_level = baseline + (buy_level - baseline) * decay_factor
        sell_level = baseline + (sell_level - baseline) * decay_factor
        if side > 0:
            buy_level += excitation
        else:
            sell_level += excitation
        buy[index] = buy_level
        sell[index] = sell_level
        previous_time = time

    total = buy + sell
    imbalance = np.divide(
        buy - sell, total, out=np.zeros_like(total), where=total > 0.0
    )
    return HawkesIntensityResult(buy, sell, imbalance)


def local_linear_kalman(
    prices: ArrayLike,
    *,
    observation_variance: float | None = None,
    level_variance: float = 1e-5,
    slope_variance: float = 1e-6,
) -> KalmanTrendResult:
    values = _one_dimensional(prices, name="prices", min_size=2)
    if observation_variance is None:
        differences = np.diff(values)
        estimated = np.var(differences, ddof=1) if differences.size > 1 else 1.0
        observation_variance = max(float(estimated), 1e-9)
    if observation_variance <= 0.0:
        raise ValueError("observation_variance must be positive")
    if level_variance < 0.0 or slope_variance < 0.0:
        raise ValueError("state variances must be non-negative")

    transition = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    observation = np.array([1.0, 0.0], dtype=np.float64)
    process_noise = np.diag([level_variance, slope_variance]).astype(np.float64)
    covariance = np.eye(2, dtype=np.float64)
    state = np.array([values[0], 0.0], dtype=np.float64)

    levels = np.empty_like(values, dtype=np.float64)
    slopes = np.empty_like(values, dtype=np.float64)
    slope_vars = np.empty_like(values, dtype=np.float64)
    forecasts = np.empty_like(values, dtype=np.float64)

    for index, value in enumerate(values):
        if index > 0:
            state = transition @ state
            covariance = transition @ covariance @ transition.T + process_noise
        innovation_variance = float(
            observation @ covariance @ observation.T + observation_variance
        )
        kalman_gain = covariance @ observation.T / innovation_variance
        innovation = value - float(observation @ state)
        state = state + kalman_gain * innovation
        covariance = (
            np.eye(2, dtype=np.float64) - np.outer(kalman_gain, observation)
        ) @ covariance
        levels[index] = state[0]
        slopes[index] = state[1]
        slope_vars[index] = max(covariance[1, 1], 1e-12)
        forecasts[index] = state[0] + state[1]

    slope_z = slopes / np.sqrt(slope_vars)
    return KalmanTrendResult(levels, slopes, slope_vars, slope_z, forecasts)


def directional_change(prices: ArrayLike, threshold: float) -> DirectionalChangeResult:
    if threshold <= 0.0:
        raise ValueError("threshold must be positive")
    values = _positive_prices(prices, min_size=2)
    size = values.size
    state = np.zeros(size, dtype=np.int_)
    event = np.zeros(size, dtype=np.int_)
    confirmation = np.full(size, np.nan, dtype=np.float64)
    extreme = np.full(size, np.nan, dtype=np.float64)
    overshoot = np.zeros(size, dtype=np.float64)
    duration = np.zeros(size, dtype=np.int_)

    trend = 0
    running_high = values[0]
    running_low = values[0]
    confirmation_price = values[0]
    last_event_index = 0

    for index, price in enumerate(values):
        if trend == 0:
            running_high = max(running_high, price)
            running_low = min(running_low, price)
            if price >= running_low * (1.0 + threshold):
                trend = 1
                event[index] = 1
                confirmation_price = price
                running_high = price
                last_event_index = index
            elif price <= running_high * (1.0 - threshold):
                trend = -1
                event[index] = -1
                confirmation_price = price
                running_low = price
                last_event_index = index
        elif trend == 1:
            running_high = max(running_high, price)
            if (running_high - price) / running_high >= threshold:
                trend = -1
                event[index] = -1
                confirmation_price = price
                running_low = price
                last_event_index = index
        else:
            running_low = min(running_low, price)
            if (price - running_low) / running_low >= threshold:
                trend = 1
                event[index] = 1
                confirmation_price = price
                running_high = price
                last_event_index = index

        state[index] = trend
        confirmation[index] = confirmation_price
        active_extreme = running_high if trend >= 0 else running_low
        extreme[index] = active_extreme
        duration[index] = index - last_event_index
        denominator = threshold * confirmation_price
        if denominator > 0.0 and trend == 1:
            overshoot[index] = max(
                0.0, (running_high - confirmation_price) / denominator
            )
        elif denominator > 0.0 and trend == -1:
            overshoot[index] = -max(
                0.0, (confirmation_price - running_low) / denominator
            )

    return DirectionalChangeResult(
        state, event, confirmation, extreme, overshoot, duration
    )


def singular_spectrum_trend(
    values: ArrayLike,
    *,
    window: int | None = None,
    components: int = 2,
) -> FloatArray:
    series = _one_dimensional(values, name="values", min_size=4)
    if window is None:
        window = max(2, series.size // 2)
    if window < 2 or window >= series.size:
        raise ValueError("window must be at least 2 and smaller than len(values)")
    if components < 1:
        raise ValueError("components must be positive")

    columns = series.size - window + 1
    trajectory = np.column_stack(
        [series[index : index + columns] for index in range(window)]
    )
    u_matrix, singular_values, vt_matrix = np.linalg.svd(
        trajectory, full_matrices=False
    )
    rank = min(components, singular_values.size)
    reconstructed = (u_matrix[:, :rank] * singular_values[:rank]) @ vt_matrix[:rank]

    trend = np.zeros(series.size, dtype=np.float64)
    counts = np.zeros(series.size, dtype=np.float64)
    for row in range(reconstructed.shape[0]):
        for column in range(reconstructed.shape[1]):
            trend[row + column] += reconstructed[row, column]
            counts[row + column] += 1.0
    return trend / counts


def ssa_terminal_forecast(
    values: ArrayLike,
    *,
    window: int | None = None,
    components: int = 2,
) -> float:
    trend = singular_spectrum_trend(values, window=window, components=components)
    if trend.size < 2:
        return 0.0
    return float(trend[-1] - trend[-2])


def _second_difference_matrix(size: int) -> FloatArray:
    matrix = np.zeros((size - 2, size), dtype=np.float64)
    rows = np.arange(size - 2)
    matrix[rows, rows] = 1.0
    matrix[rows, rows + 1] = -2.0
    matrix[rows, rows + 2] = 1.0
    return matrix


@lru_cache(maxsize=32)
def _l1_solver_matrix(size: int, rho: float) -> FloatArray:
    difference = _second_difference_matrix(size)
    system = np.eye(size, dtype=np.float64) + rho * (difference.T @ difference)
    return np.linalg.inv(system)


def l1_trend_filter(
    values: ArrayLike,
    *,
    penalty: float = 5.0,
    rho: float = 1.0,
    max_iter: int = 80,
    tolerance: float = 1e-4,
) -> FloatArray:
    series = _one_dimensional(values, name="values", min_size=1)
    if penalty < 0.0:
        raise ValueError("penalty must be non-negative")
    if rho <= 0.0:
        raise ValueError("rho must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    if series.size < 3 or penalty == 0.0:
        return series.copy()

    difference = _second_difference_matrix(series.size)
    solver = _l1_solver_matrix(series.size, float(rho))
    z_values = np.zeros(series.size - 2, dtype=np.float64)
    dual = np.zeros(series.size - 2, dtype=np.float64)
    trend = series.copy()

    threshold = penalty / rho
    for _ in range(max_iter):
        previous_z = z_values.copy()
        trend = solver @ (series + rho * difference.T @ (z_values - dual))
        roughness = difference @ trend + dual
        z_values = np.sign(roughness) * np.maximum(np.abs(roughness) - threshold, 0.0)
        dual = dual + difference @ trend - z_values
        primal_norm = np.linalg.norm(difference @ trend - z_values)
        dual_norm = rho * np.linalg.norm(difference.T @ (z_values - previous_z))
        if primal_norm < tolerance and dual_norm < tolerance:
            break
    return trend.astype(np.float64)


def autoregressive_yule_walker(returns: ArrayLike, order: int = 4) -> ARForecast:
    if order < 1:
        raise ValueError("order must be positive")
    values = _one_dimensional(returns, name="returns", min_size=order + 2)
    mean = float(np.mean(values))
    centered = values - mean
    autocovariances = np.array(
        [
            np.mean(centered[lag:] * centered[: values.size - lag])
            for lag in range(order + 1)
        ],
        dtype=np.float64,
    )
    matrix = autocovariances[
        np.abs(np.subtract.outer(np.arange(order), np.arange(order)))
    ]
    target = autocovariances[1 : order + 1]
    try:
        coefficients = np.linalg.solve(matrix, target)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.lstsq(matrix, target, rcond=None)[0]
    intercept = mean * (1.0 - float(np.sum(coefficients)))
    recent = values[-order:][::-1]
    forecast = intercept + float(coefficients @ recent)
    return ARForecast(coefficients.astype(np.float64), intercept, forecast)


def dfa_hurst(returns: ArrayLike, scales: Iterable[int] | None = None) -> float:
    values = _one_dimensional(returns, name="returns", min_size=8)
    profile = np.cumsum(values - np.mean(values))
    if scales is None:
        upper = max(5, values.size // 4)
        scales_array = np.unique(np.geomspace(4, upper, num=6).astype(np.int_))
    else:
        scales_array = np.array(list(scales), dtype=np.int_)
    fluctuations: list[float] = []
    usable_scales: list[int] = []
    for scale in scales_array:
        if scale < 4:
            continue
        segment_count = profile.size // scale
        if segment_count < 2:
            continue
        trimmed = profile[: segment_count * scale].reshape(segment_count, scale)
        time = np.arange(scale, dtype=np.float64)
        time_centered = time - np.mean(time)
        denominator = float(time_centered @ time_centered)
        segment_means = np.mean(trimmed, axis=1)
        slopes = ((trimmed - segment_means[:, None]) @ time_centered) / denominator
        intercepts = segment_means - slopes * np.mean(time)
        fitted = intercepts[:, None] + slopes[:, None] * time
        residuals = trimmed - fitted
        fluctuation = float(np.sqrt(np.mean(residuals * residuals)))
        if fluctuation > 0.0:
            usable_scales.append(int(scale))
            fluctuations.append(fluctuation)

    if len(fluctuations) < 2:
        return float("nan")
    slope, _ = np.polyfit(np.log(usable_scales), np.log(fluctuations), 1)
    return float(slope)


def theil_sen_slope(values: ArrayLike) -> float:
    series = _one_dimensional(values, name="values", min_size=2)
    left, right = np.triu_indices(series.size, k=1)
    slopes = (series[right] - series[left]) / (right - left)
    return float(np.median(slopes))


def regression_slope_tstat(values: ArrayLike) -> RegressionTrend:
    series = _one_dimensional(values, name="values", min_size=3)
    time = np.arange(series.size, dtype=np.float64)
    centered_time = time - np.mean(time)
    centered_values = series - np.mean(series)
    ss_time = float(centered_time @ centered_time)
    if ss_time == 0.0:
        return RegressionTrend(float("nan"), float("nan"), float("nan"), float("nan"))
    slope = float((centered_time @ centered_values) / ss_time)
    intercept = float(np.mean(series) - slope * np.mean(time))
    fitted = intercept + slope * time
    residuals = series - fitted
    ss_residual = float(residuals @ residuals)
    ss_total = float(centered_values @ centered_values)
    if series.size <= 2 or ss_residual == 0.0:
        t_stat = float("inf") if slope > 0.0 else float("-inf") if slope < 0.0 else 0.0
    else:
        residual_variance = ss_residual / (series.size - 2)
        standard_error = sqrt(residual_variance / ss_time)
        t_stat = slope / standard_error if standard_error > 0.0 else 0.0
    r_squared = 1.0 - ss_residual / ss_total if ss_total > 0.0 else 0.0
    return RegressionTrend(slope, intercept, float(t_stat), float(r_squared))


PRICE_FEATURE_FUNCTIONS = [
    "local_linear_kalman",
    "variance_ratio",
    "realized_semivariance",
    "realized_semivariance_jump",
    "rate_of_change",
    "true_range",
    "average_true_range",
    "relative_strength_index",
    "commodity_channel_index",
    "stochastic_k",
    "williams_r",
    "directional_movement_index",
    "directional_change",
    "singular_spectrum_trend",
    "ssa_terminal_forecast",
    "l1_trend_filter",
    "autoregressive_yule_walker",
    "dfa_hurst",
    "theil_sen_slope",
    "regression_slope_tstat",
    "path_overreaction",
    "shannon_entropy",
]

MICROSTRUCTURE_FEATURE_FUNCTIONS = [
    "microprice",
    "queue_imbalance",
    "order_flow_imbalance",
    "hawkes_intensity_imbalance",
]
