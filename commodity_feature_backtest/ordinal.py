from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from math import factorial, lgamma, log

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class OrdinalForecast:
    pattern: IntArray
    state: IntArray
    probability_up: FloatArray
    posterior_direction_confidence: FloatArray
    effective_count: FloatArray
    transition_entropy: FloatArray
    irreversibility: FloatArray
    edge: FloatArray


def ordinal_pattern_codes(
    values: ArrayLike,
    *,
    dimension: int = 3,
    delay: int = 1,
) -> IntArray:
    """Return Bandt-Pompe ordinal pattern codes for a one-dimensional series."""
    _validate_dimension(dimension)
    if delay < 1:
        raise ValueError("delay must be positive")
    series = _finite_1d(values, name="values", min_size=(dimension - 1) * delay + 1)
    lookup = _permutation_lookup(dimension)
    offsets = np.arange(dimension, dtype=np.int_) * delay
    output = np.empty(series.size - offsets[-1], dtype=np.int_)
    for row in range(output.size):
        window = series[row + offsets]
        pattern = _rank_pattern(window)
        output[row] = lookup[pattern]
    return output


def ordinal_labels(dimension: int = 3) -> list[str]:
    _validate_dimension(dimension)
    return [
        "".join(str(index) for index in pattern) for pattern in _permutations(dimension)
    ]


def ordinal_state_codes(
    pattern_codes: ArrayLike,
    *,
    depth: int = 2,
    pattern_count: int | None = None,
) -> IntArray:
    if depth < 1:
        raise ValueError("depth must be positive")
    patterns = np.asarray(pattern_codes, dtype=np.int_)
    if patterns.ndim != 1:
        raise ValueError("pattern_codes must be one-dimensional")
    if pattern_count is None:
        max_pattern = int(np.max(patterns)) if patterns.size else -1
        pattern_count = max_pattern + 1
    if pattern_count < 1:
        raise ValueError("pattern_count must be positive")
    if patterns.size < depth:
        return np.array([], dtype=np.int_)
    if np.any((patterns < 0) | (patterns >= pattern_count)):
        raise ValueError("pattern_codes contains an out-of-range code")

    states = np.empty(patterns.size - depth + 1, dtype=np.int_)
    for end in range(depth - 1, patterns.size):
        code = 0
        for pattern in patterns[end - depth + 1 : end + 1]:
            code = code * pattern_count + int(pattern)
        states[end - depth + 1] = code
    return states


def legal_successors(dimension: int = 3) -> tuple[tuple[int, ...], ...]:
    """Return structurally possible one-step ordinal successors for each pattern."""
    _validate_dimension(dimension)
    return _legal_successors(dimension)


def bayesian_ordinal_transition_forecast(
    prices: ArrayLike,
    *,
    dimension: int = 3,
    delay: int = 1,
    depth: int = 2,
    horizon: int = 1,
    decay: float = 0.995,
    prior: float = 0.5,
) -> OrdinalForecast:
    """Estimate causal BOTF probabilities from ordinal state transition histories."""
    _validate_dimension(dimension)
    if delay < 1:
        raise ValueError("delay must be positive")
    if depth < 1:
        raise ValueError("depth must be positive")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if not 0.0 < decay <= 1.0:
        raise ValueError("decay must be greater than 0 and less than or equal to 1")
    if prior <= 0.0:
        raise ValueError("prior must be positive")

    values = np.log(
        _positive_prices(prices, min_size=(dimension - 1) * delay + depth + horizon)
    )
    pattern_by_time, state_by_time = ordinal_state_by_time(
        values,
        dimension=dimension,
        delay=delay,
        depth=depth,
    )
    pattern_count = factorial(dimension)
    state_count = pattern_count**depth
    legal_mask = (
        _legal_transition_mask(dimension)
        if delay == 1
        else np.ones((pattern_count, pattern_count), dtype=np.bool_)
    )

    direction_counts = np.zeros((state_count, 2), dtype=np.float64)
    transition_counts = np.zeros((pattern_count, pattern_count), dtype=np.float64)

    alpha_values = np.full(values.size, np.nan, dtype=np.float64)
    beta_values = np.full(values.size, np.nan, dtype=np.float64)
    probability_up = np.full(values.size, np.nan, dtype=np.float64)
    effective_count = np.full(values.size, np.nan, dtype=np.float64)
    transition_entropy = np.full(values.size, np.nan, dtype=np.float64)
    irreversibility = np.full(values.size, np.nan, dtype=np.float64)

    for time in range(values.size):
        direction_counts *= decay
        transition_counts *= decay

        matured = time - horizon
        if matured >= 0:
            matured_state = state_by_time[matured]
            if matured_state >= 0:
                direction = 1 if values[matured + horizon] > values[matured] else 0
                direction_counts[matured_state, direction] += 1.0

        if time > 0:
            previous_pattern = pattern_by_time[time - 1]
            current_pattern = pattern_by_time[time]
            if previous_pattern >= 0 and current_pattern >= 0:
                transition_counts[previous_pattern, current_pattern] += 1.0

        current_state = state_by_time[time]
        current_pattern = pattern_by_time[time]
        if current_state < 0 or current_pattern < 0:
            continue

        down_count = direction_counts[current_state, 0]
        up_count = direction_counts[current_state, 1]
        total = up_count + down_count
        alpha_values[time] = up_count + prior
        beta_values[time] = down_count + prior
        effective_count[time] = total
        probability_up[time] = (up_count + prior) / (total + 2.0 * prior)
        transition_entropy[time] = transition_row_entropy(
            transition_counts,
            current_pattern,
            legal_mask=legal_mask,
            prior=prior,
        )
        irreversibility[time] = transition_irreversibility(
            transition_counts,
            dimension=dimension,
            legal_mask=legal_mask,
            prior=prior,
        )

    posterior_up = beta_probability_greater_than_half(alpha_values, beta_values)
    posterior_direction_confidence = np.where(
        probability_up >= 0.5,
        posterior_up,
        1.0 - posterior_up,
    )
    edge = (2.0 * probability_up - 1.0) * (1.0 - transition_entropy) * irreversibility
    return OrdinalForecast(
        pattern_by_time,
        state_by_time,
        probability_up,
        posterior_direction_confidence,
        effective_count,
        transition_entropy,
        irreversibility,
        edge,
    )


def ordinal_state_by_time(
    values: ArrayLike,
    *,
    dimension: int = 3,
    delay: int = 1,
    depth: int = 2,
) -> tuple[IntArray, IntArray]:
    _validate_dimension(dimension)
    if delay < 1:
        raise ValueError("delay must be positive")
    if depth < 1:
        raise ValueError("depth must be positive")
    series = _finite_1d(values, name="values", min_size=(dimension - 1) * delay + depth)
    pattern_count = factorial(dimension)
    compact_patterns = ordinal_pattern_codes(series, dimension=dimension, delay=delay)
    compact_states = ordinal_state_codes(
        compact_patterns,
        depth=depth,
        pattern_count=pattern_count,
    )

    pattern_by_time = np.full(series.size, -1, dtype=np.int_)
    state_by_time = np.full(series.size, -1, dtype=np.int_)
    pattern_offset = (dimension - 1) * delay
    pattern_by_time[pattern_offset:] = compact_patterns
    state_offset = pattern_offset + depth - 1
    if compact_states.size:
        state_by_time[state_offset : state_offset + compact_states.size] = (
            compact_states
        )
    return pattern_by_time, state_by_time


def transition_row_entropy(
    transition_counts: ArrayLike,
    pattern: int,
    *,
    legal_mask: ArrayLike | None = None,
    prior: float = 0.5,
) -> float:
    counts = _finite_matrix(transition_counts, name="transition_counts")
    if pattern < 0 or pattern >= counts.shape[0]:
        raise ValueError("pattern is out of range")
    if counts.shape[0] != counts.shape[1]:
        raise ValueError("transition_counts must be square")
    if prior <= 0.0:
        raise ValueError("prior must be positive")
    legal = _coerce_legal_mask(legal_mask, counts.shape[0])
    row_mask = legal[pattern]
    if not np.any(row_mask):
        return float("nan")
    probabilities = counts[pattern, row_mask] + prior
    probabilities = probabilities / np.sum(probabilities)
    if probabilities.size < 2:
        return 0.0
    entropy = -np.sum(probabilities * np.log(probabilities))
    return float(entropy / np.log(probabilities.size))


def transition_irreversibility(
    transition_counts: ArrayLike,
    *,
    dimension: int = 3,
    legal_mask: ArrayLike | None = None,
    prior: float = 0.5,
) -> float:
    _validate_dimension(dimension)
    counts = _finite_matrix(transition_counts, name="transition_counts")
    pattern_count = factorial(dimension)
    if counts.shape != (pattern_count, pattern_count):
        raise ValueError("transition_counts shape does not match dimension")
    if prior <= 0.0:
        raise ValueError("prior must be positive")

    legal = _coerce_legal_mask(legal_mask, pattern_count).ravel()
    reverse_index = _reverse_transition_indices(dimension)
    forward = counts.ravel()[legal] + prior
    reverse = counts.ravel()[reverse_index][legal] + prior
    return jensen_shannon_divergence(forward, reverse)


def botf_signals(
    forecast: OrdinalForecast,
    *,
    probability_threshold: float = 0.60,
    entropy_max: float = 0.80,
    min_effective_count: float = 30.0,
    confidence_threshold: float = 0.0,
    min_irreversibility: float = 0.0,
) -> FloatArray:
    if not 0.5 <= probability_threshold < 1.0:
        raise ValueError("probability_threshold must be at least 0.5 and less than 1")
    if not 0.0 <= entropy_max <= 1.0:
        raise ValueError("entropy_max must be between 0 and 1")
    if min_effective_count < 0.0:
        raise ValueError("min_effective_count must be non-negative")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")
    if not 0.0 <= min_irreversibility <= 1.0:
        raise ValueError("min_irreversibility must be between 0 and 1")

    valid = (
        np.isfinite(forecast.probability_up)
        & np.isfinite(forecast.transition_entropy)
        & np.isfinite(forecast.irreversibility)
        & np.isfinite(forecast.posterior_direction_confidence)
        & (forecast.effective_count >= min_effective_count)
        & (forecast.transition_entropy <= entropy_max)
        & (forecast.irreversibility >= min_irreversibility)
        & (forecast.posterior_direction_confidence >= confidence_threshold)
    )
    signal = np.zeros(forecast.probability_up.size, dtype=np.float64)
    long_mask = (
        valid
        & (forecast.probability_up >= probability_threshold)
        & (forecast.edge > 0.0)
    )
    short_mask = (
        valid
        & (forecast.probability_up <= 1.0 - probability_threshold)
        & (forecast.edge < 0.0)
    )
    signal[long_mask] = 1.0
    signal[short_mask] = -1.0
    return signal


def beta_probability_greater_than_half(
    alpha: ArrayLike,
    beta: ArrayLike,
    *,
    quadrature_points: int = 48,
) -> FloatArray:
    if quadrature_points < 8:
        raise ValueError("quadrature_points must be at least 8")
    alpha_array, beta_array = np.broadcast_arrays(
        np.asarray(alpha, dtype=np.float64),
        np.asarray(beta, dtype=np.float64),
    )
    output = np.full(alpha_array.shape, np.nan, dtype=np.float64)
    valid = (
        np.isfinite(alpha_array)
        & np.isfinite(beta_array)
        & (alpha_array > 0.0)
        & (beta_array > 0.0)
    )
    if not np.any(valid):
        return output

    valid_alpha = alpha_array[valid]
    valid_beta = beta_array[valid]
    symmetric = np.isclose(valid_alpha, valid_beta, rtol=1e-12, atol=1e-12)
    valid_output = np.empty(valid_alpha.size, dtype=np.float64)
    valid_output[symmetric] = 0.5

    asymmetric = ~symmetric
    if np.any(asymmetric):
        a_values = valid_alpha[asymmetric]
        b_values = valid_beta[asymmetric]
        tail = np.empty(a_values.size, dtype=np.float64)
        upper_tail = a_values < b_values
        if np.any(upper_tail):
            tail[upper_tail] = _beta_interval_probability(
                a_values[upper_tail],
                b_values[upper_tail],
                lower=0.5,
                upper=1.0,
                quadrature_points=quadrature_points,
            )
        if np.any(~upper_tail):
            lower_probability = _beta_interval_probability(
                a_values[~upper_tail],
                b_values[~upper_tail],
                lower=0.0,
                upper=0.5,
                quadrature_points=quadrature_points,
            )
            tail[~upper_tail] = 1.0 - lower_probability
        valid_output[asymmetric] = tail

    output[valid] = np.clip(valid_output, 0.0, 1.0)
    return output


def jensen_shannon_divergence(left: ArrayLike, right: ArrayLike) -> float:
    left_array = _finite_1d(left, name="left", min_size=1)
    right_array = _finite_1d(right, name="right", min_size=left_array.size)
    if right_array.size != left_array.size:
        raise ValueError("left and right must have matching lengths")
    if np.any(left_array < 0.0) or np.any(right_array < 0.0):
        raise ValueError("left and right must be non-negative")
    left_total = float(np.sum(left_array))
    right_total = float(np.sum(right_array))
    if left_total <= 0.0 or right_total <= 0.0:
        return 0.0

    left_probability = left_array / left_total
    right_probability = right_array / right_total
    midpoint = 0.5 * (left_probability + right_probability)
    divergence = 0.5 * _kl_divergence(left_probability, midpoint)
    divergence += 0.5 * _kl_divergence(right_probability, midpoint)
    return float(divergence / log(2.0))


def _validate_dimension(dimension: int) -> None:
    if dimension < 2 or dimension > 5:
        raise ValueError("dimension must be between 2 and 5")


def _finite_1d(values: ArrayLike, *, name: str, min_size: int = 1) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size < min_size:
        raise ValueError(f"{name} must contain at least {min_size} values")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _positive_prices(prices: ArrayLike, *, min_size: int = 2) -> FloatArray:
    array = _finite_1d(prices, name="prices", min_size=min_size)
    if np.any(array <= 0.0):
        raise ValueError("prices must be positive")
    return array


def _finite_matrix(values: ArrayLike, *, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _coerce_legal_mask(legal_mask: ArrayLike | None, pattern_count: int) -> BoolArray:
    if legal_mask is None:
        return np.ones((pattern_count, pattern_count), dtype=np.bool_)
    mask = np.asarray(legal_mask, dtype=np.bool_)
    if mask.shape != (pattern_count, pattern_count):
        raise ValueError("legal_mask shape must match transition_counts")
    return mask


@lru_cache(maxsize=8)
def _permutations(dimension: int) -> tuple[tuple[int, ...], ...]:
    _validate_dimension(dimension)
    return tuple(permutations(range(dimension)))


@lru_cache(maxsize=8)
def _permutation_lookup(dimension: int) -> dict[tuple[int, ...], int]:
    return {pattern: index for index, pattern in enumerate(_permutations(dimension))}


@lru_cache(maxsize=8)
def _legal_successors(dimension: int) -> tuple[tuple[int, ...], ...]:
    lookup = _permutation_lookup(dimension)
    successors: list[set[int]] = [set() for _ in range(factorial(dimension))]
    for ranks in permutations(range(dimension + 1)):
        left = _rank_pattern(ranks[:dimension])
        right = _rank_pattern(ranks[1:])
        successors[lookup[left]].add(lookup[right])
    return tuple(tuple(sorted(row)) for row in successors)


@lru_cache(maxsize=8)
def _legal_transition_mask(dimension: int) -> BoolArray:
    pattern_count = factorial(dimension)
    mask = np.zeros((pattern_count, pattern_count), dtype=np.bool_)
    for pattern, successors in enumerate(_legal_successors(dimension)):
        mask[pattern, list(successors)] = True
    return mask


@lru_cache(maxsize=8)
def _reverse_pattern_codes(dimension: int) -> IntArray:
    patterns = _permutations(dimension)
    lookup = _permutation_lookup(dimension)
    reversed_codes = np.empty(len(patterns), dtype=np.int_)
    for code, pattern in enumerate(patterns):
        reversed_pattern = tuple(reversed(pattern))
        reversed_codes[code] = lookup[reversed_pattern]
    return reversed_codes


@lru_cache(maxsize=8)
def _reverse_transition_indices(dimension: int) -> IntArray:
    pattern_count = factorial(dimension)
    reversed_patterns = _reverse_pattern_codes(dimension)
    indices = np.empty(pattern_count * pattern_count, dtype=np.int_)
    for left in range(pattern_count):
        for right in range(pattern_count):
            indices[left * pattern_count + right] = int(
                reversed_patterns[right]
            ) * pattern_count + int(reversed_patterns[left])
    return indices


@lru_cache(maxsize=16)
def _interval_quadrature(
    points: int, lower: float, upper: float
) -> tuple[FloatArray, FloatArray]:
    raw_nodes, raw_weights = np.polynomial.legendre.leggauss(points)
    half_width = 0.5 * (upper - lower)
    nodes = lower + half_width * (raw_nodes + 1.0)
    weights = half_width * raw_weights
    return nodes.astype(np.float64), weights.astype(np.float64)


def _rank_pattern(values: ArrayLike) -> tuple[int, ...]:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="stable")
    ranks = np.empty(order.size, dtype=np.int_)
    ranks[order] = np.arange(order.size, dtype=np.int_)
    return tuple(int(rank) for rank in ranks)


def _log_beta(alpha: FloatArray, beta: FloatArray) -> FloatArray:
    return np.array(
        [
            lgamma(float(a)) + lgamma(float(b)) - lgamma(float(a + b))
            for a, b in zip(alpha, beta, strict=True)
        ],
        dtype=np.float64,
    )


def _beta_interval_probability(
    alpha: FloatArray,
    beta: FloatArray,
    *,
    lower: float,
    upper: float,
    quadrature_points: int,
) -> FloatArray:
    nodes, weights = _interval_quadrature(quadrature_points, lower, upper)
    log_norm = _log_beta(alpha, beta)
    log_terms = (
        np.log(weights)[None, :]
        + (alpha[:, None] - 1.0) * np.log(nodes)[None, :]
        + (beta[:, None] - 1.0) * np.log1p(-nodes)[None, :]
        - log_norm[:, None]
    )
    return np.exp(_logsumexp(log_terms, axis=1))


def _logsumexp(values: FloatArray, *, axis: int) -> FloatArray:
    maximum = np.max(values, axis=axis, keepdims=True)
    return (
        maximum + np.log(np.sum(np.exp(values - maximum), axis=axis, keepdims=True))
    ).squeeze(axis)


def _kl_divergence(left: FloatArray, right: FloatArray) -> float:
    mask = (left > 0.0) & (right > 0.0)
    if not np.any(mask):
        return 0.0
    return float(np.sum(left[mask] * np.log(left[mask] / right[mask])))
