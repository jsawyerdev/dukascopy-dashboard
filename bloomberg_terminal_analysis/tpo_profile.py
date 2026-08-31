"""Time Price Opportunity (Market Profile) construction from intraday brackets.

A TPO profile counts, for each price level, how many equal-duration intraday
time brackets (conventionally 30 minutes) traded through that level. This
module builds the profile plus the standard derived structure: Point of
Control (POC), Value Area (VAH/VAL), Initial Balance, range extension,
single prints, and a letter grid for rendering an authentic TPO chart.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

_BRACKET_LABELS = string.ascii_uppercase + string.ascii_lowercase


@dataclass(frozen=True)
class TPOProfile:
    """Price-level TPO counts and the derived Point of Control / Value Area."""

    prices: npt.NDArray[np.float64]
    counts: npt.NDArray[np.int64]
    poc: float
    vah: float
    val: float
    achieved_fraction: float


@dataclass(frozen=True)
class TPOSession:
    """Full session read of a TPO profile, matching a Market Profile chart."""

    profile: TPOProfile
    letter_grid: dict[float, str]
    session_high: float
    session_low: float
    initial_balance_high: float
    initial_balance_low: float
    range_extension_up: float
    range_extension_down: float
    single_prints: npt.NDArray[np.float64]
    poor_high: bool
    poor_low: bool
    is_balanced: bool


def _validate_brackets(
    highs: npt.NDArray[np.float64], lows: npt.NDArray[np.float64], tick_size: float
) -> None:
    if highs.ndim != 1 or lows.ndim != 1:
        raise ValueError("highs and lows must be one-dimensional")
    if highs.size == 0 or highs.size != lows.size:
        raise ValueError("highs and lows must be non-empty and equal length")
    if not np.all(np.isfinite(highs)) or not np.all(np.isfinite(lows)):
        raise ValueError("inputs must contain only finite values")
    if np.any(highs < lows):
        raise ValueError("each high must be greater than or equal to its low")
    if not np.isfinite(tick_size) or tick_size <= 0:
        raise ValueError("tick_size must be a positive finite number")


def _tick_ratio(
    values: npt.NDArray[np.float64], tick_size: float
) -> npt.NDArray[np.float64]:
    """``values / tick_size``, rounded to kill float64 representation noise.

    Without this, e.g. ``0.3 / 0.1 == 2.9999999999999996`` in float64, which
    would floor/ceil to the wrong tick and split one price level in two.
    """
    return np.round(values / tick_size, 8)


def calculate_tpo_profile(
    highs: npt.ArrayLike,
    lows: npt.ArrayLike,
    *,
    tick_size: float,
    value_area_fraction: float = 0.70,
) -> TPOProfile:
    """Construct a TPO Market Profile from time-bracket high/low data.

    Each input row represents one equal-duration bracket (e.g. 30 minutes).
    A price level receives one TPO when that bracket's high-low range
    intersects the level. Value area boundaries are found by expanding out
    from the POC toward whichever adjacent level has more TPOs until the
    accumulated fraction reaches ``value_area_fraction``.
    """
    highs = np.asarray(highs, dtype=np.float64)
    lows = np.asarray(lows, dtype=np.float64)
    _validate_brackets(highs, lows, tick_size)
    if not 0 < value_area_fraction <= 1:
        raise ValueError("value_area_fraction must be in (0, 1]")

    # Integer tick indices avoid floating-point boundary errors.
    low_ticks = np.floor(_tick_ratio(lows, tick_size)).astype(np.int64)
    high_ticks = np.ceil(_tick_ratio(highs, tick_size)).astype(np.int64)

    first_tick = int(low_ticks.min())
    last_tick = int(high_ticks.max())
    ticks = np.arange(first_tick, last_tick + 1)

    touched = (ticks[:, None] >= low_ticks[None, :]) & (
        ticks[:, None] <= high_ticks[None, :]
    )
    counts = touched.sum(axis=1).astype(np.int64)

    poc_index = int(np.argmax(counts))
    total_tpos = int(counts.sum())
    target = value_area_fraction * total_tpos

    lower = upper = poc_index
    included = int(counts[poc_index])

    while included < target and (lower > 0 or upper < counts.size - 1):
        below = counts[lower - 1] if lower > 0 else -1
        above = counts[upper + 1] if upper < counts.size - 1 else -1

        if above > below:
            upper += 1
            included += int(counts[upper])
        elif below > above:
            lower -= 1
            included += int(counts[lower])
        else:
            # Tie: both neighbors are added together as one expansion step,
            # regardless of whether the first side alone would already meet
            # the target (the standard TPO value-area tie-break rule).
            if lower > 0:
                lower -= 1
                included += int(counts[lower])
            if upper < counts.size - 1:
                upper += 1
                included += int(counts[upper])

    prices = np.round(ticks.astype(np.float64) * tick_size, 8)

    return TPOProfile(
        prices=prices,
        counts=counts,
        poc=float(prices[poc_index]),
        vah=float(prices[upper]),
        val=float(prices[lower]),
        achieved_fraction=included / total_tpos,
    )


def bracket_touch_grid(
    highs: npt.NDArray[np.float64],
    lows: npt.NDArray[np.float64],
    *,
    tick_size: float,
) -> tuple[npt.NDArray[np.float64], list[str], npt.NDArray[np.bool_]]:
    """Per-bracket touch matrix for columnar TPO rendering.

    Returns ``(prices, labels, touched)`` where ``touched[i, b]`` is True
    when bracket ``b`` (labeled ``labels[b]``) traded through ``prices[i]``.
    """
    _validate_brackets(highs, lows, tick_size)
    low_ticks = np.floor(_tick_ratio(lows, tick_size)).astype(np.int64)
    high_ticks = np.ceil(_tick_ratio(highs, tick_size)).astype(np.int64)
    first_tick = int(low_ticks.min())
    last_tick = int(high_ticks.max())

    ticks = np.arange(first_tick, last_tick + 1)
    prices = np.round(ticks.astype(np.float64) * tick_size, 8)
    touched = (ticks[:, None] >= low_ticks[None, :]) & (
        ticks[:, None] <= high_ticks[None, :]
    )
    labels = [_BRACKET_LABELS[i % len(_BRACKET_LABELS)] for i in range(highs.size)]
    return prices, labels, touched


def build_letter_grid(
    highs: npt.NDArray[np.float64],
    lows: npt.NDArray[np.float64],
    *,
    tick_size: float,
) -> dict[float, str]:
    """Map each price level to the ordered bracket letters that touched it."""
    prices, labels, touched = bracket_touch_grid(highs, lows, tick_size=tick_size)
    grid: dict[float, str] = {}
    for i, price in enumerate(prices):
        letters = "".join(labels[b] for b in range(len(labels)) if touched[i, b])
        grid[round(float(price), 10)] = letters
    return grid


def build_tpo_session(
    highs: npt.ArrayLike,
    lows: npt.ArrayLike,
    *,
    tick_size: float,
    value_area_fraction: float = 0.70,
    initial_balance_brackets: int = 2,
) -> TPOSession:
    """Build a full session read: profile, letter grid, IB, range extension,
    single prints, poor high/low, and a balanced-vs-directional heuristic.

    ``initial_balance_brackets`` counts the number of *leading* brackets that
    make up the initial balance (conventionally the first hour, i.e. the
    first two 30-minute brackets).
    """
    highs = np.asarray(highs, dtype=np.float64)
    lows = np.asarray(lows, dtype=np.float64)
    _validate_brackets(highs, lows, tick_size)
    if not 1 <= initial_balance_brackets <= highs.size:
        raise ValueError(
            "initial_balance_brackets must be between 1 and the bracket count"
        )

    profile = calculate_tpo_profile(
        highs, lows, tick_size=tick_size, value_area_fraction=value_area_fraction
    )
    letter_grid = build_letter_grid(highs, lows, tick_size=tick_size)

    session_high = float(highs.max())
    session_low = float(lows.min())
    ib_high = float(highs[:initial_balance_brackets].max())
    ib_low = float(lows[:initial_balance_brackets].min())

    range_extension_up = max(0.0, session_high - ib_high)
    range_extension_down = max(0.0, ib_low - session_low)

    single_prints = profile.prices[profile.counts == 1]

    poor_high = bool(profile.counts[-1] > 1)
    poor_low = bool(profile.counts[0] > 1)

    total_range = session_high - session_low
    value_area_width = profile.vah - profile.val
    # Heuristic, not a formal test: a value area spanning most of the day's
    # range implies two-way, rotational (balanced) trade; a narrow value
    # area relative to the full range implies a trending (directional) day.
    is_balanced = (value_area_width / total_range) >= 0.5 if total_range > 0 else True

    return TPOSession(
        profile=profile,
        letter_grid=letter_grid,
        session_high=session_high,
        session_low=session_low,
        initial_balance_high=ib_high,
        initial_balance_low=ib_low,
        range_extension_up=range_extension_up,
        range_extension_down=range_extension_down,
        single_prints=single_prints,
        poor_high=poor_high,
        poor_low=poor_low,
        is_balanced=is_balanced,
    )
