"""Tests for swing-point and drawdown analysis."""

import numpy as np
import pytest

from bloomberg_terminal_analysis.price_analysis import analyze_price_structure


def _v_shape() -> np.ndarray:
    # Peak of 100 at index 0, trough of 90 at index 9, then a recovery to 110.
    down = np.linspace(100.0, 90.0, 10)
    up = np.linspace(90.0, 110.0, 16)[1:]
    return np.concatenate([down, up])


def test_analyze_price_structure_finds_known_trough_and_drawdown() -> None:
    prices = _v_shape()

    result = analyze_price_structure(prices, swing_order=3)

    assert 9 in result.swing_low_idx.tolist()
    assert result.max_drawdown_trough_idx == 9
    assert result.max_drawdown_peak_idx == 0
    assert result.max_drawdown == pytest.approx(-0.10)
    assert result.drawdown[9] == pytest.approx(-0.10)
    assert np.all(result.drawdown <= 0.0)


def test_analyze_price_structure_flat_series_has_zero_drawdown() -> None:
    prices = np.full(20, 50.0)
    result = analyze_price_structure(prices, swing_order=2)
    assert result.max_drawdown == pytest.approx(0.0)
    # Strict comparators: a flat series has no point strictly exceeding its
    # neighbors, so it must not be flagged as every swing high AND low.
    assert result.swing_high_idx.size == 0
    assert result.swing_low_idx.size == 0


@pytest.mark.parametrize(
    ("prices", "swing_order"),
    [
        (np.array([1.0, 2.0, 3.0]), 5),  # too short for the requested order
        (np.array([1.0, float("nan"), 3.0, 4.0, 5.0]), 1),
        (np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0),  # order must be >= 1
        (np.array([1.0, 0.0, 2.0, 3.0, 4.0]), 1),  # non-positive price
    ],
)
def test_analyze_price_structure_rejects_invalid_input(
    prices: np.ndarray, swing_order: int
) -> None:
    with pytest.raises(ValueError):
        analyze_price_structure(prices, swing_order=swing_order)
