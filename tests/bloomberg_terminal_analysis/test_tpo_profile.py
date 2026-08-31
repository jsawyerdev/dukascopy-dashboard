"""Tests for TPO profile construction, hand-verified against a fixed example.

Fixture brackets (tick_size=1.0), labeled A-E in time order:
    A: low=100 high=102
    B: low=101 high=103
    C: low=100 high=101
    D: low=102 high=104
    E: low=101 high=102

Hand-computed TPO counts per price level:
    100 -> A,C          -> 2
    101 -> A,B,C,E      -> 4
    102 -> A,B,D,E      -> 4
    103 -> B,D          -> 2
    104 -> D             -> 1
Total = 13. POC ties at 101/102; argmax picks the first, 101.
Value-area expansion (target = 0.70 * 13 = 9.1):
    start at 101 (4) -> add 102 (4) = 8 -> tie between 100(2) and 103(2):
    both are added together as one expansion step (the standard TPO
    tie-break), giving 8 + 2 + 2 = 12 >= 9.1.
Final: POC=101, VAH=103, VAL=100, achieved=12/13.
"""

import numpy as np
import pytest

from bloomberg_terminal_analysis.tpo_profile import (
    build_letter_grid,
    build_tpo_session,
    calculate_tpo_profile,
)

HIGHS = np.array([102.0, 103.0, 101.0, 104.0, 102.0])
LOWS = np.array([100.0, 101.0, 100.0, 102.0, 101.0])


def test_profile_matches_hand_computed_example() -> None:
    profile = calculate_tpo_profile(
        HIGHS, LOWS, tick_size=1.0, value_area_fraction=0.70
    )

    assert profile.prices.tolist() == [100.0, 101.0, 102.0, 103.0, 104.0]
    assert profile.counts.tolist() == [2, 4, 4, 2, 1]
    assert profile.poc == 101.0
    assert profile.vah == 103.0
    assert profile.val == 100.0
    assert profile.achieved_fraction == pytest.approx(12 / 13)


def test_letter_grid_matches_hand_computed_example() -> None:
    grid = build_letter_grid(HIGHS, LOWS, tick_size=1.0)
    assert grid == {
        100.0: "AC",
        101.0: "ABCE",
        102.0: "ABDE",
        103.0: "BD",
        104.0: "D",
    }


def test_session_derived_fields_match_hand_computed_example() -> None:
    session = build_tpo_session(
        HIGHS, LOWS, tick_size=1.0, value_area_fraction=0.70, initial_balance_brackets=2
    )

    assert session.session_high == 104.0
    assert session.session_low == 100.0
    assert session.initial_balance_high == 103.0
    assert session.initial_balance_low == 100.0
    assert session.range_extension_up == pytest.approx(1.0)
    assert session.range_extension_down == pytest.approx(0.0)
    assert session.single_prints.tolist() == [104.0]
    assert session.poor_high is False
    assert session.poor_low is True
    assert session.is_balanced is True


@pytest.mark.parametrize(
    ("highs", "lows", "tick_size", "kwargs"),
    [
        ([1.0], [], 1.0, {}),
        ([1.0, 0.5], [2.0, 0.4], 1.0, {}),  # high < low
        ([1.0], [0.0], 0.0, {}),  # non-positive tick size
        ([1.0], [0.0], float("inf"), {}),  # non-finite tick size
        ([1.0, 2.0], [0.0, 1.0], 1.0, {"value_area_fraction": 0.0}),
        ([float("nan")], [0.0], 1.0, {}),
    ],
)
def test_calculate_tpo_profile_rejects_invalid_input(
    highs: list[float], lows: list[float], tick_size: float, kwargs: dict[str, float]
) -> None:
    with pytest.raises(ValueError):
        calculate_tpo_profile(highs, lows, tick_size=tick_size, **kwargs)


def test_calculate_tpo_profile_handles_tick_boundary_without_float_noise() -> None:
    # 0.3 / 0.1 == 2.9999999999999996 in float64; a naive floor/ceil would
    # split this single bracket across two price levels instead of one.
    profile = calculate_tpo_profile([0.3], [0.3], tick_size=0.1)
    assert profile.prices.tolist() == [0.3]
    assert profile.counts.tolist() == [1]


def test_build_tpo_session_rejects_out_of_range_initial_balance() -> None:
    with pytest.raises(ValueError):
        build_tpo_session(HIGHS, LOWS, tick_size=1.0, initial_balance_brackets=0)
    with pytest.raises(ValueError):
        build_tpo_session(
            HIGHS, LOWS, tick_size=1.0, initial_balance_brackets=HIGHS.size + 1
        )
