"""Tests for the rule-based next-session bias, hand-verified against fixed
session shapes built directly through tpo_profile.build_tpo_session.

Three fixed bracket shapes (tick_size=1.0, initial_balance_brackets=2):

SHAPE_1 (POC=101, VAH=102, VAL=100, balanced, range 100-103):
    A: low=100 high=102   B: low=101 high=103   C: low=100 high=101

SHAPE_2 (SHAPE_1 shifted +3: POC=104, VAH=105, VAL=103, balanced):
    A: low=103 high=105   B: low=104 high=106   C: low=103 high=104

SHAPE_3_UP (POC=107, VAH=110, VAL=106, balanced, range extends UP only):
    A: low=106 high=108   B: low=107 high=109   C: low=109 high=111
    IB (A,B) = [106,109]; session range [106,111] -> ext_up=+2, ext_down=0.

SHAPE_3_DOWN (POC=105, VAH=108, VAL=104, balanced, range extends DOWN only):
    A: low=106 high=108   B: low=105 high=107   C: low=103 high=105
    IB (A,B) = [105,108]; session range [103,108] -> ext_up=0, ext_down=+2.

DIRECTIONAL (POC=100, VAH=101, VAL=100, NOT balanced - VA width 1 / range 11):
    A: low=100 high=101   B: low=100 high=101
    C: low=100 high=101   D: low=100 high=101   E: low=110 high=111
"""

import numpy as np
import pytest

from bloomberg_terminal_analysis.session_bias import SessionRecord, compute_session_bias
from bloomberg_terminal_analysis.tpo_profile import build_tpo_session

TICK = 1.0


def _record(
    date: str, highs: list[float], lows: list[float], *, close: float
) -> SessionRecord:
    session = build_tpo_session(
        np.array(highs), np.array(lows), tick_size=TICK, initial_balance_brackets=2
    )
    return SessionRecord(date=date, session=session, close=close)


SHAPE_1 = ([102.0, 103.0, 101.0], [100.0, 101.0, 100.0])
SHAPE_2 = ([105.0, 106.0, 104.0], [103.0, 104.0, 103.0])
SHAPE_3_UP = ([108.0, 109.0, 111.0], [106.0, 107.0, 109.0])
SHAPE_3_DOWN = ([108.0, 107.0, 105.0], [106.0, 105.0, 103.0])
DIRECTIONAL = ([101.0, 101.0, 101.0, 101.0, 111.0], [100.0, 100.0, 100.0, 100.0, 110.0])


def test_compute_session_bias_bullish_case() -> None:
    records = [
        _record("d0", *SHAPE_1, close=101.5),
        _record("d1", *SHAPE_2, close=104.5),
        # latest close (110) is above d1's VAH (105); range extends up only.
        _record("d2", *SHAPE_3_UP, close=110.0),
    ]

    bias = compute_session_bias(records)

    assert bias.score == 3
    assert bias.label == "Bullish"
    assert bias.regime == "Rotational"  # all three shapes are balanced
    assert len(bias.rules) == 3
    assert "higher" in bias.rules[0]
    assert "above prior VAH" in bias.rules[1]
    assert "extended up" in bias.rules[2]


def test_compute_session_bias_bearish_case() -> None:
    records = [
        _record("d0", *SHAPE_3_UP, close=107.5),
        _record("d1", *SHAPE_2, close=104.5),
        # latest close (99) is below d1's VAL (103); range extends down only.
        _record("d2", *SHAPE_3_DOWN, close=99.0),
    ]

    bias = compute_session_bias(records)

    assert bias.score == -3
    assert bias.label == "Bearish"
    assert bias.regime == "Rotational"
    assert "lower" in bias.rules[0]
    assert "below prior VAL" in bias.rules[1]
    assert "extended down" in bias.rules[2]


def test_compute_session_bias_regime_reflects_directional_fraction() -> None:
    records = [
        _record("d0", *DIRECTIONAL, close=110.5),
        _record("d1", *DIRECTIONAL, close=110.5),
        _record("d2", *SHAPE_1, close=101.5),
    ]

    bias = compute_session_bias(records)

    assert bias.directional_sessions == 2
    assert bias.total_sessions == 3
    assert bias.regime == "Trending"


def test_compute_session_bias_requires_at_least_two_sessions() -> None:
    with pytest.raises(ValueError):
        compute_session_bias([_record("d0", *SHAPE_1, close=101.5)])
