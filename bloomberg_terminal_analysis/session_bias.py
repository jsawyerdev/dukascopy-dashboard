"""Rule-based next-session bias from recent TPO session structure.

This is not a validated trading signal - it is a codified version of
classical Market Profile "day type" reasoning (POC migration, value-area
acceptance/rejection, initial-balance range-extension direction) turned
into a directional score and a trending/rotational regime read, with every
firing rule listed so the reasoning is visible, not just the verdict.

Each of the three rules casts one vote in {-1, 0, +1}; the summed score
maps to a label. Separately, the fraction of recent sessions that were
directional (vs. balanced) sets a regime read, since that changes how the
bias should be interpreted: a directional bias in a trending regime is a
continuation read, the same bias in a rotational regime is weaker evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .tpo_profile import TPOSession, build_tpo_session

_BULLISH_THRESHOLD = 2
_BEARISH_THRESHOLD = -2
_TRENDING_FRACTION = 0.6
_ROTATIONAL_FRACTION = 0.4


@dataclass(frozen=True)
class SessionRecord:
    """One session's TPO profile plus its close, for cross-session rules."""

    date: str
    session: TPOSession
    close: float


@dataclass(frozen=True)
class SessionBias:
    """Next-session directional bias and regime, with the rules that fired."""

    score: int
    label: str
    regime: str
    directional_sessions: int
    total_sessions: int
    rules: list[str]


def build_session_records(
    sessions: list[tuple[str, pd.DataFrame]],
    *,
    tick_size: float,
    value_area_fraction: float = 0.70,
    initial_balance_brackets: int = 2,
) -> list[SessionRecord]:
    """Build a TPOSession for each (date, bars) pair from split_into_sessions."""
    records = []
    for date, bars in sessions:
        tpo_session = build_tpo_session(
            bars["High"].to_numpy(),
            bars["Low"].to_numpy(),
            tick_size=tick_size,
            value_area_fraction=value_area_fraction,
            initial_balance_brackets=initial_balance_brackets,
        )
        records.append(
            SessionRecord(
                date=date,
                session=tpo_session,
                close=float(bars["Close"].iloc[-1]),
            )
        )
    return records


def compute_session_bias(records: list[SessionRecord]) -> SessionBias:
    """Score the next session's directional bias from recent session structure.

    Requires at least 2 chronologically-ordered sessions (oldest first).
    """
    if len(records) < 2:
        raise ValueError("at least 2 sessions are required to compute a bias")

    rules: list[str] = []
    score = 0

    # Rule 1: POC migration trend across all available sessions.
    pocs = np.array([r.session.profile.poc for r in records])
    slope = float(np.polyfit(np.arange(pocs.size), pocs, 1)[0])
    if slope > 0:
        score += 1
        rules.append(
            f"POC migrating higher across {pocs.size} sessions ({slope:+.4g}/session)"
        )
    elif slope < 0:
        score -= 1
        rules.append(
            f"POC migrating lower across {pocs.size} sessions ({slope:+.4g}/session)"
        )
    else:
        rules.append(f"POC flat across {pocs.size} sessions")

    # Rule 2: latest session's close vs the prior session's value area.
    latest, prior = records[-1], records[-2]
    if latest.close > prior.session.profile.vah:
        score += 1
        rules.append(
            f"Closed {latest.close:.4g} above prior VAH {prior.session.profile.vah:.4g} "
            "- value migrating up"
        )
    elif latest.close < prior.session.profile.val:
        score -= 1
        rules.append(
            f"Closed {latest.close:.4g} below prior VAL {prior.session.profile.val:.4g} "
            "- value migrating down"
        )
    else:
        rules.append(
            f"Closed {latest.close:.4g} inside prior value area - balance/rotation"
        )

    # Rule 3: latest session's own initial-balance range-extension direction.
    up, down = latest.session.range_extension_up, latest.session.range_extension_down
    if up > 0 and down == 0:
        score += 1
        rules.append(f"Range extended up +{up:.4g} with no downside extension")
    elif down > 0 and up == 0:
        score -= 1
        rules.append(f"Range extended down -{down:.4g} with no upside extension")
    else:
        rules.append(
            "No one-sided initial-balance range extension in the latest session"
        )

    if score >= _BULLISH_THRESHOLD:
        label = "Bullish"
    elif score <= _BEARISH_THRESHOLD:
        label = "Bearish"
    else:
        label = "Neutral / Balanced"

    directional_sessions = sum(1 for r in records if not r.session.is_balanced)
    total = len(records)
    fraction = directional_sessions / total
    if fraction >= _TRENDING_FRACTION:
        regime = "Trending"
    elif fraction <= _ROTATIONAL_FRACTION:
        regime = "Rotational"
    else:
        regime = "Mixed"

    return SessionBias(
        score=score,
        label=label,
        regime=regime,
        directional_sessions=directional_sessions,
        total_sessions=total,
        rules=rules,
    )
