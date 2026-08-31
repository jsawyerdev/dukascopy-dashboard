# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Post-hoc, per-instrument naming of the HMM's discovered (unordered) states.

The HMM finds the states from price data alone; this module only describes
what it found, using each state's own feature statistics -- it never tells
the model what to find, and a state that doesn't fit any named archetype
gets an honest fallback label instead of being forced into one.

Every regime label is built from three independent axes, each mapping to a
specific, checkable real-world market concept:

direction   -- net price progress over the state's bars: persistent buying
               (uptrend), persistent selling (downtrend), or no statistically
               distinguishable net progress (sideways). Read from mean
               1-bar log return, tested against that state's own return
               dispersion and sample size (a one-sample z-style check), not
               from the raw sign alone -- a coin-flip-sized average return
               is not "buying pressure."
character   -- whether price *movement* (regardless of direction) persists
               or reverses: trending/persistent (an up-tick tends to be
               followed by another up-tick) vs choppy (an up-tick tends to
               be followed by a down-tick -- lots of back-and-forth, no
               progress banked -- "a lot of fighting"). Read from the Hurst
               exponent: H > 0.5 is persistent/trend-following, H < 0.5 is
               anti-persistent/mean-reverting, H = 0.5 is a pure random
               walk. Cross-checked against the Kaufman trend-efficiency
               ratio (net move / total path length): a real trend should
               show both high Hurst AND high efficiency; if they disagree,
               that's flagged as "mixed" rather than forced to a verdict.
volatility  -- bar-to-bar realised volatility tier (calm/normal/volatile),
               kept as a third, independent qualifier -- a market can trend
               calmly or trend violently, and those are different regimes
               even though direction+character are the same.

Two further tags are explicitly heuristic proxies layered on top, not
validated ground truth:

- "risk_off_proxy" (gold): high realised volatility plus a positive mean
  return, standing in for flight-to-safety. A real risk-off classification
  needs cross-asset signals (VIX, real yields, equities, USD) that this
  OHLC-only pipeline does not have.
- "winter"/"summer" (natgas): read off each state's mean calendar position
  (via the day-of-year sin/cos features), not imposed as a rule. With only
  days of accumulated history this is close to meaningless; it becomes
  informative once the persisted store spans a full year.

IMPORTANT -- the z>1.96 direction check and the Hurst/efficiency character
check are NAMING HEURISTICS, not valid formal hypothesis tests, for two
reasons that don't go away with more careful thresholds: (1) the states
being labeled were themselves selected using these same features, so
testing "is this state's return different from zero" on the data that
defined the state is circular, not an independent test; (2) returns within
an HMM state are autocorrelated and heteroskedastic by construction (that
is the entire premise of using an HMM), which invalidates the iid
assumption the z=1.96 threshold's 5%-significance interpretation relies on.
Hurst is the weaker of the two axes specifically: nolds.hurst_rs on a
100-bar rolling window of 1-minute closes is a noisy, small-sample
estimate, then averaged again per state. Treat every label here as "this is
what the state's own numbers look like," not as a certified statistical
verdict.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CALM = "calm"
NORMAL = "normal"
VOLATILE = "volatile"

UPTREND = "uptrend"
DOWNTREND = "downtrend"
SIDEWAYS = "sideways"

TRENDING = "trending"
CHOPPY = "choppy"
MIXED_CHARACTER = "mixed"

# Hurst exponent thresholds: H=0.5 is the random-walk boundary between
# trend-persistent (>0.5) and mean-reverting/anti-persistent (<0.5) behavior.
# A small dead zone around 0.5 absorbs estimation noise from the rolling
# R/S calculation instead of forcing a coin-flip into either bucket.
HURST_TRENDING_FLOOR = 0.55
HURST_CHOPPY_CEILING = 0.45
TREND_EFFICIENCY_FLOOR = 0.3  # Kaufman ER: net move as a fraction of total path length


def _vol_tier(mean_realised_vol: pd.Series) -> pd.Series:
    n = len(mean_realised_vol)
    if n <= 2:
        is_max = mean_realised_vol == mean_realised_vol.max()
        return pd.Series(
            np.where(is_max, VOLATILE, CALM), index=mean_realised_vol.index
        )
    tiers = pd.qcut(
        mean_realised_vol.rank(method="first"), q=3, labels=[CALM, NORMAL, VOLATILE]
    )
    return tiers.astype(str)


def _direction(mean_return: float, std_return: float, n_bars: int) -> str:
    """Is the average per-bar return distinguishable from zero, given this
    state's own return dispersion and how many bars it has? Uses a
    one-sample z-style statistic (mean / standard error) rather than the
    raw sign, so a state that is merely "slightly positive by chance" over
    a handful of bars is reported as sideways, not as an uptrend."""
    if n_bars < 2 or std_return == 0 or np.isnan(std_return):
        return SIDEWAYS
    standard_error = std_return / np.sqrt(n_bars)
    z = mean_return / standard_error
    if z > 1.96:
        return UPTREND
    if z < -1.96:
        return DOWNTREND
    return SIDEWAYS


def _character(mean_hurst: float, mean_trend_efficiency: float) -> str:
    is_trending_by_hurst = mean_hurst > HURST_TRENDING_FLOOR
    is_choppy_by_hurst = mean_hurst < HURST_CHOPPY_CEILING
    is_efficient = mean_trend_efficiency > TREND_EFFICIENCY_FLOOR
    if is_trending_by_hurst and is_efficient:
        return TRENDING
    if is_choppy_by_hurst and not is_efficient:
        return CHOPPY
    return MIXED_CHARACTER


def _season_tag(day_of_year_sin: float, day_of_year_cos: float) -> str:
    angle = np.arctan2(day_of_year_sin, day_of_year_cos)
    day_of_year = (angle / (2 * np.pi)) % 1.0 * 365.25
    month = int((day_of_year // 30.44) % 12) + 1
    return "winter" if month in {11, 12, 1, 2, 3} else "summer"


def state_stats(
    matrix: pd.DataFrame, states: np.ndarray, n_states: int
) -> pd.DataFrame:
    """Per-state mean of every model feature plus std/count of return,
    indexed by state id 0..n_states-1."""
    grouped = matrix.assign(state=states).groupby("state")
    stats = grouped.mean().reindex(range(n_states))
    stats["return_std"] = grouped["return"].std().reindex(range(n_states))
    stats["n_bars"] = grouped.size().reindex(range(n_states)).fillna(0)
    return stats


def label_states(instrument: str, stats: pd.DataFrame) -> dict[int, str]:
    """Return {state_id: human-readable label} for one instrument's fitted states."""
    vol_tier = _vol_tier(stats["realised_vol"])
    labels: dict[int, str] = {}
    for state in stats.index:
        row = stats.loc[state]
        direction = _direction(row["return"], row["return_std"], int(row["n_bars"]))
        character = _character(row["hurst"], row["trend_efficiency"])
        parts = [instrument, direction, character, vol_tier.loc[state]]

        if instrument == "natgas":
            parts.append(_season_tag(row["day_of_year_sin"], row["day_of_year_cos"]))
        elif instrument == "gold":
            is_risk_off_proxy = vol_tier.loc[state] == VOLATILE and row["return"] > 0
            if is_risk_off_proxy:
                parts.append("risk_off_proxy")

        labels[state] = "_".join(parts)
    return labels
