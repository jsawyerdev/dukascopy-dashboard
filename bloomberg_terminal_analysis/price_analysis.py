"""Raw price-action structure: local swing highs/lows and drawdown.

No indicator overlay (no moving average, RSI, MACD, etc.) - just trend,
swing structure, and retracement/drawdown, matching a plain price screen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.signal import argrelextrema


@dataclass(frozen=True)
class PriceAnalysis:
    """Swing points and drawdown structure for a price series."""

    swing_high_idx: npt.NDArray[np.intp]
    swing_low_idx: npt.NDArray[np.intp]
    drawdown: npt.NDArray[np.float64]
    max_drawdown: float
    max_drawdown_peak_idx: int
    max_drawdown_trough_idx: int


def analyze_price_structure(
    prices: npt.ArrayLike, *, swing_order: int = 5
) -> PriceAnalysis:
    """Find local swing highs/lows and the running drawdown from a price series.

    ``swing_order`` is the number of bars on each side a point must exceed to
    count as a local extreme (a larger order finds fewer, larger swings).
    """
    prices = np.asarray(prices, dtype=np.float64)
    if prices.ndim != 1:
        raise ValueError("prices must be one-dimensional")
    if prices.size < 2 * swing_order + 1:
        raise ValueError(
            "prices must contain at least 2 * swing_order + 1 observations"
        )
    if not np.all(np.isfinite(prices)):
        raise ValueError("prices must contain only finite values")
    if np.any(prices <= 0):
        raise ValueError("prices must be strictly positive")
    if swing_order < 1:
        raise ValueError("swing_order must be at least 1")

    (swing_high_idx,) = argrelextrema(prices, np.greater, order=swing_order)
    (swing_low_idx,) = argrelextrema(prices, np.less, order=swing_order)

    running_max = np.maximum.accumulate(prices)
    drawdown = (prices - running_max) / running_max

    trough_idx = int(np.argmin(drawdown))
    peak_idx = int(np.argmax(prices[: trough_idx + 1]))

    return PriceAnalysis(
        swing_high_idx=swing_high_idx,
        swing_low_idx=swing_low_idx,
        drawdown=drawdown,
        max_drawdown=float(drawdown[trough_idx]),
        max_drawdown_peak_idx=peak_idx,
        max_drawdown_trough_idx=trough_idx,
    )
