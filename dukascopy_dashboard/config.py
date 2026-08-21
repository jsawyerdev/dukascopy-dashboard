# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Static configuration: instrument map and default rolling-window sizes."""

from __future__ import annotations

from dataclasses import dataclass

import dukascopy_python
from dukascopy_python import instruments as di

INTERVAL = dukascopy_python.INTERVAL_MIN_1
OFFER_SIDE = dukascopy_python.OFFER_SIDE_BID

# Public label -> Dukascopy instrument constant.
INSTRUMENTS: dict[str, str] = {
    "gold": di.INSTRUMENT_FX_METALS_XAU_USD,
    "silver": di.INSTRUMENT_FX_METALS_XAG_USD,
    "oil": di.INSTRUMENT_CMD_ENERGY_E_LIGHT,
    "natgas": di.INSTRUMENT_CMD_ENERGY_GAS_CMD_USD,
}


@dataclass(frozen=True)
class FeatureWindows:
    """Rolling-window sizes (in bars) used across features.py and indicators.py.

    Periods for fisher/vortex/mass_index/kst reuse the classic default periods
    from their original (daily-chart) definitions, applied here as bar counts
    on 1-minute data rather than days -- an explicit simplification, not a
    claim that these windows are optimal at 1-minute granularity.
    """

    volatility: int = 20
    atr: int = 14
    vol_of_vol: int = 20
    trend_efficiency: int = 20
    autocorr: int = 30
    autocorr_lag: int = 1

    fisher_length: int = 9
    fisher_signal: int = 1
    vortex_length: int = 14
    massi_fast: int = 9
    massi_slow: int = 25
    kst_roc: tuple[int, int, int, int] = (10, 15, 20, 30)
    kst_sma: tuple[int, int, int, int] = (10, 10, 10, 15)
    kst_signal: int = 9
    hurst_window: int = 100
