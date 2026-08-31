"""Static Dukascopy instrument configuration.

Only the four commodities this project analyzes; extend ``INSTRUMENTS`` /
``DEFAULT_TICK_SIZES`` together if another instrument is added.
"""

from __future__ import annotations

import dukascopy_python
from dukascopy_python import instruments as di

# Public label -> Dukascopy instrument constant.
INSTRUMENTS: dict[str, str] = {
    "gold": di.INSTRUMENT_FX_METALS_XAU_USD,
    "silver": di.INSTRUMENT_FX_METALS_XAG_USD,
    "oil": di.INSTRUMENT_CMD_ENERGY_E_LIGHT,
    "natgas": di.INSTRUMENT_CMD_ENERGY_GAS_CMD_USD,
}

# Default TPO price-bin size per instrument, calibrated so a typical day's
# range spans roughly 20-40 bins (gold ~$4600 needs a much coarser tick than
# natgas ~$3). Empirically checked against real Dukascopy 30-minute bars.
DEFAULT_TICK_SIZES: dict[str, float] = {
    "gold": 5.0,
    "silver": 0.1,
    "oil": 0.1,
    "natgas": 0.005,
}

# CLI-facing TPO bracket size -> (dukascopy interval constant, display label).
INTRADAY_INTERVALS: dict[str, tuple[str, str]] = {
    "15m": (dukascopy_python.INTERVAL_MIN_15, "15 min"),
    "30m": (dukascopy_python.INTERVAL_MIN_30, "30 min"),
    "1h": (dukascopy_python.INTERVAL_HOUR_1, "1 hour"),
}

# (security, benchmark) pairs run by `--all`: each instrument analyzed
# against the other member of its own complex (precious metals, energy).
CANONICAL_PAIRS: list[tuple[str, str]] = [
    ("gold", "silver"),
    ("silver", "gold"),
    ("oil", "natgas"),
    ("natgas", "oil"),
]
