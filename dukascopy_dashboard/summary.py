# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Read-only JSON snapshot wrapper: no fetching, no fitting.

Reads whatever the main CLI (`dukascopy_dashboard.cli`) and the regime CLI
(`dukascopy_dashboard.regime.cli`) have already produced on disk and emits
one machine-readable snapshot per instrument -- latest price bar, latest
regime assignment, and the fitted model's metadata -- each timestamped and
aged relative to the moment this script runs, not the moment the data was
fetched or fit. Run the other two CLIs first (or on a schedule); this only
reports their last output.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from . import storage
from .config import INSTRUMENTS

logger = logging.getLogger(__name__)


def _age_seconds(timestamp: pd.Timestamp, now: datetime) -> float:
    return (now - timestamp.to_pydatetime()).total_seconds()


def _human_age(seconds: float) -> str:
    if seconds < 0:
        return "in the future (clock skew)"
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m ago"
    if minutes:
        return f"{minutes}m {sec}s ago"
    return f"{sec}s ago"


def _price_snapshot(
    data_dir: Path, instrument: str, now: datetime
) -> dict[str, Any] | None:
    """Latest persisted 1-minute bar, or None if nothing has been fetched yet."""
    history = storage.load(data_dir, instrument)
    if history.empty:
        return None
    last = history.iloc[-1]
    timestamp = history.index[-1]
    age = _age_seconds(timestamp, now)
    return {
        "bar_timestamp": timestamp.isoformat(),
        "age_seconds": round(age, 1),
        "age_human": _human_age(age),
        "open": float(last["open"]),
        "high": float(last["high"]),
        "low": float(last["low"]),
        "close": float(last["close"]),
        "volume": float(last["volume"]),
    }


def _regime_snapshot(
    output_dir: Path, instrument: str, now: datetime
) -> dict[str, Any] | None:
    """Latest regime row plus the fitted model's metadata, or None if the
    regime CLI hasn't been run for this instrument yet."""
    csv_path = output_dir / f"{instrument}_regimes.csv"
    if not csv_path.exists():
        return None
    regimes = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    if regimes.empty:
        return None
    last = regimes.iloc[-1]
    timestamp = regimes.index[-1]
    age = _age_seconds(timestamp, now)

    meta_path = output_dir / f"{instrument}_regime_meta.json"
    model_meta = json.loads(meta_path.read_text()) if meta_path.exists() else None

    return {
        "bar_timestamp": timestamp.isoformat(),
        "age_seconds": round(age, 1),
        "age_human": _human_age(age),
        "label": str(last["label"]),
        "state": int(last["state"]),
        "filtered_label": str(last["filtered_label"]),
        "filtered_state": int(last["filtered_state"]),
        "novel_regime_candidate": bool(last["novel_regime_candidate"]),
        "emission_neg_log_density": round(float(last["emission_neg_log_density"]), 4),
        "split": str(last["split"]),
        "model": model_meta,
    }


def _artifact_paths(output_dir: Path, instrument: str) -> dict[str, str]:
    return {
        "overlay_png": str(output_dir / f"{instrument}.png"),
        "regime_timeline_png": str(output_dir / f"{instrument}_regime_timeline.png"),
        "regimes_csv": str(output_dir / f"{instrument}_regimes.csv"),
    }


def build_summary(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Assemble the full JSON-serializable snapshot for every configured instrument."""
    now = datetime.now(UTC)
    return {
        "generated_at": now.isoformat(),
        "instruments": {
            instrument: {
                "price": _price_snapshot(data_dir, instrument, now),
                "regime": _regime_snapshot(output_dir, instrument, now),
                "artifacts": _artifact_paths(output_dir, instrument),
            }
            for instrument in INSTRUMENTS
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument(
        "--write",
        type=Path,
        default=None,
        help="Also write the JSON to this path, in addition to stdout.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = json.dumps(build_summary(args.data_dir, args.output_dir), indent=2)
    print(text)
    if args.write:
        args.write.write_text(text)
        logger.info("wrote %s", args.write)


if __name__ == "__main__":
    main()
