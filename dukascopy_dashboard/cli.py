# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Standalone entrypoint: update persisted Dukascopy data, compute features, plot."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import fetcher, indicators, plotting
from .config import INSTRUMENTS, FeatureWindows
from .features import compute

logger = logging.getLogger(__name__)


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instruments",
        type=str,
        default=",".join(INSTRUMENTS),
        help=f"Comma-separated subset of {list(INSTRUMENTS)} (default: all).",
    )
    parser.add_argument("--lookback-hours", type=int, default=24)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--window-vol", type=int, default=20)
    parser.add_argument("--window-atr", type=int, default=14)
    parser.add_argument("--window-autocorr", type=int, default=30)
    parser.add_argument("--autocorr-lag", type=int, default=1)
    parser.add_argument(
        "--show", action="store_true", help="Display each figure interactively."
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)

    labels = [label.strip() for label in args.instruments.split(",") if label.strip()]
    unknown = [label for label in labels if label not in INSTRUMENTS]
    if unknown:
        raise SystemExit(
            f"unknown instrument(s) {unknown}; choose from {list(INSTRUMENTS)}"
        )

    windows = FeatureWindows(
        volatility=args.window_vol,
        atr=args.window_atr,
        vol_of_vol=args.window_vol,
        trend_efficiency=args.window_vol,
        autocorr=args.window_autocorr,
        autocorr_lag=args.autocorr_lag,
    )

    for label in labels:
        instrument = INSTRUMENTS[label]
        history = fetcher.update_instrument(
            args.data_dir, label, instrument, args.lookback_hours
        )
        if history.empty:
            logger.warning("%s: no data available, skipping plot", label)
            continue

        featured = compute(history, windows)
        featured = indicators.compute(featured, windows)
        window_df = fetcher.latest_window(featured, args.lookback_hours)
        plotting.plot_instrument(label, window_df, args.output_dir, show=args.show)


if __name__ == "__main__":
    main()
