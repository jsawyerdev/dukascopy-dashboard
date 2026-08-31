# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Standalone entrypoint: fit the regime detector against persisted Dukascopy data.

Run `python -m dukascopy_dashboard.cli` first (or alongside) to populate/update
data/<instrument>.parquet -- this command only reads what's already persisted,
it does not fetch.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..config import INSTRUMENTS, FeatureWindows
from . import pipeline
from .pipeline import DEFAULT_RESAMPLE_RULE

logger = logging.getLogger(__name__)


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruments", type=str, default=",".join(INSTRUMENTS))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--min-states", type=int, default=2)
    parser.add_argument("--max-states", type=int, default=6)
    parser.add_argument(
        "--resample",
        type=str,
        default=DEFAULT_RESAMPLE_RULE,
        help="Bar size to resample persisted 1-minute data to before fitting "
        "(pandas offset alias, e.g. '15min') -- reduces microstructure noise "
        "at the cost of fewer bars; needs a few days of accumulated history "
        "before it has enough bars to fit anything. Default: fit on raw "
        "1-minute bars.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)

    labels_arg = [
        label.strip() for label in args.instruments.split(",") if label.strip()
    ]
    unknown = [label for label in labels_arg if label not in INSTRUMENTS]
    if unknown:
        raise SystemExit(
            f"unknown instrument(s) {unknown}; choose from {list(INSTRUMENTS)}"
        )

    windows = FeatureWindows()
    for instrument in labels_arg:
        pipeline.run(
            instrument,
            args.data_dir,
            args.output_dir,
            windows,
            seed=args.seed,
            train_frac=args.train_frac,
            min_states=args.min_states,
            max_states=args.max_states,
            resample_rule=args.resample,
        )


if __name__ == "__main__":
    main()
