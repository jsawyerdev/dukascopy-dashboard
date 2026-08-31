from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from commodity_feature_backtest.backtest import (
    format_summary,
    run_backtest,
    write_report_outputs,
)
from commodity_feature_backtest.dukascopy import (
    DEFAULT_INTERVAL,
    INSTRUMENTS,
    CandleData,
    load_or_fetch_candles,
    parse_utc,
)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    project_root = Path(__file__).resolve().parents[2]
    cache_dir = resolve_path(project_root, args.cache_dir)
    output_dir = resolve_path(project_root, args.output_dir)
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    interval = interval_from_minutes(args.bar_minutes)
    symbols = parse_symbols(args.symbols)

    candles_by_symbol: dict[str, CandleData] = {}
    skipped: list[str] = []
    for symbol in symbols:
        try:
            candles = load_or_fetch_candles(
                symbol,
                start=start,
                end=end,
                cache_dir=cache_dir,
                interval=interval,
                timeout=args.timeout,
            )
        except Exception:
            logging.exception("failed to load Dukascopy candles for %s", symbol)
            skipped.append(symbol)
            continue
        if candles.size < args.window + 2:
            logging.warning(
                "skipping %s because it has %s candles; need at least %s",
                symbol,
                candles.size,
                args.window + 2,
            )
            skipped.append(symbol)
            continue
        candles_by_symbol[candles.symbol] = candles

    if not candles_by_symbol:
        raise SystemExit("no usable Dukascopy candle data was loaded")

    metrics, evaluations = run_backtest(
        candles_by_symbol,
        window=args.window,
        dc_threshold=args.dc_threshold,
        bar_minutes=args.bar_minutes,
        cost_bps=args.cost_bps,
    )
    write_report_outputs(output_dir, metrics, evaluations)
    summary = format_summary(
        metrics,
        start=start.isoformat(),
        end=end.isoformat(),
        bar_minutes=args.bar_minutes,
        cost_bps=args.cost_bps,
        skipped_symbols=skipped,
    )
    (output_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    sys.stdout.write(summary + "\n")
    sys.stdout.write(f"\nOutputs written to: {output_dir}\n")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest causal NumPy commodity features with Dukascopy candles."
    )
    parser.add_argument("--start", default="2024-01-03", help="UTC start date/time")
    parser.add_argument("--end", default="2024-01-10", help="UTC end date/time")
    parser.add_argument(
        "--symbols",
        default=",".join(INSTRUMENTS),
        help="Comma-separated aliases or Dukascopy instruments",
    )
    parser.add_argument(
        "--bar-minutes", type=int, default=5, choices=[1, 5, 15, 30, 60]
    )
    parser.add_argument(
        "--window", type=int, default=72, help="Rolling feature window in bars"
    )
    parser.add_argument(
        "--dc-threshold",
        type=float,
        default=0.001,
        help="Directional-change threshold as a decimal return",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=0.5,
        help="Cost charged per position change, in basis points",
    )
    parser.add_argument(
        "--timeout", type=float, default=20.0, help="HTTP timeout in seconds"
    )
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def parse_symbols(value: str) -> list[str]:
    symbols = [item.strip() for item in value.split(",") if item.strip()]
    if not symbols:
        raise ValueError("at least one symbol is required")
    return symbols


def interval_from_minutes(minutes: int) -> str:
    if minutes == 60:
        return "1HOUR"
    interval = f"{minutes}MIN"
    if interval == DEFAULT_INTERVAL or minutes in {1, 15, 30}:
        return interval
    raise ValueError(f"unsupported bar size: {minutes}")


def resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def configure_logging(*, verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


if __name__ == "__main__":
    raise SystemExit(main())
