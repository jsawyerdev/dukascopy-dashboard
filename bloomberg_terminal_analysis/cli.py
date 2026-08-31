"""CLI entry point: fetch market data, run the analysis, render the dashboard."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from rich.highlighter import NullHighlighter
from rich.logging import RichHandler

from . import dashboard, data, price_analysis, regression, session_bias
from .config import CANONICAL_PAIRS, DEFAULT_TICK_SIZES, INSTRUMENTS, INTRADAY_INTERVALS

logger = logging.getLogger(__name__)

# Bias label -> rich color name, reused for both the bias log line and the
# section separator so a scan down an --all run's output shows at a glance
# which instruments came back bullish/bearish/neutral.
_BIAS_COLOR = {"Bullish": "green", "Bearish": "red", "Neutral / Balanced": "yellow"}


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                markup=True,
                highlighter=NullHighlighter(),
                rich_tracebacks=True,
                show_path=False,
                log_time_format="[%X]",
            )
        ],
    )
    # dukascopy_python logs one "current timestamp" line per internal fetch
    # page; harmless but drowns out this project's own log lines on a
    # multi-year pull. WARNING still surfaces anything that matters.
    logging.getLogger("DUKASCRIPT").setLevel(logging.WARNING)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--security",
        default="gold",
        choices=sorted(INSTRUMENTS),
        help="instrument to analyze",
    )
    parser.add_argument(
        "--benchmark",
        default="silver",
        choices=sorted(INSTRUMENTS),
        help="instrument to regress --security against",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "run all four canonical pairs in one pass "
            f"({', '.join(f'{s}/{b}' for s, b in CANONICAL_PAIRS)}), "
            "ignoring --security/--benchmark/--output"
        ),
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="bypass the local cache and force a fresh fetch from Dukascopy",
    )
    parser.add_argument(
        "--daily-lookback-days",
        type=int,
        default=730,
        help="daily history window, in days",
    )
    parser.add_argument(
        "--intraday-lookback-days",
        type=int,
        default=12,
        help="intraday history window, in days (must comfortably cover --bias-sessions)",
    )
    parser.add_argument(
        "--bias-sessions",
        type=int,
        default=5,
        help="number of recent complete sessions used for the next-session bias",
    )
    parser.add_argument(
        "--intraday-interval",
        default="30m",
        choices=sorted(INTRADAY_INTERVALS),
        help="TPO bracket size",
    )
    parser.add_argument(
        "--tpo-tick-size",
        type=float,
        default=None,
        help="TPO price bin size (default: a per-instrument value calibrated for legibility)",
    )
    parser.add_argument("--value-area-fraction", type=float, default=0.70)
    parser.add_argument("--initial-balance-brackets", type=int, default=2)
    parser.add_argument(
        "--swing-order",
        type=int,
        default=5,
        help="bars on each side for a swing high/low",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="output PNG path (default: output/<security>_<session>.png; incompatible with --all)",
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    args = parser.parse_args(argv)
    if args.all and args.output:
        parser.error(
            "--output cannot be used with --all (each pair gets its own default path)"
        )
    return args


def run_one(security: str, benchmark: str, args: argparse.Namespace) -> Path:
    """Fetch data, run the analysis, and save one dashboard. Returns its path."""
    tick_size = args.tpo_tick_size
    if tick_size is None:
        tick_size = DEFAULT_TICK_SIZES[security]

    daily = data.fetch_daily_history(
        security, lookback_days=args.daily_lookback_days, force_refresh=args.refresh
    )
    benchmark_daily = data.fetch_daily_history(
        benchmark, lookback_days=args.daily_lookback_days, force_refresh=args.refresh
    )
    merged = data.align_close_prices(daily, benchmark_daily)

    security_returns = regression.compute_returns(merged["security_close"].to_numpy())
    benchmark_returns = regression.compute_returns(merged["benchmark_close"].to_numpy())
    reg = regression.calculate_regression(security_returns, benchmark_returns)
    logger.info(
        "regression: beta=%.3f alpha=%.5f r2=%.3f n=%d",
        reg.beta,
        reg.alpha,
        reg.r_squared,
        reg.x.size,
    )

    pa = price_analysis.analyze_price_structure(
        daily["Close"].to_numpy(), swing_order=args.swing_order
    )
    logger.info(
        "price structure: %d swing highs, %d swing lows, max drawdown %.2f%%",
        pa.swing_high_idx.size,
        pa.swing_low_idx.size,
        pa.max_drawdown * 100,
    )

    interval, bracket_label = INTRADAY_INTERVALS[args.intraday_interval]
    intraday = data.fetch_intraday_history(
        security,
        lookback_days=args.intraday_lookback_days,
        interval=interval,
        force_refresh=args.refresh,
    )
    sessions = data.split_into_sessions(intraday, max_sessions=args.bias_sessions)
    session_records = session_bias.build_session_records(
        sessions,
        tick_size=tick_size,
        value_area_fraction=args.value_area_fraction,
        initial_balance_brackets=args.initial_balance_brackets,
    )
    bias = session_bias.compute_session_bias(session_records)
    bias_color = _BIAS_COLOR.get(bias.label, "yellow")
    logger.info(
        "session bias: [bold %s]%s (score=%+d)[/bold %s], regime=%s (%d/%d directional)",
        bias_color,
        bias.label,
        bias.score,
        bias_color,
        bias.regime,
        bias.directional_sessions,
        bias.total_sessions,
    )
    for rule in bias.rules:
        logger.info("  - %s", rule)

    session_date, session_bars = sessions[-1]
    tpo_session = session_records[-1].session
    tpo_highs = session_bars["High"].to_numpy()
    tpo_lows = session_bars["Low"].to_numpy()
    logger.info(
        "TPO session %s: POC=%.4g VAH=%.4g VAL=%.4g achieved=%.0f%%",
        session_date,
        tpo_session.profile.poc,
        tpo_session.profile.vah,
        tpo_session.profile.val,
        tpo_session.profile.achieved_fraction * 100,
    )

    fig = dashboard.render_dashboard(
        security=security,
        benchmark=benchmark,
        daily=daily,
        merged=merged,
        price_analysis=pa,
        regression=reg,
        tpo_session=tpo_session,
        tpo_highs=tpo_highs,
        tpo_lows=tpo_lows,
        tpo_tick_size=tick_size,
        tpo_session_date=session_date,
        tpo_bracket_label=bracket_label,
        value_area_fraction=args.value_area_fraction,
        initial_balance_brackets=args.initial_balance_brackets,
        session_bias=bias,
    )

    output_path = (
        Path(args.output)
        if args.output
        else Path("output") / f"{security}_{session_date}.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard.save_dashboard(fig, str(output_path))
    logger.info("dashboard saved to %s", output_path)
    return output_path


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_logging(args.log_level)

    pairs = CANONICAL_PAIRS if args.all else [(args.security, args.benchmark)]
    saved: list[Path] = []
    failed: list[tuple[str, str, Exception]] = []
    for security, benchmark in pairs:
        logger.info(
            "[bold #FF9900]=== %s vs %s ===[/bold #FF9900]", security, benchmark
        )
        try:
            saved.append(run_one(security, benchmark, args))
        except Exception as exc:  # noqa: BLE001 - continue the batch, report at the end
            logger.error("failed: %s vs %s: %s", security, benchmark, exc)
            failed.append((security, benchmark, exc))

    if len(pairs) > 1:
        failed_color = "red" if failed else "dim"
        logger.info(
            "done: [bold green]%d saved[/bold green], [bold %s]%d failed[/bold %s]",
            len(saved),
            failed_color,
            len(failed),
            failed_color,
        )
    if failed and not saved:
        raise failed[0][2]


if __name__ == "__main__":
    main()
