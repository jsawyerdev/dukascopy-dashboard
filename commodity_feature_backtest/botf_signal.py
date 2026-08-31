from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib
import numpy as np

from commodity_feature_backtest.cli import (
    configure_logging,
    interval_from_minutes,
    parse_symbols,
    resolve_path,
)
from commodity_feature_backtest.dukascopy import (
    INSTRUMENTS,
    CandleData,
    load_or_fetch_candles,
    parse_utc,
)
from commodity_feature_backtest.ordinal import (
    bayesian_ordinal_transition_forecast,
    botf_signals,
    ordinal_labels,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class LockedBotfConfig:
    bar_minutes: int = 60
    horizon_bars: int = 1
    dimension: int = 3
    delay: int = 1
    depth: int = 2
    decay: float = 0.995
    probability_threshold: float = 0.60
    entropy_max: float = 1.0
    min_effective_count: float = 10.0
    confidence_threshold: float = 0.0
    min_irreversibility: float = 0.0
    prior: float = 0.5

    @property
    def label(self) -> str:
        return (
            f"{self.bar_minutes}m h{self.horizon_bars} d{self.dimension} "
            f"s{self.depth} l{self.decay:g} p{self.probability_threshold:g} "
            f"H{self.entropy_max:g} n{self.min_effective_count:g} "
            f"c{self.confidence_threshold:g} I{self.min_irreversibility:g}"
        )

    @property
    def state_span_bars(self) -> int:
        return (self.dimension - 1) * self.delay + self.depth

    @property
    def half_life_bars(self) -> float:
        if self.decay == 1.0:
            return float("inf")
        return float(np.log(0.5) / np.log(self.decay))

    @property
    def effective_memory_bars(self) -> float:
        if self.decay == 1.0:
            return float("inf")
        return float(1.0 / (1.0 - self.decay))

    @property
    def minimum_candles(self) -> int:
        return (
            self.state_span_bars + self.horizon_bars + int(self.min_effective_count) + 2
        )


@dataclass(frozen=True)
class BotfSignalRow:
    symbol: str
    instrument: str
    candles: int
    latest_candle_time: datetime
    forecast_time: datetime
    latest_close: float
    pattern: str
    state: str
    probability_up: float
    posterior_direction_confidence: float
    effective_count: float
    transition_entropy: float
    irreversibility: float
    edge: float
    signal: int

    @property
    def signal_label(self) -> str:
        if self.signal > 0:
            return "LONG"
        if self.signal < 0:
            return "SHORT"
        return "HOLD"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    project_root = Path(__file__).resolve().parents[2]
    cache_dir = resolve_path(project_root, args.cache_dir)
    output_dir = resolve_path(project_root, args.output_dir)
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    config = LockedBotfConfig()
    interval = interval_from_minutes(config.bar_minutes)
    symbols = parse_symbols(args.symbols)

    rows: list[BotfSignalRow] = []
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
        if candles.size < config.minimum_candles:
            logging.warning(
                "skipping %s because it has %s candles; need at least %s",
                symbol,
                candles.size,
                config.minimum_candles,
            )
            skipped.append(symbol)
            continue
        rows.append(latest_signal_row(candles, config))

    if not rows:
        raise SystemExit("no usable Dukascopy candle data was loaded")

    write_outputs(output_dir, rows, config, start=start, end=end, skipped=skipped)
    summary = format_summary(rows, config, start=start, end=end, skipped=skipped)
    (output_dir / "botf_signal_summary.txt").write_text(
        summary + "\n", encoding="utf-8"
    )
    sys.stdout.write(summary + "\n")
    sys.stdout.write(f"\nOutputs written to: {output_dir}\n")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate locked 1H Bayesian ordinal transition forecast signals."
    )
    parser.add_argument("--start", default="2026-07-01", help="UTC start date/time")
    parser.add_argument("--end", default="2026-08-28", help="UTC end date/time")
    parser.add_argument(
        "--symbols",
        default=",".join(INSTRUMENTS),
        help="Comma-separated aliases or Dukascopy instruments",
    )
    parser.add_argument(
        "--timeout", type=float, default=20.0, help="HTTP timeout in seconds"
    )
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", default="outputs_botf_signal")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def latest_signal_row(candles: CandleData, config: LockedBotfConfig) -> BotfSignalRow:
    forecast = bayesian_ordinal_transition_forecast(
        candles.close,
        dimension=config.dimension,
        delay=config.delay,
        depth=config.depth,
        horizon=config.horizon_bars,
        decay=config.decay,
        prior=config.prior,
    )
    signal = botf_signals(
        forecast,
        probability_threshold=config.probability_threshold,
        entropy_max=config.entropy_max,
        min_effective_count=config.min_effective_count,
        confidence_threshold=config.confidence_threshold,
        min_irreversibility=config.min_irreversibility,
    )
    index = candles.size - 1
    latest_time = timestamp_ms_to_utc(int(candles.timestamp_ms[index]))
    forecast_time = latest_time + timedelta(
        minutes=config.bar_minutes * config.horizon_bars
    )
    signal_value = int(signal[index]) if np.isfinite(signal[index]) else 0
    return BotfSignalRow(
        symbol=candles.symbol,
        instrument=candles.instrument,
        candles=candles.size,
        latest_candle_time=latest_time,
        forecast_time=forecast_time,
        latest_close=float(candles.close[index]),
        pattern=pattern_label(int(forecast.pattern[index]), config.dimension),
        state=state_label(int(forecast.state[index]), config.dimension, config.depth),
        probability_up=float(forecast.probability_up[index]),
        posterior_direction_confidence=float(
            forecast.posterior_direction_confidence[index]
        ),
        effective_count=float(forecast.effective_count[index]),
        transition_entropy=float(forecast.transition_entropy[index]),
        irreversibility=float(forecast.irreversibility[index]),
        edge=float(forecast.edge[index]),
        signal=signal_value,
    )


def write_outputs(
    output_dir: Path,
    rows: list[BotfSignalRow],
    config: LockedBotfConfig,
    *,
    start: datetime,
    end: datetime,
    skipped: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_signal_csv(output_dir / "botf_signals.csv", rows)
    write_manifest(
        output_dir / "botf_signal_manifest.txt",
        rows=rows,
        config=config,
        start=start,
        end=end,
        skipped=skipped,
    )
    plot_signal_snapshot(output_dir / "botf_signal_snapshot.png", rows, config)


def write_signal_csv(path: Path, rows: list[BotfSignalRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "symbol",
                "instrument",
                "candles",
                "latest_candle_time",
                "forecast_time",
                "latest_close",
                "pattern",
                "state",
                "probability_up",
                "posterior_direction_confidence",
                "effective_count",
                "transition_entropy",
                "irreversibility",
                "edge",
                "signal",
                "signal_label",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.symbol,
                    row.instrument,
                    row.candles,
                    row.latest_candle_time.isoformat(),
                    row.forecast_time.isoformat(),
                    row.latest_close,
                    row.pattern,
                    row.state,
                    row.probability_up,
                    row.posterior_direction_confidence,
                    row.effective_count,
                    row.transition_entropy,
                    row.irreversibility,
                    row.edge,
                    row.signal,
                    row.signal_label,
                ]
            )


def write_manifest(
    path: Path,
    *,
    rows: list[BotfSignalRow],
    config: LockedBotfConfig,
    start: datetime,
    end: datetime,
    skipped: list[str],
) -> None:
    lines = [
        "Locked BOTF signal run",
        f"Config: {config.label}",
        f"Start: {start.isoformat()}",
        f"End: {end.isoformat()}",
        f"Rows written: {len(rows)}",
        f"State span bars: {config.state_span_bars}",
        f"Decay half-life bars: {config.half_life_bars:.1f}",
        f"Effective memory bars: {config.effective_memory_bars:.1f}",
    ]
    if skipped:
        lines.append("Skipped: " + ", ".join(skipped))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_summary(
    rows: list[BotfSignalRow],
    config: LockedBotfConfig,
    *,
    start: datetime,
    end: datetime,
    skipped: list[str],
) -> str:
    hours_per_bar = config.bar_minutes / 60.0
    half_life_hours = config.half_life_bars * hours_per_bar
    memory_hours = config.effective_memory_bars * hours_per_bar
    lines = [
        "Locked BOTF signal snapshot",
        (
            f"Data: {config.bar_minutes}m Dukascopy candles from "
            f"{start.isoformat()} to {end.isoformat()}"
        ),
        f"Config: {config.label}",
        "",
        "Timeframe answer:",
        (
            f"- d{config.dimension} means ordinal dimension "
            f"{config.dimension}, not day {config.dimension}."
        ),
        f"- With 1H candles, depth {config.depth} covers the last {config.state_span_bars} closes "
        f"before forecasting.",
        (
            f"- h{config.horizon_bars} forecasts the next "
            f"{config.horizon_bars * config.bar_minutes}-minute "
            "close-to-close direction."
        ),
        f"- decay {config.decay:g} has a half-life of {config.half_life_bars:.1f} bars "
        f"({half_life_hours:.1f} hours) and an effective memory near "
        f"{config.effective_memory_bars:.1f} bars ({memory_hours:.1f} hours).",
        (
            "- Use 60-90 calendar days of 1H candles as warmup; "
            "the decayed model focuses most on the latest week."
        ),
    ]
    if skipped:
        lines.append("- Skipped: " + ", ".join(skipped))
    lines.extend(
        [
            "",
            f"{'symbol':<8} {'signal':<6} {'latest':<22} {'close':>11} {'P(up)':>8} "
            f"{'conf':>7} {'effN':>7} {'H':>7} {'I':>7} {'edge':>9} {'state':<9}",
        ]
    )
    for row in sorted(rows, key=signal_sort_key):
        lines.append(
            f"{row.symbol:<8} {row.signal_label:<6} "
            f"{row.latest_candle_time.isoformat():<22} "
            f"{row.latest_close:>11.5f} {row.probability_up:>8.3f} "
            f"{row.posterior_direction_confidence:>7.3f} {row.effective_count:>7.1f} "
            f"{row.transition_entropy:>7.3f} {row.irreversibility:>7.3f} "
            f"{row.edge:>9.5f} {row.state:<9}"
        )
    return "\n".join(lines)


def plot_signal_snapshot(
    path: Path,
    rows: list[BotfSignalRow],
    config: LockedBotfConfig,
) -> None:
    ordered = sorted(rows, key=lambda row: row.symbol)
    labels = [row.symbol for row in ordered]
    colors = [signal_color(row.signal) for row in ordered]
    x_values = np.arange(len(ordered), dtype=np.float64)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    probability_values = [row.probability_up for row in ordered]
    edge_values = [row.edge * 10_000.0 for row in ordered]
    count_values = [row.effective_count for row in ordered]

    axes[0].bar(x_values, probability_values, color=colors)
    axes[0].axhline(
        config.probability_threshold, color="#2ca02c", linewidth=1, linestyle="--"
    )
    axes[0].axhline(
        1.0 - config.probability_threshold,
        color="#d62728",
        linewidth=1,
        linestyle="--",
    )
    axes[0].set_ylabel("P(up)")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x_values, edge_values, color=colors)
    axes[1].axhline(0.0, color="#444444", linewidth=1)
    axes[1].set_ylabel("Edge x 10k")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(x_values, count_values, color="#1f77b4")
    axes[2].axhline(
        config.min_effective_count, color="#444444", linewidth=1, linestyle="--"
    )
    axes[2].set_ylabel("Effective N")
    axes[2].set_xticks(x_values, labels=labels)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Locked BOTF 1H signal snapshot")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pattern_label(pattern_code: int, dimension: int) -> str:
    labels = ordinal_labels(dimension)
    if pattern_code < 0 or pattern_code >= len(labels):
        return "NA"
    return labels[pattern_code]


def state_label(state_code: int, dimension: int, depth: int) -> str:
    labels = ordinal_labels(dimension)
    pattern_count = len(labels)
    if state_code < 0:
        return "NA"
    codes = [0] * depth
    remaining = state_code
    for index in range(depth - 1, -1, -1):
        remaining, code = divmod(remaining, pattern_count)
        codes[index] = code
    if remaining:
        return "NA"
    return ">".join(labels[code] for code in codes)


def timestamp_ms_to_utc(timestamp_ms: int) -> datetime:
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC)


def signal_color(signal: int) -> str:
    if signal > 0:
        return "#2ca02c"
    if signal < 0:
        return "#d62728"
    return "#7f7f7f"


def signal_sort_key(row: BotfSignalRow) -> tuple[int, float, str]:
    return (-abs(row.signal), -abs(row.probability_up - 0.5), row.symbol)


if __name__ == "__main__":
    raise SystemExit(main())
