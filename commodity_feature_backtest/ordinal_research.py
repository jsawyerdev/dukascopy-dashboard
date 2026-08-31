from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
from numpy.typing import NDArray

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
)
from commodity_feature_backtest.forecast_research import (
    DateSpan,
    parse_float_list,
    parse_int_list,
    parse_nonnegative_float_list,
    parse_spans,
)
from commodity_feature_backtest.ordinal import (
    OrdinalForecast,
    bayesian_ordinal_transition_forecast,
    botf_signals,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

FloatArray = NDArray[np.float64]

DEFAULT_SPANS = (
    "2025_q1:2025-01-02:2025-04-01,"
    "2025_q2:2025-04-01:2025-07-01,"
    "2025_q3:2025-07-01:2025-10-01,"
    "2025_q4:2025-10-01:2026-01-01,"
    "2026_q1:2026-01-02:2026-04-01,"
    "2026_q2:2026-04-01:2026-07-01,"
    "2026_q3td:2026-07-01:2026-08-28"
)


@dataclass(frozen=True)
class OrdinalSpec:
    dimension: int
    depth: int
    decay: float
    probability_threshold: float
    entropy_max: float
    min_effective_count: float
    confidence_threshold: float
    min_irreversibility: float

    @property
    def name(self) -> str:
        return (
            f"botf_d{self.dimension}_s{self.depth}_l{number_key(self.decay)}"
            f"_p{number_key(self.probability_threshold)}"
            f"_e{number_key(self.entropy_max)}"
            f"_n{number_key(self.min_effective_count)}"
            f"_c{number_key(self.confidence_threshold)}"
            f"_i{number_key(self.min_irreversibility)}"
        )


@dataclass(frozen=True)
class OrdinalMetric:
    span: str
    symbol: str
    bar_minutes: int
    horizon_bars: int
    model: str
    dimension: int
    depth: int
    decay: float
    probability_threshold: float
    entropy_max: float
    min_effective_count: float
    confidence_threshold: float
    min_irreversibility: float
    observations: int
    trades: int
    coverage: float
    directional_accuracy: float
    mean_signed_edge_bps: float
    total_signed_edge_bps: float
    mean_probability_up: float
    mean_transition_entropy: float
    mean_irreversibility: float
    mean_botf_edge: float
    mean_posterior_confidence: float


@dataclass(frozen=True)
class WalkForwardSelection:
    coverage_floor: float
    train_spans: tuple[str, ...]
    test_span: str
    config: tuple[object, ...]
    train_metric: OrdinalMetric
    test_metric: OrdinalMetric


@dataclass(frozen=True)
class WalkForwardResult:
    coverage_floor: float
    test_spans: int
    observations: int
    trades: int
    coverage: float
    directional_accuracy: float
    mean_signed_edge_bps: float
    total_signed_edge_bps: float
    selected_configs: str


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    project_root = Path(__file__).resolve().parents[2]
    cache_dir = resolve_path(project_root, args.cache_dir)
    output_dir = resolve_path(project_root, args.output_dir)
    spans = parse_spans(args.spans)
    symbols = parse_symbols(args.symbols)
    bar_minutes = parse_int_list(args.bar_minutes)
    horizons = parse_int_list(args.horizons)
    coverage_floors = parse_nonnegative_float_list(args.coverage_floors)
    specs = build_specs(args)

    metrics: list[OrdinalMetric] = []
    skipped: list[str] = []
    for span in spans:
        for minutes in bar_minutes:
            interval = interval_from_minutes(minutes)
            candles_by_symbol: dict[str, CandleData] = {}
            for symbol in symbols:
                try:
                    candles = load_or_fetch_candles(
                        symbol,
                        start=span.start,
                        end=span.end,
                        cache_dir=cache_dir,
                        interval=interval,
                        timeout=args.timeout,
                    )
                except Exception:
                    logging.exception(
                        "failed to load Dukascopy candles for %s %s %sm",
                        span.label,
                        symbol,
                        minutes,
                    )
                    skipped.append(f"{span.label}:{minutes}m:{symbol}")
                    continue
                if candles.size < minimum_required_bars(specs, horizons) + 2:
                    logging.warning(
                        "skipping %s %s %sm because it has %s candles",
                        span.label,
                        symbol,
                        minutes,
                        candles.size,
                    )
                    skipped.append(f"{span.label}:{minutes}m:{symbol}")
                    continue
                candles_by_symbol[candles.symbol] = candles

            span_metrics = run_ordinal_research(
                span=span.label,
                candles_by_symbol=candles_by_symbol,
                bar_minutes=minutes,
                horizons=horizons,
                specs=specs,
                cost_bps=args.cost_bps,
            )
            metrics.extend(span_metrics)
            metrics.extend(overall_metrics(span_metrics))

    if not metrics:
        raise SystemExit("no ordinal metrics were produced")

    walk_forward: list[WalkForwardSelection] = []
    if len(spans) > args.train_spans:
        walk_forward = walk_forward_select(
            metrics,
            span_order=[span.label for span in spans],
            coverage_floors=coverage_floors,
            train_span_count=args.train_spans,
            min_train_trades=args.min_train_trades,
            symbol="ALL",
        )
    walk_forward_results = summarize_walk_forward(walk_forward)

    write_outputs(
        output_dir,
        metrics,
        walk_forward,
        walk_forward_results,
        spans=spans,
        bar_minutes=bar_minutes,
        horizons=horizons,
        coverage_floors=coverage_floors,
        train_span_count=args.train_spans,
        min_train_trades=args.min_train_trades,
        skipped=skipped,
    )
    summary = format_summary(
        metrics,
        walk_forward,
        walk_forward_results,
        spans=spans,
        bar_minutes=bar_minutes,
        horizons=horizons,
        coverage_floors=coverage_floors,
        train_span_count=args.train_spans,
        min_train_trades=args.min_train_trades,
        skipped=skipped,
    )
    (output_dir / "ordinal_summary.txt").write_text(summary + "\n", encoding="utf-8")
    sys.stdout.write(summary + "\n")
    sys.stdout.write(f"\nOutputs written to: {output_dir}\n")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest Bayesian ordinal transition forecasts on Dukascopy candles."
    )
    parser.add_argument(
        "--spans", default=DEFAULT_SPANS, help="label:start:end triples"
    )
    parser.add_argument(
        "--symbols",
        default=",".join(INSTRUMENTS),
        help="Comma-separated aliases or Dukascopy instruments",
    )
    parser.add_argument("--bar-minutes", default="15,30,60")
    parser.add_argument("--horizons", default="1")
    parser.add_argument("--dimensions", default="3")
    parser.add_argument("--depths", default="1,2")
    parser.add_argument("--decays", default="0.99,0.995,0.999")
    parser.add_argument("--probability-thresholds", default="0.55,0.60,0.65")
    parser.add_argument("--entropy-max", default="0.75,0.85,1.0")
    parser.add_argument("--min-effective-counts", default="10,30")
    parser.add_argument("--confidence-thresholds", default="0.0,0.90,0.95")
    parser.add_argument("--min-irreversibility", default="0.0")
    parser.add_argument("--coverage-floors", default="0.01,0.05,0.10,0.20,0.40")
    parser.add_argument("--train-spans", type=int, default=2)
    parser.add_argument("--min-train-trades", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, default=0.5)
    parser.add_argument(
        "--timeout", type=float, default=20.0, help="HTTP timeout in seconds"
    )
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", default="outputs_ordinal_2025_2026")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def build_specs(args: argparse.Namespace) -> list[OrdinalSpec]:
    specs: list[OrdinalSpec] = []
    for dimension in parse_int_list(args.dimensions):
        for depth in parse_int_list(args.depths):
            for decay in parse_float_list(args.decays):
                for probability_threshold in parse_float_list(
                    args.probability_thresholds
                ):
                    for entropy_max in parse_nonnegative_float_list(args.entropy_max):
                        for min_effective_count in parse_nonnegative_number_list(
                            args.min_effective_counts
                        ):
                            for confidence_threshold in parse_nonnegative_float_list(
                                args.confidence_thresholds
                            ):
                                for min_irreversibility in parse_nonnegative_float_list(
                                    args.min_irreversibility
                                ):
                                    specs.append(
                                        OrdinalSpec(
                                            dimension=dimension,
                                            depth=depth,
                                            decay=decay,
                                            probability_threshold=probability_threshold,
                                            entropy_max=entropy_max,
                                            min_effective_count=min_effective_count,
                                            confidence_threshold=confidence_threshold,
                                            min_irreversibility=min_irreversibility,
                                        )
                                    )
    if not specs:
        raise ValueError("at least one ordinal spec is required")
    return specs


def minimum_required_bars(specs: list[OrdinalSpec], horizons: list[int]) -> int:
    return max((spec.dimension - 1) + spec.depth + max(horizons) for spec in specs)


def parse_nonnegative_number_list(value: str) -> list[float]:
    parsed = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not parsed:
        raise ValueError("at least one number is required")
    if any(item < 0.0 for item in parsed):
        raise ValueError("number lists must contain only non-negative values")
    return sorted(set(parsed))


def run_ordinal_research(
    *,
    span: str,
    candles_by_symbol: dict[str, CandleData],
    bar_minutes: int,
    horizons: list[int],
    specs: list[OrdinalSpec],
    cost_bps: float,
) -> list[OrdinalMetric]:
    metrics: list[OrdinalMetric] = []
    for candles in candles_by_symbol.values():
        metrics.extend(
            evaluate_symbol(
                span=span,
                candles=candles,
                bar_minutes=bar_minutes,
                horizons=horizons,
                specs=specs,
                cost_bps=cost_bps,
            )
        )
    return metrics


def evaluate_symbol(
    *,
    span: str,
    candles: CandleData,
    bar_minutes: int,
    horizons: list[int],
    specs: list[OrdinalSpec],
    cost_bps: float,
) -> list[OrdinalMetric]:
    grouped: dict[tuple[int, int, float, int], list[OrdinalSpec]] = {}
    for spec in specs:
        for horizon in horizons:
            grouped.setdefault(
                (spec.dimension, spec.depth, spec.decay, horizon), []
            ).append(spec)

    metrics: list[OrdinalMetric] = []
    for (dimension, depth, decay, horizon), matching_specs in sorted(grouped.items()):
        try:
            forecast = bayesian_ordinal_transition_forecast(
                candles.close,
                dimension=dimension,
                depth=depth,
                horizon=horizon,
                decay=decay,
            )
        except ValueError:
            logging.exception(
                "failed to build ordinal forecast for %s %sm h%s d%s depth%s decay%s",
                candles.symbol,
                bar_minutes,
                horizon,
                dimension,
                depth,
                decay,
            )
            continue
        for spec in matching_specs:
            signal = botf_signals(
                forecast,
                probability_threshold=spec.probability_threshold,
                entropy_max=spec.entropy_max,
                min_effective_count=spec.min_effective_count,
                confidence_threshold=spec.confidence_threshold,
                min_irreversibility=spec.min_irreversibility,
            )
            metrics.append(
                evaluate_signal(
                    span=span,
                    symbol=candles.symbol,
                    bar_minutes=bar_minutes,
                    horizon=horizon,
                    spec=spec,
                    close=candles.close,
                    forecast=forecast,
                    signal=signal,
                    cost_bps=cost_bps,
                )
            )
    return metrics


def evaluate_signal(
    *,
    span: str,
    symbol: str,
    bar_minutes: int,
    horizon: int,
    spec: OrdinalSpec,
    close: FloatArray,
    forecast: OrdinalForecast,
    signal: FloatArray,
    cost_bps: float,
) -> OrdinalMetric:
    if close.size != signal.size:
        raise ValueError("close and signal must have matching lengths")
    if horizon < 1:
        raise ValueError("horizon must be positive")

    log_close = np.log(close)
    actual = log_close[horizon:] - log_close[:-horizon]
    usable_signal = signal[:-horizon]
    probability_up = forecast.probability_up[:-horizon]
    transition_entropy = forecast.transition_entropy[:-horizon]
    irreversibility = forecast.irreversibility[:-horizon]
    botf_edge = forecast.edge[:-horizon]
    posterior_confidence = forecast.posterior_direction_confidence[:-horizon]
    valid = np.isfinite(probability_up) & np.isfinite(actual)

    positions = usable_signal[valid]
    actual_values = actual[valid]
    trade_mask = positions != 0.0
    trade_positions = positions[trade_mask]
    trade_returns = actual_values[trade_mask]
    signed_returns = trade_positions * trade_returns - cost_bps / 10_000.0
    hits = np.sign(trade_positions) == np.sign(trade_returns)
    component_mask = valid & (usable_signal != 0.0)

    return OrdinalMetric(
        span=span,
        symbol=symbol,
        bar_minutes=bar_minutes,
        horizon_bars=horizon,
        model=spec.name,
        dimension=spec.dimension,
        depth=spec.depth,
        decay=spec.decay,
        probability_threshold=spec.probability_threshold,
        entropy_max=spec.entropy_max,
        min_effective_count=spec.min_effective_count,
        confidence_threshold=spec.confidence_threshold,
        min_irreversibility=spec.min_irreversibility,
        observations=int(np.count_nonzero(valid)),
        trades=int(np.count_nonzero(trade_mask)),
        coverage=float(np.mean(trade_mask)) if trade_mask.size else 0.0,
        directional_accuracy=float(np.mean(hits)) if hits.size else float("nan"),
        mean_signed_edge_bps=mean_bps(signed_returns),
        total_signed_edge_bps=sum_bps(signed_returns),
        mean_probability_up=finite_mean(probability_up[component_mask]),
        mean_transition_entropy=finite_mean(transition_entropy[component_mask]),
        mean_irreversibility=finite_mean(irreversibility[component_mask]),
        mean_botf_edge=finite_mean(botf_edge[component_mask]),
        mean_posterior_confidence=finite_mean(posterior_confidence[component_mask]),
    )


def overall_metrics(metrics: list[OrdinalMetric]) -> list[OrdinalMetric]:
    groups: dict[tuple[object, ...], list[OrdinalMetric]] = {}
    for metric in metrics:
        if metric.symbol == "ALL":
            continue
        groups.setdefault(config_key(metric), []).append(metric)
    return [
        aggregate_metrics(group, span=group[0].span, symbol="ALL")
        for _, group in sorted(groups.items(), key=lambda item: str(item[0]))
    ]


def aggregate_metrics(
    metrics: list[OrdinalMetric],
    *,
    span: str,
    symbol: str,
) -> OrdinalMetric:
    if not metrics:
        raise ValueError("at least one metric is required")
    first = metrics[0]
    observations = int(sum(metric.observations for metric in metrics))
    trades = int(sum(metric.trades for metric in metrics))
    total_edge = float(sum(metric.total_signed_edge_bps for metric in metrics))
    accuracy = weighted_mean(
        [(metric.directional_accuracy, metric.trades) for metric in metrics],
    )
    return OrdinalMetric(
        span=span,
        symbol=symbol,
        bar_minutes=first.bar_minutes,
        horizon_bars=first.horizon_bars,
        model=first.model,
        dimension=first.dimension,
        depth=first.depth,
        decay=first.decay,
        probability_threshold=first.probability_threshold,
        entropy_max=first.entropy_max,
        min_effective_count=first.min_effective_count,
        confidence_threshold=first.confidence_threshold,
        min_irreversibility=first.min_irreversibility,
        observations=observations,
        trades=trades,
        coverage=trades / observations if observations else 0.0,
        directional_accuracy=accuracy,
        mean_signed_edge_bps=total_edge / trades if trades else float("nan"),
        total_signed_edge_bps=total_edge,
        mean_probability_up=weighted_mean(
            [(metric.mean_probability_up, metric.trades) for metric in metrics]
        ),
        mean_transition_entropy=weighted_mean(
            [(metric.mean_transition_entropy, metric.trades) for metric in metrics]
        ),
        mean_irreversibility=weighted_mean(
            [(metric.mean_irreversibility, metric.trades) for metric in metrics]
        ),
        mean_botf_edge=weighted_mean(
            [(metric.mean_botf_edge, metric.trades) for metric in metrics]
        ),
        mean_posterior_confidence=weighted_mean(
            [(metric.mean_posterior_confidence, metric.trades) for metric in metrics]
        ),
    )


def walk_forward_select(
    metrics: list[OrdinalMetric],
    *,
    span_order: list[str],
    coverage_floors: list[float],
    train_span_count: int,
    min_train_trades: int,
    symbol: str,
) -> list[WalkForwardSelection]:
    if train_span_count < 1:
        raise ValueError("train_span_count must be positive")
    if min_train_trades < 0:
        raise ValueError("min_train_trades must be non-negative")
    if len(span_order) <= train_span_count:
        raise ValueError("span_order must contain more spans than train_span_count")

    indexed = {
        (metric.span, config_key(metric)): metric
        for metric in metrics
        if metric.symbol == symbol
    }
    selections: list[WalkForwardSelection] = []
    for floor in coverage_floors:
        for test_index in range(train_span_count, len(span_order)):
            train_spans = tuple(span_order[test_index - train_span_count : test_index])
            test_span = span_order[test_index]
            candidates = aggregate_train_candidates(
                indexed,
                train_spans=train_spans,
                coverage_floor=floor,
                min_train_trades=min_train_trades,
            )
            for train_metric in candidates:
                test_metric = indexed.get((test_span, config_key(train_metric)))
                if test_metric is not None:
                    selections.append(
                        WalkForwardSelection(
                            coverage_floor=floor,
                            train_spans=train_spans,
                            test_span=test_span,
                            config=config_key(train_metric),
                            train_metric=train_metric,
                            test_metric=test_metric,
                        )
                    )
                    break
    return selections


def aggregate_train_candidates(
    indexed: dict[tuple[str, tuple[object, ...]], OrdinalMetric],
    *,
    train_spans: tuple[str, ...],
    coverage_floor: float,
    min_train_trades: int,
) -> list[OrdinalMetric]:
    keys = sorted({key for span, key in indexed if span in train_spans}, key=str)
    candidates: list[OrdinalMetric] = []
    for key in keys:
        group = [indexed[(span, key)] for span in train_spans if (span, key) in indexed]
        if len(group) != len(train_spans):
            continue
        metric = aggregate_metrics(group, span="+".join(train_spans), symbol="TRAIN")
        if (
            metric.trades >= min_train_trades
            and metric.coverage >= coverage_floor
            and np.isfinite(metric.mean_signed_edge_bps)
        ):
            candidates.append(metric)
    return sorted(candidates, key=edge_sort_key)


def summarize_walk_forward(
    selections: list[WalkForwardSelection],
) -> list[WalkForwardResult]:
    results: list[WalkForwardResult] = []
    for floor in sorted({selection.coverage_floor for selection in selections}):
        floor_selections = [
            selection for selection in selections if selection.coverage_floor == floor
        ]
        combined = aggregate_metrics(
            [selection.test_metric for selection in floor_selections],
            span="WALK_FORWARD",
            symbol="ALL",
        )
        counts = Counter(
            config_label(selection.test_metric) for selection in floor_selections
        )
        results.append(
            WalkForwardResult(
                coverage_floor=floor,
                test_spans=len(floor_selections),
                observations=combined.observations,
                trades=combined.trades,
                coverage=combined.coverage,
                directional_accuracy=combined.directional_accuracy,
                mean_signed_edge_bps=combined.mean_signed_edge_bps,
                total_signed_edge_bps=combined.total_signed_edge_bps,
                selected_configs=", ".join(
                    f"{label} x{count}" for label, count in sorted(counts.items())
                ),
            )
        )
    return results


def best_by_coverage_floor(
    metrics: list[OrdinalMetric],
    floors: list[float],
) -> list[tuple[float, OrdinalMetric]]:
    overall = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and metric.observations > 0
        and metric.trades > 0
        and np.isfinite(metric.mean_signed_edge_bps)
    ]
    rows: list[tuple[float, OrdinalMetric]] = []
    for floor in floors:
        candidates = [metric for metric in overall if metric.coverage >= floor]
        if candidates:
            rows.append((floor, sorted(candidates, key=edge_sort_key)[0]))
    return rows


def write_outputs(
    output_dir: Path,
    metrics: list[OrdinalMetric],
    selections: list[WalkForwardSelection],
    walk_forward_results: list[WalkForwardResult],
    *,
    spans: list[DateSpan],
    bar_minutes: list[int],
    horizons: list[int],
    coverage_floors: list[float],
    train_span_count: int,
    min_train_trades: int,
    skipped: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_metrics_csv(output_dir / "ordinal_model_metrics.csv", metrics)
    write_best_by_coverage_csv(
        output_dir / "ordinal_best_by_coverage_floor.csv",
        best_by_coverage_floor(metrics, coverage_floors),
    )
    write_walk_forward_results_csv(
        output_dir / "ordinal_walk_forward_results.csv",
        walk_forward_results,
    )
    write_walk_forward_selections_csv(
        output_dir / "ordinal_walk_forward_selections.csv",
        selections,
    )
    plot_walk_forward_edge(
        output_dir / "ordinal_walk_forward_edge_by_floor.png",
        walk_forward_results,
    )
    plot_walk_forward_span_edges(
        output_dir / "ordinal_walk_forward_edge_by_test_span.png",
        selections,
    )
    plot_best_edge_by_timeframe(
        metrics, output_dir / "ordinal_best_edge_by_timeframe.png"
    )
    plot_accuracy_edge_scatter(
        metrics, output_dir / "ordinal_accuracy_edge_scatter.png"
    )
    plot_best_edge_by_threshold(
        metrics,
        output_dir / "ordinal_best_edge_by_probability_threshold.png",
    )
    plot_selected_configs(
        output_dir / "ordinal_walk_forward_selected_configs.png", selections
    )
    write_manifest(
        output_dir / "ordinal_run_manifest.txt",
        spans=spans,
        bar_minutes=bar_minutes,
        horizons=horizons,
        train_span_count=train_span_count,
        min_train_trades=min_train_trades,
        skipped=skipped,
        metrics=metrics,
    )


def write_metrics_csv(path: Path, metrics: list[OrdinalMetric]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(metric_header())
        for metric in metrics:
            writer.writerow(metric_row(metric))


def write_best_by_coverage_csv(
    path: Path,
    rows: list[tuple[float, OrdinalMetric]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["coverage_floor", *metric_header()])
        for floor, metric in rows:
            writer.writerow([floor, *metric_row(metric)])


def write_walk_forward_results_csv(
    path: Path, results: list[WalkForwardResult]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "coverage_floor",
                "test_spans",
                "observations",
                "trades",
                "coverage",
                "directional_accuracy",
                "mean_signed_edge_bps",
                "total_signed_edge_bps",
                "selected_configs",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.coverage_floor,
                    result.test_spans,
                    result.observations,
                    result.trades,
                    result.coverage,
                    result.directional_accuracy,
                    result.mean_signed_edge_bps,
                    result.total_signed_edge_bps,
                    result.selected_configs,
                ]
            )


def write_walk_forward_selections_csv(
    path: Path,
    selections: list[WalkForwardSelection],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "coverage_floor",
                "train_spans",
                "test_span",
                "selected_model",
                "train_trades",
                "train_coverage",
                "train_accuracy",
                "train_edge_bps",
                "test_trades",
                "test_coverage",
                "test_accuracy",
                "test_edge_bps",
            ]
        )
        for selection in selections:
            writer.writerow(
                [
                    selection.coverage_floor,
                    ";".join(selection.train_spans),
                    selection.test_span,
                    config_label(selection.test_metric),
                    selection.train_metric.trades,
                    selection.train_metric.coverage,
                    selection.train_metric.directional_accuracy,
                    selection.train_metric.mean_signed_edge_bps,
                    selection.test_metric.trades,
                    selection.test_metric.coverage,
                    selection.test_metric.directional_accuracy,
                    selection.test_metric.mean_signed_edge_bps,
                ]
            )


def write_manifest(
    path: Path,
    *,
    spans: list[DateSpan],
    bar_minutes: list[int],
    horizons: list[int],
    train_span_count: int,
    min_train_trades: int,
    skipped: list[str],
    metrics: list[OrdinalMetric],
) -> None:
    lines = [
        "Bayesian ordinal transition research run",
        "Spans:",
        *[
            f"- {span.label}: {span.start.isoformat()} to {span.end.isoformat()}"
            for span in spans
        ],
        "Bar sizes: " + ", ".join(f"{minutes}m" for minutes in bar_minutes),
        "Horizons: " + ", ".join(str(horizon) for horizon in horizons),
        f"Rolling train spans: {train_span_count}",
        f"Minimum training trades: {min_train_trades}",
        f"Metrics written: {len(metrics)}",
    ]
    if skipped:
        lines.append("Skipped: " + ", ".join(skipped))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_summary(
    metrics: list[OrdinalMetric],
    selections: list[WalkForwardSelection],
    walk_forward_results: list[WalkForwardResult],
    *,
    spans: list[DateSpan],
    bar_minutes: list[int],
    horizons: list[int],
    coverage_floors: list[float],
    train_span_count: int,
    min_train_trades: int,
    skipped: list[str],
) -> str:
    overall = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and metric.observations > 0
        and metric.trades > 0
        and np.isfinite(metric.mean_signed_edge_bps)
    ]
    best_edge = sorted(overall, key=edge_sort_key)[0] if overall else None
    best_accuracy = (
        sorted(
            [metric for metric in overall if np.isfinite(metric.directional_accuracy)],
            key=accuracy_sort_key,
        )[0]
        if overall
        else None
    )
    lines = [
        "Bayesian ordinal transition forecast research",
        "Spans: "
        + ", ".join(
            f"{span.label}={date_label(span.start)}..{date_label(span.end)}"
            for span in spans
        ),
        "Bar sizes: " + ", ".join(f"{minutes}m" for minutes in bar_minutes),
        "Horizons: " + ", ".join(str(horizon) for horizon in horizons),
        f"Rolling training spans: {train_span_count}",
        f"Minimum training trades: {min_train_trades}",
    ]
    if best_edge:
        lines.append(f"Best in-sample signed edge: {describe_metric(best_edge)}")
    if best_accuracy:
        lines.append(
            f"Best in-sample directional accuracy: {describe_metric(best_accuracy)}"
        )
    if skipped:
        lines.append("Skipped: " + ", ".join(skipped))

    lines.extend(["", "Best in-sample signed edge by minimum coverage:"])
    lines.append(f"{'floor':>7} " + config_table_header())
    for floor, metric in best_by_coverage_floor(metrics, coverage_floors):
        lines.append(f"{floor:>6.1%} " + config_table_row(metric))

    lines.extend(["", "Walk-forward result by training coverage floor:"])
    lines.append(
        f"{'floor':>7} {'tests':>5} {'trades':>7} {'coverage':>9} "
        f"{'accuracy':>9} {'edge':>10} {'total_edge':>11}"
    )
    for result in walk_forward_results:
        lines.append(
            f"{result.coverage_floor:>6.1%} {result.test_spans:>5} "
            f"{result.trades:>7} {result.coverage:>8.2%} "
            f"{result.directional_accuracy:>8.2%} "
            f"{result.mean_signed_edge_bps:>9.3f} "
            f"{result.total_signed_edge_bps:>10.3f}"
        )

    lines.extend(["", "Selected configs by floor:"])
    for result in walk_forward_results:
        lines.append(f"{result.coverage_floor:.1%}: {result.selected_configs}")

    lines.extend(["", "Walk-forward selections:"])
    lines.append(
        f"{'floor':>7} {'test':<9} {'selected':<54} {'train_edge':>10} "
        f"{'train_cov':>9} {'test_edge':>10} {'test_cov':>9} {'test_acc':>9}"
    )
    for selection in selections:
        lines.append(
            f"{selection.coverage_floor:>6.1%} {selection.test_span:<9} "
            f"{config_label(selection.test_metric):<54} "
            f"{selection.train_metric.mean_signed_edge_bps:>9.3f} "
            f"{selection.train_metric.coverage:>8.2%} "
            f"{selection.test_metric.mean_signed_edge_bps:>9.3f} "
            f"{selection.test_metric.coverage:>8.2%} "
            f"{selection.test_metric.directional_accuracy:>8.2%}"
        )
    return "\n".join(lines)


def metric_header() -> list[str]:
    return [
        "span",
        "symbol",
        "bar_minutes",
        "horizon_bars",
        "model",
        "dimension",
        "depth",
        "decay",
        "probability_threshold",
        "entropy_max",
        "min_effective_count",
        "confidence_threshold",
        "min_irreversibility",
        "observations",
        "trades",
        "coverage",
        "directional_accuracy",
        "mean_signed_edge_bps",
        "total_signed_edge_bps",
        "mean_probability_up",
        "mean_transition_entropy",
        "mean_irreversibility",
        "mean_botf_edge",
        "mean_posterior_confidence",
    ]


def metric_row(metric: OrdinalMetric) -> list[object]:
    return [
        metric.span,
        metric.symbol,
        metric.bar_minutes,
        metric.horizon_bars,
        metric.model,
        metric.dimension,
        metric.depth,
        metric.decay,
        metric.probability_threshold,
        metric.entropy_max,
        metric.min_effective_count,
        metric.confidence_threshold,
        metric.min_irreversibility,
        metric.observations,
        metric.trades,
        metric.coverage,
        metric.directional_accuracy,
        metric.mean_signed_edge_bps,
        metric.total_signed_edge_bps,
        metric.mean_probability_up,
        metric.mean_transition_entropy,
        metric.mean_irreversibility,
        metric.mean_botf_edge,
        metric.mean_posterior_confidence,
    ]


def plot_walk_forward_edge(path: Path, results: list[WalkForwardResult]) -> None:
    if not results:
        return
    labels = [f"{result.coverage_floor:.0%}" for result in results]
    values = [result.mean_signed_edge_bps for result in results]
    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.bar(labels, values, color="#1f77b4")
    axis.axhline(0.0, color="#444444", linewidth=1)
    axis.set_xlabel("Training coverage floor")
    axis.set_ylabel("Walk-forward mean signed edge, bps")
    axis.set_title("BOTF walk-forward result by coverage floor")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_walk_forward_span_edges(
    path: Path, selections: list[WalkForwardSelection]
) -> None:
    if not selections:
        return
    floors = sorted({selection.coverage_floor for selection in selections})
    spans = infer_selection_span_order(selections)
    x_positions = np.arange(len(spans), dtype=np.float64)
    fig, axis = plt.subplots(figsize=(11, 6))
    for floor in floors:
        values = []
        for span in spans:
            selected = [
                selection
                for selection in selections
                if selection.coverage_floor == floor and selection.test_span == span
            ]
            values.append(
                selected[0].test_metric.mean_signed_edge_bps if selected else np.nan
            )
        axis.plot(x_positions, values, marker="o", linewidth=1.4, label=f"{floor:.0%}")
    axis.axhline(0.0, color="#444444", linewidth=1, linestyle="--")
    axis.set_xticks(x_positions, labels=spans, rotation=30, ha="right")
    axis.set_xlabel("Test span")
    axis.set_ylabel("Selected config test edge, bps")
    axis.set_title("BOTF walk-forward selected edge by test span")
    axis.grid(alpha=0.25)
    axis.legend(title="Coverage floor", loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_best_edge_by_timeframe(metrics: list[OrdinalMetric], path: Path) -> None:
    selected = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and metric.trades > 0
        and np.isfinite(metric.mean_signed_edge_bps)
    ]
    if not selected:
        return
    bars = sorted({metric.bar_minutes for metric in selected})
    values = []
    labels = []
    for minutes in bars:
        metric = sorted(
            [candidate for candidate in selected if candidate.bar_minutes == minutes],
            key=edge_sort_key,
        )[0]
        values.append(metric.mean_signed_edge_bps)
        labels.append(f"{minutes}m\n{compact_config_label(metric)}")
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.bar([f"{minutes}m" for minutes in bars], values, color="#2ca02c")
    axis.axhline(0.0, color="#444444", linewidth=1)
    for index, label in enumerate(labels):
        axis.annotate(
            label,
            (index, values[index]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axis.set_xlabel("Bar size")
    axis.set_ylabel("Best in-sample mean signed edge, bps")
    axis.set_title("BOTF best signed edge by timeframe")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_accuracy_edge_scatter(metrics: list[OrdinalMetric], path: Path) -> None:
    selected = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and metric.trades > 0
        and np.isfinite(metric.directional_accuracy)
        and np.isfinite(metric.mean_signed_edge_bps)
    ]
    if not selected:
        return
    fig, axis = plt.subplots(figsize=(11, 7))
    scatter = axis.scatter(
        [metric.directional_accuracy for metric in selected],
        [metric.mean_signed_edge_bps for metric in selected],
        s=[20.0 + 160.0 * min(metric.coverage, 1.0) for metric in selected],
        c=[metric.bar_minutes for metric in selected],
        cmap="viridis",
        alpha=0.65,
        edgecolors="#222222",
        linewidths=0.25,
    )
    axis.axvline(0.5, color="#444444", linewidth=1, linestyle="--")
    axis.axhline(0.0, color="#444444", linewidth=1, linestyle="--")
    axis.set_xlabel("Directional trade accuracy")
    axis.set_ylabel("Mean signed edge, bps")
    axis.set_title("BOTF directional accuracy versus signed edge")
    axis.grid(alpha=0.25)
    fig.colorbar(scatter, ax=axis, label="Bar minutes")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_best_edge_by_threshold(metrics: list[OrdinalMetric], path: Path) -> None:
    selected = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and metric.trades > 0
        and np.isfinite(metric.mean_signed_edge_bps)
    ]
    if not selected:
        return
    thresholds = sorted({metric.probability_threshold for metric in selected})
    values = []
    for threshold in thresholds:
        candidates = [
            metric for metric in selected if metric.probability_threshold == threshold
        ]
        values.append(sorted(candidates, key=edge_sort_key)[0].mean_signed_edge_bps)
    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.bar([f"{threshold:.0%}" for threshold in thresholds], values, color="#9467bd")
    axis.axhline(0.0, color="#444444", linewidth=1)
    axis.set_xlabel("Probability threshold")
    axis.set_ylabel("Best in-sample mean signed edge, bps")
    axis.set_title("BOTF best signed edge by probability threshold")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_selected_configs(path: Path, selections: list[WalkForwardSelection]) -> None:
    if not selections:
        return
    counts = Counter(config_label(selection.test_metric) for selection in selections)
    labels = [label for label, _ in counts.most_common()]
    values = [count for _, count in counts.most_common()]
    fig, axis = plt.subplots(figsize=(12, max(5, 0.42 * len(labels))))
    axis.barh(labels[::-1], values[::-1], color="#2ca02c")
    axis.set_xlabel("Selection count")
    axis.set_title("BOTF walk-forward selected configurations")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def config_key(metric: OrdinalMetric) -> tuple[object, ...]:
    return (
        metric.bar_minutes,
        metric.horizon_bars,
        metric.dimension,
        metric.depth,
        metric.decay,
        metric.probability_threshold,
        metric.entropy_max,
        metric.min_effective_count,
        metric.confidence_threshold,
        metric.min_irreversibility,
    )


def edge_sort_key(metric: OrdinalMetric) -> tuple[float, float, int, str]:
    edge = (
        metric.mean_signed_edge_bps
        if np.isfinite(metric.mean_signed_edge_bps)
        else -np.inf
    )
    return (-edge, -metric.coverage, metric.observations, metric.model)


def accuracy_sort_key(metric: OrdinalMetric) -> tuple[float, float, float, int, str]:
    accuracy = (
        metric.directional_accuracy
        if np.isfinite(metric.directional_accuracy)
        else -np.inf
    )
    edge = (
        metric.mean_signed_edge_bps
        if np.isfinite(metric.mean_signed_edge_bps)
        else -np.inf
    )
    return (-accuracy, -edge, -metric.coverage, metric.observations, metric.model)


def mean_bps(values: FloatArray) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.mean(values) * 10_000.0)


def sum_bps(values: FloatArray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.sum(values) * 10_000.0)


def finite_mean(values: FloatArray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def weighted_mean(values: list[tuple[float, int]]) -> float:
    finite = [
        (value, weight) for value, weight in values if np.isfinite(value) and weight > 0
    ]
    if not finite:
        return float("nan")
    return float(
        sum(value * weight for value, weight in finite)
        / sum(weight for _, weight in finite)
    )


def number_key(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def date_label(value: datetime) -> str:
    return value.date().isoformat()


def describe_metric(metric: OrdinalMetric) -> str:
    return (
        f"{config_label(metric)} span={metric.span} accuracy={metric.directional_accuracy:.2%} "
        f"coverage={metric.coverage:.2%} edge={metric.mean_signed_edge_bps:.3f}bps "
        f"p_up={metric.mean_probability_up:.3f} H={metric.mean_transition_entropy:.3f} "
        f"I={metric.mean_irreversibility:.3f}"
    )


def config_table_header() -> str:
    return (
        f"{'config':<54} {'span':<9} {'acc':>8} {'cov':>8} {'edge':>9} "
        f"{'p_up':>7} {'H':>7} {'I':>7} {'conf':>7}"
    )


def config_table_row(metric: OrdinalMetric) -> str:
    return (
        f"{config_label(metric):<54} {metric.span:<9} "
        f"{metric.directional_accuracy:>7.2%} {metric.coverage:>7.2%} "
        f"{metric.mean_signed_edge_bps:>8.3f} {metric.mean_probability_up:>7.3f} "
        f"{metric.mean_transition_entropy:>7.3f} {metric.mean_irreversibility:>7.3f} "
        f"{metric.mean_posterior_confidence:>7.3f}"
    )


def config_label(metric: OrdinalMetric) -> str:
    return (
        f"{metric.bar_minutes}m h{metric.horizon_bars} d{metric.dimension} "
        f"s{metric.depth} l{metric.decay:g} p{metric.probability_threshold:g} "
        f"H{metric.entropy_max:g} n{metric.min_effective_count:g} "
        f"c{metric.confidence_threshold:g} I{metric.min_irreversibility:g}"
    )


def compact_config_label(metric: OrdinalMetric) -> str:
    return (
        f"{metric.bar_minutes}m d{metric.dimension}s{metric.depth} "
        f"l{metric.decay:g} p{metric.probability_threshold:g} "
        f"H{metric.entropy_max:g} n{metric.min_effective_count:g} "
        f"c{metric.confidence_threshold:g}"
    )


def infer_selection_span_order(selections: list[WalkForwardSelection]) -> list[str]:
    order: list[str] = []
    seen: set[str] = set()
    for selection in selections:
        if selection.test_span not in seen:
            order.append(selection.test_span)
            seen.add(selection.test_span)
    return order


if __name__ == "__main__":
    raise SystemExit(main())
