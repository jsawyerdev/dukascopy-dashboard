from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

from commodity_feature_backtest.cli import configure_logging, resolve_path
from commodity_feature_backtest.forecast_research import (
    ForecastMetric,
    edge_sort_key,
    parse_nonnegative_float_list,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

ConfigKey = tuple[str, int, int, int]


@dataclass(frozen=True)
class WalkForwardSelection:
    coverage_floor: float
    train_spans: tuple[str, ...]
    test_span: str
    config: ConfigKey
    train_metric: ForecastMetric
    test_metric: ForecastMetric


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
    selections: int
    selected_configs: str


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    project_root = Path(__file__).resolve().parents[2]
    metrics_path = resolve_path(project_root, args.metrics)
    output_dir = resolve_path(project_root, args.output_dir)
    metrics = read_metrics_csv(metrics_path)
    span_order = parse_span_order(args.span_order) or infer_span_order(metrics)
    coverage_floors = parse_nonnegative_float_list(args.coverage_floors)
    selections = walk_forward_select(
        metrics,
        span_order=span_order,
        coverage_floors=coverage_floors,
        train_span_count=args.train_spans,
        min_train_trades=args.min_train_trades,
        symbol=args.symbol,
    )
    if not selections:
        raise SystemExit("no walk-forward selections were produced")

    results = summarize_walk_forward(selections)
    write_outputs(
        output_dir,
        selections,
        results,
        metrics_path=metrics_path,
        span_order=span_order,
        train_span_count=args.train_spans,
        min_train_trades=args.min_train_trades,
        symbol=args.symbol,
    )
    summary = format_summary(
        selections,
        results,
        metrics_path=metrics_path,
        span_order=span_order,
        train_span_count=args.train_spans,
        min_train_trades=args.min_train_trades,
        symbol=args.symbol,
    )
    (output_dir / "walk_forward_summary.txt").write_text(
        summary + "\n", encoding="utf-8"
    )
    sys.stdout.write(summary + "\n")
    sys.stdout.write(f"\nOutputs written to: {output_dir}\n")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select forecast parameters on prior spans and score the next span."
    )
    parser.add_argument(
        "--metrics",
        default="outputs_dmd_robustness_2025_2026/forecast_model_metrics.csv",
        help="Forecast metrics CSV produced by forecast-research.",
    )
    parser.add_argument(
        "--span-order",
        default="",
        help="Comma-separated chronological span labels. Defaults to first CSV order.",
    )
    parser.add_argument("--symbol", default="ALL", help="Metric symbol to walk forward")
    parser.add_argument("--train-spans", type=int, default=2)
    parser.add_argument("--min-train-trades", type=int, default=5)
    parser.add_argument("--coverage-floors", default="0.01,0.05,0.10,0.20,0.40")
    parser.add_argument("--output-dir", default="outputs_dmd_walk_forward_2025_2026")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def parse_span_order(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def read_metrics_csv(path: Path) -> list[ForecastMetric]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} does not contain metrics")
    return [metric_from_row(row) for row in rows]


def metric_from_row(row: dict[str, str]) -> ForecastMetric:
    return ForecastMetric(
        span=row["span"],
        symbol=row["symbol"],
        bar_minutes=int(row["bar_minutes"]),
        horizon_bars=int(row["horizon_bars"]),
        history_bars=int(row["history_bars"]),
        model=row["model"],
        observations=int(row["observations"]),
        trades=int(row["trades"]),
        coverage=float(row["coverage"]),
        directional_accuracy=float(row["directional_accuracy"]),
        mean_signed_edge_bps=float(row["mean_signed_edge_bps"]),
        total_signed_edge_bps=float(row["total_signed_edge_bps"]),
        rmse_bps=float(row["rmse_bps"]),
        mae_bps=float(row["mae_bps"]),
        correlation=float(row["correlation"]),
        mean_forecast_bps=float(row["mean_forecast_bps"]),
        mean_actual_bps=float(row["mean_actual_bps"]),
        mean_confidence=float(row["mean_confidence"]),
    )


def infer_span_order(metrics: list[ForecastMetric]) -> list[str]:
    order: list[str] = []
    seen: set[str] = set()
    for metric in metrics:
        if metric.span not in seen:
            order.append(metric.span)
            seen.add(metric.span)
    return order


def walk_forward_select(
    metrics: list[ForecastMetric],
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

    by_span_config = index_metrics(metrics, symbol=symbol)
    selections: list[WalkForwardSelection] = []
    for floor in coverage_floors:
        for test_index in range(train_span_count, len(span_order)):
            train_spans = tuple(span_order[test_index - train_span_count : test_index])
            test_span = span_order[test_index]
            candidates = aggregate_train_candidates(
                by_span_config,
                train_spans=train_spans,
                coverage_floor=floor,
                min_train_trades=min_train_trades,
            )
            for train_metric in candidates:
                test_metric = by_span_config.get((test_span, config_key(train_metric)))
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


def index_metrics(
    metrics: list[ForecastMetric],
    *,
    symbol: str,
) -> dict[tuple[str, ConfigKey], ForecastMetric]:
    indexed: dict[tuple[str, ConfigKey], ForecastMetric] = {}
    for metric in metrics:
        if metric.symbol == symbol:
            indexed[(metric.span, config_key(metric))] = metric
    return indexed


def aggregate_train_candidates(
    indexed: dict[tuple[str, ConfigKey], ForecastMetric],
    *,
    train_spans: tuple[str, ...],
    coverage_floor: float,
    min_train_trades: int,
) -> list[ForecastMetric]:
    keys = sorted({key for span, key in indexed if span in train_spans})
    candidates: list[ForecastMetric] = []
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


def config_key(metric: ForecastMetric) -> ConfigKey:
    return (
        metric.model,
        metric.bar_minutes,
        metric.horizon_bars,
        metric.history_bars,
    )


def aggregate_metrics(
    metrics: list[ForecastMetric],
    *,
    span: str,
    symbol: str,
) -> ForecastMetric:
    if not metrics:
        raise ValueError("at least one metric is required")
    first = metrics[0]
    observations = int(sum(metric.observations for metric in metrics))
    trades = int(sum(metric.trades for metric in metrics))
    total_edge = float(sum(metric.total_signed_edge_bps for metric in metrics))
    coverage = trades / observations if observations else 0.0
    accuracy_numerator = sum(
        metric.directional_accuracy * metric.trades
        for metric in metrics
        if np.isfinite(metric.directional_accuracy)
    )
    directional_accuracy = accuracy_numerator / trades if trades else float("nan")
    return ForecastMetric(
        span=span,
        symbol=symbol,
        bar_minutes=first.bar_minutes,
        horizon_bars=first.horizon_bars,
        history_bars=first.history_bars,
        model=first.model,
        observations=observations,
        trades=trades,
        coverage=coverage,
        directional_accuracy=directional_accuracy,
        mean_signed_edge_bps=total_edge / trades if trades else float("nan"),
        total_signed_edge_bps=total_edge,
        rmse_bps=aggregate_rmse(metrics),
        mae_bps=aggregate_weighted_mean(
            [(metric.mae_bps, metric.observations) for metric in metrics]
        ),
        correlation=aggregate_weighted_mean(
            [(metric.correlation, metric.observations) for metric in metrics]
        ),
        mean_forecast_bps=aggregate_weighted_mean(
            [(metric.mean_forecast_bps, metric.observations) for metric in metrics]
        ),
        mean_actual_bps=aggregate_weighted_mean(
            [(metric.mean_actual_bps, metric.observations) for metric in metrics]
        ),
        mean_confidence=aggregate_weighted_mean(
            [(metric.mean_confidence, metric.observations) for metric in metrics]
        ),
    )


def summarize_walk_forward(
    selections: list[WalkForwardSelection],
) -> list[WalkForwardResult]:
    floors = sorted({selection.coverage_floor for selection in selections})
    results: list[WalkForwardResult] = []
    for floor in floors:
        floor_selections = [
            selection for selection in selections if selection.coverage_floor == floor
        ]
        test_metrics = [selection.test_metric for selection in floor_selections]
        combined = aggregate_metrics(test_metrics, span="WALK_FORWARD", symbol="ALL")
        counts = Counter(
            config_label(selection.config) for selection in floor_selections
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
                selections=len(floor_selections),
                selected_configs=", ".join(
                    f"{label} x{count}" for label, count in sorted(counts.items())
                ),
            )
        )
    return results


def aggregate_rmse(metrics: list[ForecastMetric]) -> float:
    finite = [
        (metric.rmse_bps, metric.observations)
        for metric in metrics
        if np.isfinite(metric.rmse_bps) and metric.observations > 0
    ]
    if not finite:
        return float("nan")
    numerator = sum(value * value * weight for value, weight in finite)
    denominator = sum(weight for _, weight in finite)
    return float(np.sqrt(numerator / denominator))


def aggregate_weighted_mean(values: list[tuple[float, int]]) -> float:
    finite = [
        (value, weight) for value, weight in values if np.isfinite(value) and weight > 0
    ]
    if not finite:
        return float("nan")
    numerator = sum(value * weight for value, weight in finite)
    denominator = sum(weight for _, weight in finite)
    return float(numerator / denominator)


def config_label(config: ConfigKey) -> str:
    model, bar_minutes, horizon_bars, history_bars = config
    return f"{model} {bar_minutes}m h{horizon_bars} hist{history_bars}"


def write_outputs(
    output_dir: Path,
    selections: list[WalkForwardSelection],
    results: list[WalkForwardResult],
    *,
    metrics_path: Path,
    span_order: list[str],
    train_span_count: int,
    min_train_trades: int,
    symbol: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_selections_csv(output_dir / "walk_forward_selections.csv", selections)
    write_results_csv(output_dir / "walk_forward_results.csv", results)
    plot_walk_forward_edge(output_dir / "walk_forward_edge_by_floor.png", results)
    plot_walk_forward_span_edges(
        output_dir / "walk_forward_edge_by_test_span.png", selections
    )
    plot_selected_configs(output_dir / "walk_forward_selected_configs.png", selections)
    write_manifest(
        output_dir / "walk_forward_manifest.txt",
        metrics_path=metrics_path,
        span_order=span_order,
        train_span_count=train_span_count,
        min_train_trades=min_train_trades,
        symbol=symbol,
        selections=selections,
    )


def write_selections_csv(path: Path, selections: list[WalkForwardSelection]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "coverage_floor",
                "train_spans",
                "test_span",
                "selected_model",
                "bar_minutes",
                "horizon_bars",
                "history_bars",
                "train_trades",
                "train_coverage",
                "train_directional_accuracy",
                "train_mean_signed_edge_bps",
                "test_observations",
                "test_trades",
                "test_coverage",
                "test_directional_accuracy",
                "test_mean_signed_edge_bps",
                "test_total_signed_edge_bps",
                "test_rmse_bps",
                "test_correlation",
            ]
        )
        for selection in selections:
            model, bar_minutes, horizon_bars, history_bars = selection.config
            writer.writerow(
                [
                    selection.coverage_floor,
                    ";".join(selection.train_spans),
                    selection.test_span,
                    model,
                    bar_minutes,
                    horizon_bars,
                    history_bars,
                    selection.train_metric.trades,
                    selection.train_metric.coverage,
                    selection.train_metric.directional_accuracy,
                    selection.train_metric.mean_signed_edge_bps,
                    selection.test_metric.observations,
                    selection.test_metric.trades,
                    selection.test_metric.coverage,
                    selection.test_metric.directional_accuracy,
                    selection.test_metric.mean_signed_edge_bps,
                    selection.test_metric.total_signed_edge_bps,
                    selection.test_metric.rmse_bps,
                    selection.test_metric.correlation,
                ]
            )


def write_results_csv(path: Path, results: list[WalkForwardResult]) -> None:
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
                "selections",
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
                    result.selections,
                    result.selected_configs,
                ]
            )


def write_manifest(
    path: Path,
    *,
    metrics_path: Path,
    span_order: list[str],
    train_span_count: int,
    min_train_trades: int,
    symbol: str,
    selections: list[WalkForwardSelection],
) -> None:
    lines = [
        "Walk-forward research run",
        f"Metrics: {metrics_path}",
        "Span order: " + ", ".join(span_order),
        f"Symbol: {symbol}",
        f"Rolling train spans: {train_span_count}",
        f"Minimum training trades: {min_train_trades}",
        f"Selections: {len(selections)}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_summary(
    selections: list[WalkForwardSelection],
    results: list[WalkForwardResult],
    *,
    metrics_path: Path,
    span_order: list[str],
    train_span_count: int,
    min_train_trades: int,
    symbol: str,
) -> str:
    lines = [
        "Walk-forward forecast-parameter selection",
        f"Metrics: {metrics_path}",
        "Span order: " + ", ".join(span_order),
        f"Symbol: {symbol}",
        f"Rolling training spans: {train_span_count}",
        f"Minimum training trades: {min_train_trades}",
        "",
        "Walk-forward result by training coverage floor:",
        (
            f"{'floor':>7} {'tests':>5} {'trades':>7} {'coverage':>9} "
            f"{'accuracy':>9} {'edge':>10} {'total_edge':>11}"
        ),
    ]
    for result in results:
        lines.append(
            f"{result.coverage_floor:>6.1%} {result.test_spans:>5} "
            f"{result.trades:>7} {result.coverage:>8.2%} "
            f"{result.directional_accuracy:>8.2%} "
            f"{result.mean_signed_edge_bps:>9.3f} "
            f"{result.total_signed_edge_bps:>10.3f}"
        )

    lines.extend(["", "Selected configs by floor:"])
    for result in results:
        lines.append(f"{result.coverage_floor:.1%}: {result.selected_configs}")

    lines.extend(["", "Selections:"])
    lines.append(
        f"{'floor':>7} {'test':<9} {'selected':<34} {'train_edge':>10} "
        f"{'train_cov':>9} {'test_edge':>10} {'test_cov':>9} {'test_acc':>9}"
    )
    for selection in selections:
        lines.append(
            f"{selection.coverage_floor:>6.1%} {selection.test_span:<9} "
            f"{config_label(selection.config):<34} "
            f"{selection.train_metric.mean_signed_edge_bps:>9.3f} "
            f"{selection.train_metric.coverage:>8.2%} "
            f"{selection.test_metric.mean_signed_edge_bps:>9.3f} "
            f"{selection.test_metric.coverage:>8.2%} "
            f"{selection.test_metric.directional_accuracy:>8.2%}"
        )
    return "\n".join(lines)


def plot_walk_forward_edge(path: Path, results: list[WalkForwardResult]) -> None:
    floors = [f"{result.coverage_floor:.0%}" for result in results]
    edges = [result.mean_signed_edge_bps for result in results]
    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.bar(floors, edges, color="#1f77b4")
    axis.axhline(0.0, color="#444444", linewidth=1)
    axis.set_xlabel("Training coverage floor")
    axis.set_ylabel("Walk-forward mean signed edge, bps")
    axis.set_title("Walk-forward result by selection coverage floor")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_walk_forward_span_edges(
    path: Path, selections: list[WalkForwardSelection]
) -> None:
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
    axis.set_title("Walk-forward selected edge by test span")
    axis.grid(alpha=0.25)
    axis.legend(title="Coverage floor", loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_selected_configs(path: Path, selections: list[WalkForwardSelection]) -> None:
    counts = Counter(config_label(selection.config) for selection in selections)
    labels = [label for label, _ in counts.most_common()]
    values = [count for _, count in counts.most_common()]
    fig, axis = plt.subplots(figsize=(11, max(5, 0.5 * len(labels))))
    axis.barh(labels[::-1], values[::-1], color="#2ca02c")
    axis.set_xlabel("Selection count")
    axis.set_title("Walk-forward selected configurations")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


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
