from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
from numpy.typing import NDArray

from commodity_feature_backtest.cli import (
    configure_logging,
    interval_from_minutes,
    resolve_path,
)
from commodity_feature_backtest.dukascopy import (
    INSTRUMENTS,
    CandleData,
    load_or_fetch_candles,
    parse_utc,
)
from commodity_feature_backtest.features import local_linear_kalman

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

FloatArray = NDArray[np.float64]

DEFAULT_THRESHOLDS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
DEFAULT_HORIZONS = [1, 2, 4, 8]
DEFAULT_BUCKET_EDGES = np.array(
    [-np.inf, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, np.inf],
    dtype=np.float64,
)


@dataclass(frozen=True)
class KalmanForecastMetric:
    symbol: str
    horizon_bars: int
    threshold: float
    bars: int
    observations: int
    coverage: float
    accuracy: float
    mean_strategy_return_bps: float
    median_strategy_return_bps: float
    mean_future_return_bps: float
    long_share: float
    short_share: float


@dataclass(frozen=True)
class KalmanBucketMetric:
    symbol: str
    horizon_bars: int
    bucket: str
    bucket_midpoint: float
    observations: int
    mean_z: float
    mean_future_return_bps: float
    median_future_return_bps: float
    directional_hit_rate: float


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    project_root = Path(__file__).resolve().parents[2]
    cache_dir = resolve_path(project_root, args.cache_dir)
    output_dir = resolve_path(project_root, args.output_dir)
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    interval = interval_from_minutes(args.bar_minutes)
    symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]
    thresholds = parse_float_list(args.thresholds)
    horizons = parse_int_list(args.horizons)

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
        if candles.size < max(horizons) + 10:
            logging.warning(
                "skipping %s because it has only %s candles", symbol, candles.size
            )
            skipped.append(symbol)
            continue
        candles_by_symbol[candles.symbol] = candles

    if not candles_by_symbol:
        raise SystemExit("no usable Dukascopy candle data was loaded")

    metrics, buckets, z_by_symbol = run_kalman_research(
        candles_by_symbol,
        thresholds=thresholds,
        horizons=horizons,
    )
    write_kalman_outputs(
        output_dir,
        metrics,
        buckets,
        candles_by_symbol,
        z_by_symbol,
        thresholds=thresholds,
        horizons=horizons,
    )
    summary = format_kalman_summary(
        metrics,
        start=start.isoformat(),
        end=end.isoformat(),
        bar_minutes=args.bar_minutes,
        skipped_symbols=skipped,
    )
    (output_dir / "kalman_summary.txt").write_text(summary + "\n", encoding="utf-8")
    sys.stdout.write(summary + "\n")
    sys.stdout.write(f"\nOutputs written to: {output_dir}\n")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research kalman_slope_z as a causal forward-return signal."
    )
    parser.add_argument("--start", default="2024-01-03", help="UTC start date/time")
    parser.add_argument("--end", default="2024-02-01", help="UTC end date/time")
    parser.add_argument(
        "--symbols",
        default=",".join(INSTRUMENTS),
        help="Comma-separated aliases or Dukascopy instruments",
    )
    parser.add_argument(
        "--bar-minutes", type=int, default=15, choices=[1, 5, 15, 30, 60]
    )
    parser.add_argument("--thresholds", default="0,0.5,1,1.5,2,2.5,3")
    parser.add_argument(
        "--horizons", default="1,2,4,8", help="Forward horizons in bars"
    )
    parser.add_argument(
        "--timeout", type=float, default=20.0, help="HTTP timeout in seconds"
    )
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", default="outputs_kalman_jan_2024_15m")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def parse_float_list(value: str) -> list[float]:
    parsed = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not parsed:
        raise ValueError("at least one float value is required")
    return sorted(set(parsed))


def parse_int_list(value: str) -> list[int]:
    parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not parsed:
        raise ValueError("at least one integer value is required")
    if any(item < 1 for item in parsed):
        raise ValueError("horizons must be positive")
    return sorted(set(parsed))


def run_kalman_research(
    candles_by_symbol: dict[str, CandleData],
    *,
    thresholds: list[float],
    horizons: list[int],
) -> tuple[
    list[KalmanForecastMetric],
    list[KalmanBucketMetric],
    dict[str, FloatArray],
]:
    metrics: list[KalmanForecastMetric] = []
    buckets: list[KalmanBucketMetric] = []
    z_by_symbol: dict[str, FloatArray] = {}
    for symbol, candles in sorted(candles_by_symbol.items()):
        kalman = local_linear_kalman(
            np.log(candles.close),
            level_variance=1e-7,
            slope_variance=1e-9,
        )
        slope_z = kalman.slope_z
        z_by_symbol[symbol] = slope_z
        for horizon in horizons:
            metrics.extend(
                evaluate_thresholds(
                    symbol,
                    candles.close,
                    slope_z,
                    thresholds=thresholds,
                    horizon=horizon,
                )
            )
            buckets.extend(
                bucket_forward_returns(symbol, candles.close, slope_z, horizon=horizon)
            )
    metrics.extend(
        overall_kalman_metrics(metrics, thresholds=thresholds, horizons=horizons)
    )
    buckets.extend(overall_bucket_metrics(buckets, horizons=horizons))
    return metrics, buckets, z_by_symbol


def forward_log_returns(close: FloatArray, *, horizon: int) -> FloatArray:
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if close.ndim != 1 or close.size <= horizon:
        raise ValueError("close must be one-dimensional and longer than horizon")
    if np.any(close <= 0.0) or not np.all(np.isfinite(close)):
        raise ValueError("close must contain positive finite prices")
    log_close = np.log(close)
    output = np.full(close.size, np.nan, dtype=np.float64)
    output[:-horizon] = log_close[horizon:] - log_close[:-horizon]
    return output


def evaluate_thresholds(
    symbol: str,
    close: FloatArray,
    slope_z: FloatArray,
    *,
    thresholds: list[float],
    horizon: int,
) -> list[KalmanForecastMetric]:
    forward_returns = forward_log_returns(close, horizon=horizon)
    metrics: list[KalmanForecastMetric] = []
    bars = close.size - horizon
    for threshold in thresholds:
        if threshold < 0.0:
            raise ValueError("thresholds must be non-negative")
        position = np.where(np.abs(slope_z) >= threshold, np.sign(slope_z), 0.0)
        valid = (
            (position != 0.0) & np.isfinite(forward_returns) & (forward_returns != 0.0)
        )
        strategy_returns = position[valid] * forward_returns[valid]
        hits = np.sign(position[valid]) == np.sign(forward_returns[valid])
        long_short_count = int(np.count_nonzero(valid))
        long_count = int(np.count_nonzero(position[valid] > 0.0))
        short_count = int(np.count_nonzero(position[valid] < 0.0))
        metrics.append(
            KalmanForecastMetric(
                symbol=symbol,
                horizon_bars=horizon,
                threshold=threshold,
                bars=bars,
                observations=long_short_count,
                coverage=long_short_count / bars if bars else 0.0,
                accuracy=float(np.mean(hits)) if hits.size else float("nan"),
                mean_strategy_return_bps=mean_bps(strategy_returns),
                median_strategy_return_bps=median_bps(strategy_returns),
                mean_future_return_bps=mean_bps(forward_returns[valid]),
                long_share=long_count / long_short_count if long_short_count else 0.0,
                short_share=short_count / long_short_count if long_short_count else 0.0,
            )
        )
    return metrics


def bucket_forward_returns(
    symbol: str,
    close: FloatArray,
    slope_z: FloatArray,
    *,
    horizon: int,
    bucket_edges: FloatArray = DEFAULT_BUCKET_EDGES,
) -> list[KalmanBucketMetric]:
    forward_returns = forward_log_returns(close, horizon=horizon)
    valid = (
        np.isfinite(slope_z) & np.isfinite(forward_returns) & (forward_returns != 0.0)
    )
    bucket_ids = np.digitize(slope_z, bucket_edges[1:-1], right=False)
    metrics: list[KalmanBucketMetric] = []
    for bucket_id in range(bucket_edges.size - 1):
        bucket_mask = valid & (bucket_ids == bucket_id)
        selected_returns = forward_returns[bucket_mask]
        selected_z = slope_z[bucket_mask]
        bucket_sign = sign_from_bucket(
            bucket_edges[bucket_id], bucket_edges[bucket_id + 1]
        )
        if selected_returns.size and bucket_sign:
            hits = np.sign(selected_returns) == bucket_sign
            hit_rate = float(np.mean(hits))
        else:
            hit_rate = float("nan")
        metrics.append(
            KalmanBucketMetric(
                symbol=symbol,
                horizon_bars=horizon,
                bucket=bucket_label(
                    bucket_edges[bucket_id], bucket_edges[bucket_id + 1]
                ),
                bucket_midpoint=bucket_midpoint(
                    bucket_edges[bucket_id],
                    bucket_edges[bucket_id + 1],
                ),
                observations=int(selected_returns.size),
                mean_z=float(np.mean(selected_z)) if selected_z.size else float("nan"),
                mean_future_return_bps=mean_bps(selected_returns),
                median_future_return_bps=median_bps(selected_returns),
                directional_hit_rate=hit_rate,
            )
        )
    return metrics


def overall_kalman_metrics(
    metrics: list[KalmanForecastMetric],
    *,
    thresholds: list[float],
    horizons: list[int],
) -> list[KalmanForecastMetric]:
    overall: list[KalmanForecastMetric] = []
    for horizon in horizons:
        for threshold in thresholds:
            matching = [
                metric
                for metric in metrics
                if metric.symbol != "ALL"
                and metric.horizon_bars == horizon
                and metric.threshold == threshold
            ]
            observations = int(sum(metric.observations for metric in matching))
            bars = int(sum(metric.bars for metric in matching))
            if not matching or observations == 0:
                continue
            overall.append(
                KalmanForecastMetric(
                    symbol="ALL",
                    horizon_bars=horizon,
                    threshold=threshold,
                    bars=bars,
                    observations=observations,
                    coverage=observations / bars if bars else 0.0,
                    accuracy=weighted_average(
                        [metric.accuracy for metric in matching],
                        [metric.observations for metric in matching],
                    ),
                    mean_strategy_return_bps=weighted_average(
                        [metric.mean_strategy_return_bps for metric in matching],
                        [metric.observations for metric in matching],
                    ),
                    median_strategy_return_bps=float("nan"),
                    mean_future_return_bps=weighted_average(
                        [metric.mean_future_return_bps for metric in matching],
                        [metric.observations for metric in matching],
                    ),
                    long_share=weighted_average(
                        [metric.long_share for metric in matching],
                        [metric.observations for metric in matching],
                    ),
                    short_share=weighted_average(
                        [metric.short_share for metric in matching],
                        [metric.observations for metric in matching],
                    ),
                )
            )
    return overall


def overall_bucket_metrics(
    buckets: list[KalmanBucketMetric],
    *,
    horizons: list[int],
) -> list[KalmanBucketMetric]:
    overall: list[KalmanBucketMetric] = []
    bucket_names = list(dict.fromkeys(bucket.bucket for bucket in buckets))
    for horizon in horizons:
        for bucket_name in bucket_names:
            matching = [
                bucket
                for bucket in buckets
                if bucket.symbol != "ALL"
                and bucket.horizon_bars == horizon
                and bucket.bucket == bucket_name
            ]
            observations = int(sum(bucket.observations for bucket in matching))
            if not matching or observations == 0:
                continue
            first = matching[0]
            overall.append(
                KalmanBucketMetric(
                    symbol="ALL",
                    horizon_bars=horizon,
                    bucket=bucket_name,
                    bucket_midpoint=first.bucket_midpoint,
                    observations=observations,
                    mean_z=weighted_average(
                        [bucket.mean_z for bucket in matching],
                        [bucket.observations for bucket in matching],
                    ),
                    mean_future_return_bps=weighted_average(
                        [bucket.mean_future_return_bps for bucket in matching],
                        [bucket.observations for bucket in matching],
                    ),
                    median_future_return_bps=float("nan"),
                    directional_hit_rate=weighted_average(
                        [bucket.directional_hit_rate for bucket in matching],
                        [bucket.observations for bucket in matching],
                    ),
                )
            )
    return overall


def weighted_average(values: list[float], weights: list[int]) -> float:
    value_array = np.asarray(values, dtype=np.float64)
    weight_array = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(value_array) & (weight_array > 0.0)
    if not np.any(valid):
        return float("nan")
    return float(np.average(value_array[valid], weights=weight_array[valid]))


def mean_bps(returns: FloatArray) -> float:
    if returns.size == 0:
        return float("nan")
    return float(np.mean(returns) * 10_000.0)


def median_bps(returns: FloatArray) -> float:
    if returns.size == 0:
        return float("nan")
    return float(np.median(returns) * 10_000.0)


def sign_from_bucket(left: float, right: float) -> float:
    if right <= 0.0:
        return -1.0
    if left >= 0.0:
        return 1.0
    return 0.0


def bucket_label(left: float, right: float) -> str:
    if np.isneginf(left):
        return f"lt_{right:g}"
    if np.isposinf(right):
        return f"gte_{left:g}"
    return f"{left:g}_to_{right:g}"


def bucket_midpoint(left: float, right: float) -> float:
    if np.isneginf(left):
        return right - 0.5
    if np.isposinf(right):
        return left + 0.5
    return (left + right) / 2.0


def metric_sort_key(
    metric: KalmanForecastMetric,
) -> tuple[int, float, float, float, int, float]:
    valid = int(np.isfinite(metric.accuracy))
    accuracy = metric.accuracy if np.isfinite(metric.accuracy) else -1.0
    return (
        -valid,
        -accuracy,
        -metric.mean_strategy_return_bps,
        -metric.coverage,
        metric.horizon_bars,
        metric.threshold,
    )


def best_metric(metrics: list[KalmanForecastMetric]) -> KalmanForecastMetric:
    overall = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and np.isfinite(metric.accuracy)
        and metric.observations > 0
    ]
    if not overall:
        raise ValueError("no valid Kalman metrics")
    return sorted(overall, key=metric_sort_key)[0]


def best_edge_metric(metrics: list[KalmanForecastMetric]) -> KalmanForecastMetric:
    overall = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and np.isfinite(metric.mean_strategy_return_bps)
        and metric.observations > 0
    ]
    if not overall:
        raise ValueError("no valid Kalman edge metrics")
    return sorted(
        overall,
        key=lambda metric: (
            -metric.mean_strategy_return_bps,
            -metric.accuracy if np.isfinite(metric.accuracy) else 1.0,
            metric.horizon_bars,
            metric.threshold,
        ),
    )[0]


def format_kalman_summary(
    metrics: list[KalmanForecastMetric],
    *,
    start: str,
    end: str,
    bar_minutes: int,
    skipped_symbols: list[str],
) -> str:
    best = best_metric(metrics)
    best_edge = best_edge_metric(metrics)
    overall = [
        metric
        for metric in sorted(metrics, key=metric_sort_key)
        if metric.symbol == "ALL" and np.isfinite(metric.accuracy)
    ]
    lines = [
        f"Kalman slope-z forecast research: {start} to {end}",
        f"Bar size: {bar_minutes} minutes",
        f"Best accuracy: horizon={best.horizon_bars} threshold={best.threshold:g} "
        f"accuracy={best.accuracy:.2%} coverage={best.coverage:.2%} "
        f"mean_edge={best.mean_strategy_return_bps:.3f} bps",
        f"Best mean signed edge: horizon={best_edge.horizon_bars} "
        f"threshold={best_edge.threshold:g} accuracy={best_edge.accuracy:.2%} "
        f"coverage={best_edge.coverage:.2%} "
        f"mean_edge={best_edge.mean_strategy_return_bps:.3f} bps",
    ]
    if skipped_symbols:
        lines.append("Skipped symbols: " + ", ".join(skipped_symbols))
    lines.extend(["", "Overall threshold and horizon ranking:"])
    lines.append(
        f"{'horizon':>7} {'threshold':>9} {'accuracy':>9} {'coverage':>9} "
        f"{'edge_bps':>9} {'long':>7} {'short':>7} {'obs':>7}"
    )
    for metric in overall:
        lines.append(
            f"{metric.horizon_bars:>7} {metric.threshold:>9.2f} "
            f"{metric.accuracy:>8.2%} {metric.coverage:>8.2%} "
            f"{metric.mean_strategy_return_bps:>9.3f} "
            f"{metric.long_share:>6.1%} {metric.short_share:>6.1%} "
            f"{metric.observations:>7}"
        )
    return "\n".join(lines)


def write_kalman_outputs(
    output_dir: Path,
    metrics: list[KalmanForecastMetric],
    buckets: list[KalmanBucketMetric],
    candles_by_symbol: dict[str, CandleData],
    z_by_symbol: dict[str, FloatArray],
    *,
    thresholds: list[float],
    horizons: list[int],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_kalman_metrics_csv(output_dir / "kalman_metrics.csv", metrics)
    write_kalman_buckets_csv(output_dir / "kalman_buckets.csv", buckets)
    (output_dir / "kalman_signal_note.md").write_text(
        format_kalman_note(metrics),
        encoding="utf-8",
    )
    plot_threshold_heatmap(
        metrics,
        output_dir / "kalman_threshold_horizon_accuracy.png",
        thresholds=thresholds,
        horizons=horizons,
        field="accuracy",
        title="Kalman slope-z accuracy by threshold and horizon",
        label="Directional accuracy",
    )
    plot_threshold_heatmap(
        metrics,
        output_dir / "kalman_threshold_horizon_edge.png",
        thresholds=thresholds,
        horizons=horizons,
        field="mean_strategy_return_bps",
        title="Kalman slope-z mean signed edge by threshold and horizon",
        label="Mean signed edge, bps",
    )
    plot_bucket_returns(buckets, output_dir / "kalman_z_bucket_forward_returns.png")
    plot_symbol_accuracy(metrics, output_dir / "kalman_symbol_accuracy.png")
    plot_price_z_panels(
        candles_by_symbol,
        z_by_symbol,
        output_dir / "kalman_price_z_panels.png",
    )


def format_kalman_note(metrics: list[KalmanForecastMetric]) -> str:
    accuracy = best_metric(metrics)
    edge = best_edge_metric(metrics)
    return "\n".join(
        [
            "# Kalman Slope-Z Signal Note",
            "",
            "The filter models log price as a noisy observation of a hidden level and slope.",
            "",
            "```text",
            "state[t] = [level[t], slope[t]]",
            "level[t] = level[t-1] + slope[t-1] + process noise",
            "slope[t] = slope[t-1] + process noise",
            "log_price[t] = level[t] + observation noise",
            "```",
            "",
            "The forecast component is the terminal slope:",
            "",
            "```text",
            "forecast_log_return[t+1] = slope[t]",
            "kalman_slope_z[t] = slope[t] / sqrt(slope_variance[t])",
            "```",
            "",
            "A positive z-score predicts upward continuation; a negative z-score predicts",
            "downward continuation. Larger absolute z-scores mean the slope is large relative",
            "to posterior uncertainty, not that the forecast is guaranteed to be right.",
            "",
            "Current run:",
            "",
            f"- Best accuracy: horizon={accuracy.horizon_bars} threshold={accuracy.threshold:g} "
            f"accuracy={accuracy.accuracy:.2%} edge={accuracy.mean_strategy_return_bps:.3f} bps.",
            f"- Best mean signed edge: horizon={edge.horizon_bars} threshold={edge.threshold:g} "
            f"accuracy={edge.accuracy:.2%} edge={edge.mean_strategy_return_bps:.3f} bps.",
            "",
            "Interpretation: this sample does not show a clean monotonic rule where stronger",
            "absolute z always means better forward returns. Use the signal as a regime/trend",
            "state input and keep testing thresholds, horizons, and commodity-specific behavior.",
            "",
        ]
    )


def write_kalman_metrics_csv(path: Path, metrics: list[KalmanForecastMetric]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "symbol",
                "horizon_bars",
                "threshold",
                "bars",
                "observations",
                "coverage",
                "accuracy",
                "mean_strategy_return_bps",
                "median_strategy_return_bps",
                "mean_future_return_bps",
                "long_share",
                "short_share",
            ]
        )
        for metric in metrics:
            writer.writerow(
                [
                    metric.symbol,
                    metric.horizon_bars,
                    metric.threshold,
                    metric.bars,
                    metric.observations,
                    metric.coverage,
                    metric.accuracy,
                    metric.mean_strategy_return_bps,
                    metric.median_strategy_return_bps,
                    metric.mean_future_return_bps,
                    metric.long_share,
                    metric.short_share,
                ]
            )


def write_kalman_buckets_csv(path: Path, buckets: list[KalmanBucketMetric]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "symbol",
                "horizon_bars",
                "bucket",
                "bucket_midpoint",
                "observations",
                "mean_z",
                "mean_future_return_bps",
                "median_future_return_bps",
                "directional_hit_rate",
            ]
        )
        for bucket in buckets:
            writer.writerow(
                [
                    bucket.symbol,
                    bucket.horizon_bars,
                    bucket.bucket,
                    bucket.bucket_midpoint,
                    bucket.observations,
                    bucket.mean_z,
                    bucket.mean_future_return_bps,
                    bucket.median_future_return_bps,
                    bucket.directional_hit_rate,
                ]
            )


def plot_threshold_heatmap(
    metrics: list[KalmanForecastMetric],
    path: Path,
    *,
    thresholds: list[float],
    horizons: list[int],
    field: str,
    title: str,
    label: str,
) -> None:
    matrix = np.full((len(horizons), len(thresholds)), np.nan, dtype=np.float64)
    lookup = {
        (metric.horizon_bars, metric.threshold): metric
        for metric in metrics
        if metric.symbol == "ALL"
    }
    for row, horizon in enumerate(horizons):
        for column, threshold in enumerate(thresholds):
            metric = lookup.get((horizon, threshold))
            if metric is not None:
                matrix[row, column] = float(getattr(metric, field))

    fig, axis = plt.subplots(figsize=(10, 5.5))
    image = axis.imshow(matrix, aspect="auto", cmap="viridis")
    axis.set_xticks(
        np.arange(len(thresholds)), labels=[f"{item:g}" for item in thresholds]
    )
    axis.set_yticks(np.arange(len(horizons)), labels=[str(item) for item in horizons])
    axis.set_xlabel("Absolute z threshold")
    axis.set_ylabel("Forward horizon, bars")
    axis.set_title(title)
    for row in range(len(horizons)):
        for column in range(len(thresholds)):
            value = matrix[row, column]
            if np.isfinite(value):
                text = f"{value:.1%}" if field == "accuracy" else f"{value:.2f}"
                axis.text(
                    column,
                    row,
                    text,
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                )
    fig.colorbar(image, ax=axis, label=label)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_bucket_returns(buckets: list[KalmanBucketMetric], path: Path) -> None:
    overall = [
        bucket
        for bucket in buckets
        if bucket.symbol == "ALL" and np.isfinite(bucket.mean_future_return_bps)
    ]
    horizons = sorted({bucket.horizon_bars for bucket in overall})
    fig, axis = plt.subplots(figsize=(12, 7))
    for horizon in horizons:
        series = sorted(
            [bucket for bucket in overall if bucket.horizon_bars == horizon],
            key=lambda item: item.bucket_midpoint,
        )
        axis.plot(
            [bucket.bucket_midpoint for bucket in series],
            [bucket.mean_future_return_bps for bucket in series],
            marker="o",
            linewidth=1.4,
            label=f"{horizon} bars",
        )
    axis.axhline(0.0, color="#444444", linewidth=1, linestyle="--")
    axis.axvline(0.0, color="#444444", linewidth=1, linestyle="--")
    axis.set_title("Forward return by Kalman slope-z bucket")
    axis.set_xlabel("Kalman slope-z bucket midpoint")
    axis.set_ylabel("Mean forward return, bps")
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_symbol_accuracy(metrics: list[KalmanForecastMetric], path: Path) -> None:
    best = best_metric(metrics)
    symbols = sorted({metric.symbol for metric in metrics if metric.symbol != "ALL"})
    selected = [
        next(
            metric
            for metric in metrics
            if metric.symbol == symbol
            and metric.horizon_bars == best.horizon_bars
            and metric.threshold == best.threshold
        )
        for symbol in symbols
    ]
    fig, axis = plt.subplots(figsize=(10, 5.5))
    y_positions = np.arange(len(selected))
    accuracies = [metric.accuracy for metric in selected]
    axis.barh(y_positions, accuracies, color="#1f77b4")
    axis.axvline(0.5, color="#444444", linewidth=1, linestyle="--")
    axis.set_yticks(y_positions, labels=[metric.symbol for metric in selected])
    axis.set_xlim(0.0, max(0.65, max(accuracies, default=0.0) + 0.03))
    axis.set_xlabel("Directional accuracy")
    axis.set_title(
        f"Kalman accuracy by commodity, h={best.horizon_bars}, z>={best.threshold:g}"
    )
    axis.grid(axis="x", alpha=0.25)
    for row, metric in enumerate(selected):
        axis.text(
            metric.accuracy + 0.006,
            row,
            f"{metric.accuracy:.1%}, edge {metric.mean_strategy_return_bps:.2f} bps",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_price_z_panels(
    candles_by_symbol: dict[str, CandleData],
    z_by_symbol: dict[str, FloatArray],
    path: Path,
) -> None:
    symbols = sorted(candles_by_symbol)
    fig, axes = plt.subplots(
        len(symbols), 1, figsize=(13, max(7, 2.2 * len(symbols))), sharex=True
    )
    if len(symbols) == 1:
        axes = np.array([axes])
    for axis, symbol in zip(axes, symbols, strict=True):
        candles = candles_by_symbol[symbol]
        timestamps = [
            datetime.fromtimestamp(int(value) / 1000.0, tz=UTC)
            for value in candles.timestamp_ms
        ]
        normalized_price = candles.close / candles.close[0]
        z_values = z_by_symbol[symbol]
        axis.plot(
            timestamps, normalized_price, color="#222222", linewidth=1.1, label="price"
        )
        z_axis = axis.twinx()
        z_axis.plot(
            timestamps, z_values, color="#1f77b4", linewidth=0.9, alpha=0.75, label="z"
        )
        z_axis.axhline(1.0, color="#2ca02c", linewidth=0.8, linestyle="--")
        z_axis.axhline(-1.0, color="#d62728", linewidth=0.8, linestyle="--")
        z_axis.axhline(0.0, color="#777777", linewidth=0.6)
        axis.set_ylabel(symbol)
        z_axis.set_ylabel("slope_z")
        axis.grid(alpha=0.2)
    axes[-1].set_xlabel("UTC time")
    fig.suptitle("Normalized price and Kalman slope-z")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
