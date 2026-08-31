from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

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
    parse_utc,
)
from commodity_feature_backtest.features import local_linear_kalman
from commodity_feature_backtest.forecasting import (
    hankel_dmd_return_forecast,
    nadaraya_watson_return_forecast,
    persistence_return_forecast,
    return_forecast_confidence,
    ssa_recurrent_forecast,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]

ForecastKind = Literal["random_walk", "persistence", "kalman", "nw", "ssa", "dmd"]

DEFAULT_SPANS = "2025_q1:2025-01-02:2025-04-01,2026_ytd:2026-01-02:2026-08-01"
DEFAULT_MODELS = "random_walk,persistence,kalman,nw,ssa,dmd"


@dataclass(frozen=True)
class DateSpan:
    label: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ForecastSpec:
    name: str
    kind: ForecastKind
    lags: int = 0
    bandwidth: float = 0.0
    window: int = 0
    components: int = 0
    rank: int = 0


@dataclass(frozen=True)
class ForecastMetric:
    span: str
    symbol: str
    bar_minutes: int
    horizon_bars: int
    history_bars: int
    model: str
    observations: int
    trades: int
    coverage: float
    directional_accuracy: float
    mean_signed_edge_bps: float
    total_signed_edge_bps: float
    rmse_bps: float
    mae_bps: float
    correlation: float
    mean_forecast_bps: float
    mean_actual_bps: float
    mean_confidence: float


@dataclass(frozen=True)
class ForecastEvaluation:
    metric: ForecastMetric
    actual_returns: FloatArray
    forecast_returns: FloatArray
    thresholds: FloatArray
    confidences: FloatArray


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    project_root = Path(__file__).resolve().parents[2]
    cache_dir = resolve_path(project_root, args.cache_dir)
    output_dir = resolve_path(project_root, args.output_dir)
    spans = parse_spans(args.spans)
    bar_minutes = parse_int_list(args.bar_minutes)
    horizons = parse_int_list(args.horizons)
    history_bars = parse_int_list(args.history_bars)
    symbols = parse_symbols(args.symbols)
    coverage_floors = parse_nonnegative_float_list(args.coverage_floors)
    specs = build_specs(args, model_kinds=parse_model_kinds(args.models))

    evaluations: list[ForecastEvaluation] = []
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
                if candles.size < min(history_bars) + max(horizons) + 2:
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

            evaluations.extend(
                run_forecast_research(
                    span=span.label,
                    candles_by_symbol=candles_by_symbol,
                    bar_minutes=minutes,
                    horizons=horizons,
                    history_bars=history_bars,
                    specs=specs,
                    max_origins_per_symbol=args.max_origins_per_symbol,
                    threshold_sigma=args.threshold_sigma,
                    cost_bps=args.cost_bps,
                )
            )

    if not evaluations:
        raise SystemExit("no forecast evaluations were produced")

    evaluations.extend(overall_evaluations(evaluations, cost_bps=args.cost_bps))
    metrics = [evaluation.metric for evaluation in evaluations]
    write_outputs(
        output_dir,
        metrics,
        evaluations,
        spans=spans,
        bar_minutes=bar_minutes,
        max_origins_per_symbol=args.max_origins_per_symbol,
        coverage_floors=coverage_floors,
        skipped=skipped,
    )
    summary = format_summary(
        metrics,
        spans=spans,
        bar_minutes=bar_minutes,
        max_origins_per_symbol=args.max_origins_per_symbol,
        coverage_floors=coverage_floors,
        skipped=skipped,
    )
    (output_dir / "forecast_summary.txt").write_text(summary + "\n", encoding="utf-8")
    sys.stdout.write(summary + "\n")
    sys.stdout.write(f"\nOutputs written to: {output_dir}\n")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest direct analogue, SSA, and DMD commodity return forecasts."
    )
    parser.add_argument(
        "--spans", default=DEFAULT_SPANS, help="label:start:end triples"
    )
    parser.add_argument(
        "--symbols",
        default=",".join(INSTRUMENTS),
        help="Comma-separated aliases or Dukascopy instruments",
    )
    parser.add_argument(
        "--bar-minutes", default="15,60", help="Comma-separated bar sizes"
    )
    parser.add_argument("--horizons", default="1,4,8", help="Forecast horizons in bars")
    parser.add_argument(
        "--history-bars",
        default="384,1536",
        help="Comma-separated causal history lengths per forecast",
    )
    parser.add_argument("--nw-lags", default="12,24")
    parser.add_argument("--nw-bandwidths", default="1.0,2.0")
    parser.add_argument("--ssa-windows", default="24,48")
    parser.add_argument("--ssa-components", default="2")
    parser.add_argument("--dmd-windows", default="12,24")
    parser.add_argument("--dmd-ranks", default="2")
    parser.add_argument(
        "--models", default=DEFAULT_MODELS, help="Comma-separated model kinds"
    )
    parser.add_argument("--coverage-floors", default="0.01,0.05,0.10,0.20")
    parser.add_argument("--max-origins-per-symbol", type=int, default=120)
    parser.add_argument("--threshold-sigma", type=float, default=0.10)
    parser.add_argument("--cost-bps", type=float, default=0.5)
    parser.add_argument(
        "--timeout", type=float, default=20.0, help="HTTP timeout in seconds"
    )
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", default="outputs_forecast_2025_2026")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def parse_spans(value: str) -> list[DateSpan]:
    spans: list[DateSpan] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"invalid span {item!r}; expected label:start:end")
        label, start, end = parts
        if not label:
            raise ValueError("span labels must not be empty")
        parsed = DateSpan(label, parse_utc(start), parse_utc(end))
        if parsed.end <= parsed.start:
            raise ValueError(f"span {label!r} end must be after start")
        spans.append(parsed)
    if not spans:
        raise ValueError("at least one span is required")
    return spans


def parse_int_list(value: str) -> list[int]:
    parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not parsed:
        raise ValueError("at least one integer is required")
    if any(item < 1 for item in parsed):
        raise ValueError("integer lists must contain only positive values")
    return sorted(set(parsed))


def parse_float_list(value: str) -> list[float]:
    parsed = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not parsed:
        raise ValueError("at least one float is required")
    if any(item <= 0.0 for item in parsed):
        raise ValueError("float lists must contain only positive values")
    return sorted(set(parsed))


def parse_nonnegative_float_list(value: str) -> list[float]:
    parsed = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not parsed:
        raise ValueError("at least one coverage floor is required")
    if any(item < 0.0 or item > 1.0 for item in parsed):
        raise ValueError("coverage floors must be between 0 and 1")
    return sorted(set(parsed))


def parse_model_kinds(value: str) -> set[ForecastKind]:
    allowed: set[ForecastKind] = {
        "random_walk",
        "persistence",
        "kalman",
        "nw",
        "ssa",
        "dmd",
    }
    allowed_values = set(allowed)
    requested = {item.strip() for item in value.split(",") if item.strip()}
    if not requested:
        raise ValueError("at least one model kind is required")
    unknown = sorted(requested - allowed_values)
    if unknown:
        raise ValueError("unknown model kinds: " + ", ".join(unknown))
    return {kind for kind in allowed if kind in requested}


def build_specs(
    args: argparse.Namespace, *, model_kinds: set[ForecastKind]
) -> list[ForecastSpec]:
    specs: list[ForecastSpec] = []
    if "random_walk" in model_kinds:
        specs.append(ForecastSpec("random_walk", "random_walk"))
    if "persistence" in model_kinds:
        specs.append(ForecastSpec("persistence", "persistence"))
    if "kalman" in model_kinds:
        specs.append(ForecastSpec("kalman_slope", "kalman"))
    if "nw" in model_kinds:
        for lags in parse_int_list(args.nw_lags):
            for bandwidth in parse_float_list(args.nw_bandwidths):
                specs.append(
                    ForecastSpec(
                        f"nw_l{lags}_b{number_key(bandwidth)}",
                        "nw",
                        lags=lags,
                        bandwidth=bandwidth,
                    )
                )
    if "ssa" in model_kinds:
        for window in parse_int_list(args.ssa_windows):
            for components in parse_int_list(args.ssa_components):
                specs.append(
                    ForecastSpec(
                        f"ssa_w{window}_r{components}",
                        "ssa",
                        window=window,
                        components=components,
                    )
                )
    if "dmd" in model_kinds:
        for window in parse_int_list(args.dmd_windows):
            for rank in parse_int_list(args.dmd_ranks):
                specs.append(
                    ForecastSpec(
                        f"dmd_w{window}_r{rank}", "dmd", window=window, rank=rank
                    )
                )
    if not specs:
        raise ValueError("at least one forecast spec is required")
    return specs


def number_key(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def run_forecast_research(
    *,
    span: str,
    candles_by_symbol: dict[str, CandleData],
    bar_minutes: int,
    horizons: list[int],
    history_bars: list[int],
    specs: list[ForecastSpec],
    max_origins_per_symbol: int,
    threshold_sigma: float,
    cost_bps: float,
) -> list[ForecastEvaluation]:
    if max_origins_per_symbol < 1:
        raise ValueError("max_origins_per_symbol must be positive")
    if threshold_sigma < 0.0:
        raise ValueError("threshold_sigma must be non-negative")

    evaluations: list[ForecastEvaluation] = []
    for candles in candles_by_symbol.values():
        for horizon in horizons:
            for history in history_bars:
                evaluations.extend(
                    evaluate_symbol_forecasts(
                        span=span,
                        candles=candles,
                        bar_minutes=bar_minutes,
                        horizon=horizon,
                        history_bars=history,
                        specs=specs,
                        max_origins=max_origins_per_symbol,
                        threshold_sigma=threshold_sigma,
                        cost_bps=cost_bps,
                    )
                )
    return evaluations


def evaluate_symbol_forecasts(
    *,
    span: str,
    candles: CandleData,
    bar_minutes: int,
    horizon: int,
    history_bars: int,
    specs: list[ForecastSpec],
    max_origins: int,
    threshold_sigma: float,
    cost_bps: float,
) -> list[ForecastEvaluation]:
    log_close = np.log(candles.close)
    returns = np.diff(log_close)
    origins = sample_origin_indices(history_bars, log_close.size - horizon, max_origins)
    if origins.size == 0:
        return []

    actual = log_close[origins + horizon] - log_close[origins]
    thresholds = forecast_thresholds(
        returns,
        origins,
        history_bars=history_bars,
        horizon=horizon,
        threshold_sigma=threshold_sigma,
        cost_bps=cost_bps,
    )
    evaluations: list[ForecastEvaluation] = []
    for spec in specs:
        forecasts = np.full(origins.size, np.nan, dtype=np.float64)
        confidences = np.full(origins.size, np.nan, dtype=np.float64)
        for row, origin in enumerate(origins):
            history_returns = returns[origin - history_bars : origin]
            history_prices = log_close[origin - history_bars : origin + 1]
            forecast = forecast_for_spec(
                spec,
                history_returns=history_returns,
                history_prices=history_prices,
                horizon=horizon,
            )
            forecasts[row] = forecast
            if np.isfinite(forecast):
                confidences[row] = return_forecast_confidence(
                    forecast,
                    history_returns,
                    horizon=horizon,
                )
        metric = metric_from_forecasts(
            span=span,
            symbol=candles.symbol,
            bar_minutes=bar_minutes,
            horizon=horizon,
            history_bars=history_bars,
            model=spec.name,
            actual=actual,
            forecast=forecasts,
            thresholds=thresholds,
            confidences=confidences,
            cost_bps=cost_bps,
        )
        evaluations.append(
            ForecastEvaluation(metric, actual, forecasts, thresholds, confidences)
        )
    return evaluations


def sample_origin_indices(start: int, stop: int, max_count: int) -> IntArray:
    if start >= stop or max_count < 1:
        return np.array([], dtype=np.int_)
    count = stop - start
    if count <= max_count:
        return np.arange(start, stop, dtype=np.int_)
    return np.unique(np.linspace(start, stop - 1, max_count).astype(np.int_))


def forecast_thresholds(
    returns: FloatArray,
    origins: IntArray,
    *,
    history_bars: int,
    horizon: int,
    threshold_sigma: float,
    cost_bps: float,
) -> FloatArray:
    thresholds = np.empty(origins.size, dtype=np.float64)
    cost_threshold = cost_bps / 10_000.0
    for row, origin in enumerate(origins):
        history_returns = returns[origin - history_bars : origin]
        volatility = (
            float(np.std(history_returns, ddof=1)) if history_returns.size > 1 else 0.0
        )
        thresholds[row] = max(
            cost_threshold,
            threshold_sigma * volatility * np.sqrt(float(horizon)),
        )
    return thresholds


def forecast_for_spec(
    spec: ForecastSpec,
    *,
    history_returns: FloatArray,
    history_prices: FloatArray,
    horizon: int,
) -> float:
    try:
        if spec.kind == "random_walk":
            return 0.0
        if spec.kind == "persistence":
            return persistence_return_forecast(history_returns, horizon=horizon)
        if spec.kind == "kalman":
            kalman = local_linear_kalman(
                history_prices,
                level_variance=1e-7,
                slope_variance=1e-9,
            )
            return float(kalman.slope[-1] * horizon)
        if spec.kind == "nw":
            return nadaraya_watson_return_forecast(
                history_returns,
                lags=spec.lags,
                bandwidth=spec.bandwidth,
                horizon=horizon,
            ).mean_return
        if spec.kind == "ssa":
            return ssa_recurrent_forecast(
                history_prices,
                window=spec.window,
                components=spec.components,
                horizon=horizon,
            )
        if spec.kind == "dmd":
            return hankel_dmd_return_forecast(
                history_returns,
                window=spec.window,
                rank=spec.rank,
                horizon=horizon,
            )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return float("nan")
    raise ValueError(f"unknown forecast kind: {spec.kind}")


def metric_from_forecasts(
    *,
    span: str,
    symbol: str,
    bar_minutes: int,
    horizon: int,
    history_bars: int,
    model: str,
    actual: FloatArray,
    forecast: FloatArray,
    thresholds: FloatArray,
    confidences: FloatArray,
    cost_bps: float,
) -> ForecastMetric:
    if not (actual.size == forecast.size == thresholds.size == confidences.size):
        raise ValueError("actual, forecast, thresholds, and confidences must match")
    finite = np.isfinite(actual) & np.isfinite(forecast) & np.isfinite(thresholds)
    actual_values = actual[finite]
    forecast_values = forecast[finite]
    threshold_values = thresholds[finite]
    confidence_values = confidences[finite]
    positions = np.where(
        np.abs(forecast_values) > threshold_values,
        np.sign(forecast_values),
        0.0,
    )
    trade_mask = positions != 0.0
    signed_returns = (
        positions[trade_mask] * actual_values[trade_mask] - cost_bps / 10_000.0
    )
    hits = np.sign(positions[trade_mask]) == np.sign(actual_values[trade_mask])
    errors = forecast_values - actual_values
    return ForecastMetric(
        span=span,
        symbol=symbol,
        bar_minutes=bar_minutes,
        horizon_bars=horizon,
        history_bars=history_bars,
        model=model,
        observations=int(actual_values.size),
        trades=int(np.count_nonzero(trade_mask)),
        coverage=float(np.mean(trade_mask)) if trade_mask.size else 0.0,
        directional_accuracy=float(np.mean(hits)) if hits.size else float("nan"),
        mean_signed_edge_bps=mean_bps(signed_returns),
        total_signed_edge_bps=sum_bps(signed_returns),
        rmse_bps=rmse_bps(errors),
        mae_bps=mae_bps(errors),
        correlation=correlation(forecast_values, actual_values),
        mean_forecast_bps=mean_bps(forecast_values),
        mean_actual_bps=mean_bps(actual_values),
        mean_confidence=finite_mean(confidence_values),
    )


def overall_evaluations(
    evaluations: list[ForecastEvaluation],
    *,
    cost_bps: float,
) -> list[ForecastEvaluation]:
    groups: dict[tuple[str, int, int, int, str], list[ForecastEvaluation]] = {}
    for evaluation in evaluations:
        metric = evaluation.metric
        if metric.symbol == "ALL":
            continue
        key = (
            metric.span,
            metric.bar_minutes,
            metric.horizon_bars,
            metric.history_bars,
            metric.model,
        )
        groups.setdefault(key, []).append(evaluation)

    combined: list[ForecastEvaluation] = []
    for (span, minutes, horizon, history, model), group in sorted(groups.items()):
        actual = np.concatenate([evaluation.actual_returns for evaluation in group])
        forecast = np.concatenate([evaluation.forecast_returns for evaluation in group])
        thresholds = np.concatenate([evaluation.thresholds for evaluation in group])
        confidences = np.concatenate([evaluation.confidences for evaluation in group])
        metric = metric_from_forecasts(
            span=span,
            symbol="ALL",
            bar_minutes=minutes,
            horizon=horizon,
            history_bars=history,
            model=model,
            actual=actual,
            forecast=forecast,
            thresholds=thresholds,
            confidences=confidences,
            cost_bps=cost_bps,
        )
        combined.append(
            ForecastEvaluation(metric, actual, forecast, thresholds, confidences)
        )
    return combined


def mean_bps(values: FloatArray) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.mean(values) * 10_000.0)


def sum_bps(values: FloatArray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.sum(values) * 10_000.0)


def rmse_bps(errors: FloatArray) -> float:
    if errors.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(errors * errors)) * 10_000.0)


def mae_bps(errors: FloatArray) -> float:
    if errors.size == 0:
        return float("nan")
    return float(np.mean(np.abs(errors)) * 10_000.0)


def correlation(left: FloatArray, right: FloatArray) -> float:
    if left.size < 2 or right.size < 2:
        return float("nan")
    left_std = float(np.std(left, ddof=1))
    right_std = float(np.std(right, ddof=1))
    if left_std <= 0.0 or right_std <= 0.0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def finite_mean(values: FloatArray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def write_outputs(
    output_dir: Path,
    metrics: list[ForecastMetric],
    evaluations: list[ForecastEvaluation],
    *,
    spans: list[DateSpan],
    bar_minutes: list[int],
    max_origins_per_symbol: int,
    coverage_floors: list[float],
    skipped: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_metrics_csv(output_dir / "forecast_model_metrics.csv", metrics)
    write_best_by_coverage_csv(
        output_dir / "forecast_best_by_coverage_floor.csv",
        best_by_coverage_floor(metrics, coverage_floors),
    )
    write_best_by_symbol_csv(
        output_dir / "forecast_best_by_symbol.csv",
        best_by_symbol(metrics),
    )
    plot_best_metric_by_model(
        metrics,
        output_dir / "forecast_best_edge_by_model.png",
        metric_name="mean_signed_edge_bps",
        title="Best signed edge by model",
        label="Mean signed edge, bps",
        lower_is_better=False,
    )
    plot_best_metric_by_model(
        metrics,
        output_dir / "forecast_best_accuracy_by_model.png",
        metric_name="directional_accuracy",
        title="Best directional accuracy by model",
        label="Directional trade accuracy",
        lower_is_better=False,
    )
    plot_best_metric_by_model(
        metrics,
        output_dir / "forecast_best_rmse_by_model.png",
        metric_name="rmse_bps",
        title="Best return RMSE by model",
        label="RMSE, bps",
        lower_is_better=True,
    )
    plot_accuracy_edge_scatter(
        metrics, output_dir / "forecast_accuracy_edge_scatter.png"
    )
    plot_edge_heatmap(metrics, output_dir / "forecast_edge_heatmap_by_timeframe.png")
    plot_top_configs(metrics, output_dir / "forecast_top_signed_edge_configs.png")
    plot_coverage_floor_edge(
        best_by_coverage_floor(metrics, coverage_floors),
        output_dir / "forecast_edge_by_coverage_floor.png",
    )
    write_run_manifest(
        output_dir / "forecast_run_manifest.txt",
        spans=spans,
        bar_minutes=bar_minutes,
        max_origins_per_symbol=max_origins_per_symbol,
        skipped=skipped,
        evaluations=evaluations,
    )


def write_metrics_csv(path: Path, metrics: list[ForecastMetric]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "span",
                "symbol",
                "bar_minutes",
                "horizon_bars",
                "history_bars",
                "model",
                "observations",
                "trades",
                "coverage",
                "directional_accuracy",
                "mean_signed_edge_bps",
                "total_signed_edge_bps",
                "rmse_bps",
                "mae_bps",
                "correlation",
                "mean_forecast_bps",
                "mean_actual_bps",
                "mean_confidence",
            ]
        )
        for metric in metrics:
            writer.writerow(
                [
                    metric.span,
                    metric.symbol,
                    metric.bar_minutes,
                    metric.horizon_bars,
                    metric.history_bars,
                    metric.model,
                    metric.observations,
                    metric.trades,
                    metric.coverage,
                    metric.directional_accuracy,
                    metric.mean_signed_edge_bps,
                    metric.total_signed_edge_bps,
                    metric.rmse_bps,
                    metric.mae_bps,
                    metric.correlation,
                    metric.mean_forecast_bps,
                    metric.mean_actual_bps,
                    metric.mean_confidence,
                ]
            )


def write_best_by_coverage_csv(
    path: Path,
    rows: list[tuple[float, ForecastMetric]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "coverage_floor",
                "span",
                "model",
                "bar_minutes",
                "horizon_bars",
                "history_bars",
                "observations",
                "trades",
                "coverage",
                "directional_accuracy",
                "mean_signed_edge_bps",
                "rmse_bps",
                "correlation",
            ]
        )
        for floor, metric in rows:
            writer.writerow(
                [
                    floor,
                    metric.span,
                    metric.model,
                    metric.bar_minutes,
                    metric.horizon_bars,
                    metric.history_bars,
                    metric.observations,
                    metric.trades,
                    metric.coverage,
                    metric.directional_accuracy,
                    metric.mean_signed_edge_bps,
                    metric.rmse_bps,
                    metric.correlation,
                ]
            )


def write_best_by_symbol_csv(path: Path, rows: list[ForecastMetric]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "symbol",
                "span",
                "model",
                "bar_minutes",
                "horizon_bars",
                "history_bars",
                "observations",
                "trades",
                "coverage",
                "directional_accuracy",
                "mean_signed_edge_bps",
                "rmse_bps",
                "correlation",
            ]
        )
        for metric in rows:
            writer.writerow(
                [
                    metric.symbol,
                    metric.span,
                    metric.model,
                    metric.bar_minutes,
                    metric.horizon_bars,
                    metric.history_bars,
                    metric.observations,
                    metric.trades,
                    metric.coverage,
                    metric.directional_accuracy,
                    metric.mean_signed_edge_bps,
                    metric.rmse_bps,
                    metric.correlation,
                ]
            )


def write_run_manifest(
    path: Path,
    *,
    spans: list[DateSpan],
    bar_minutes: list[int],
    max_origins_per_symbol: int,
    skipped: list[str],
    evaluations: list[ForecastEvaluation],
) -> None:
    lines = [
        "Forecast research run",
        "Spans:",
        *[
            f"- {span.label}: {span.start.isoformat()} to {span.end.isoformat()}"
            for span in spans
        ],
        "Bar sizes: " + ", ".join(f"{minutes}m" for minutes in bar_minutes),
        f"Max origins per symbol/config: {max_origins_per_symbol}",
        f"Evaluations written: {len(evaluations)}",
    ]
    if skipped:
        lines.append("Skipped: " + ", ".join(skipped))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_summary(
    metrics: list[ForecastMetric],
    *,
    spans: list[DateSpan],
    bar_minutes: list[int],
    max_origins_per_symbol: int,
    coverage_floors: list[float],
    skipped: list[str],
) -> str:
    overall = [
        metric
        for metric in metrics
        if metric.symbol == "ALL" and metric.observations > 0 and metric.trades > 0
    ]
    rmse_candidates = [
        metric
        for metric in metrics
        if metric.symbol == "ALL" and np.isfinite(metric.rmse_bps)
    ]
    best_edge = sorted(overall, key=edge_sort_key)[0]
    best_accuracy = sorted(
        [metric for metric in overall if np.isfinite(metric.directional_accuracy)],
        key=accuracy_sort_key,
    )[0]
    best_rmse = sorted(rmse_candidates, key=rmse_sort_key)[0]

    lines = [
        "Analogue/SSA/DMD forecast research",
        "Spans: "
        + ", ".join(
            f"{span.label}={span.start.date().isoformat()}..{span.end.date().isoformat()}"
            for span in spans
        ),
        "Bar sizes: " + ", ".join(f"{minutes}m" for minutes in bar_minutes),
        f"Max origins per symbol/config: {max_origins_per_symbol}",
        f"Best signed edge: {describe_metric(best_edge)}",
        f"Best directional accuracy: {describe_metric(best_accuracy)}",
        f"Best return RMSE: {describe_metric(best_rmse)}",
    ]
    if skipped:
        lines.append("Skipped: " + ", ".join(skipped))

    lines.extend(["", "Best signed edge by minimum coverage:"])
    lines.append(f"{'floor':>7} " + config_table_header())
    for floor, metric in best_by_coverage_floor(metrics, coverage_floors):
        lines.append(f"{floor:>6.1%} " + config_table_row(metric))

    lines.extend(["", "Top signed-edge configurations:"])
    lines.append(config_table_header())
    for metric in sorted(overall, key=edge_sort_key)[:12]:
        lines.append(config_table_row(metric))

    lines.extend(["", "Top directional-accuracy configurations:"])
    lines.append(config_table_header())
    for metric in sorted(overall, key=accuracy_sort_key)[:12]:
        lines.append(config_table_row(metric))

    lines.extend(["", "Best RMSE configurations, including zero-return baseline:"])
    lines.append(config_table_header())
    for metric in sorted(rmse_candidates, key=rmse_sort_key)[:12]:
        lines.append(config_table_row(metric))

    lines.extend(["", "Best signed-edge configuration by symbol:"])
    lines.append(symbol_table_header())
    for metric in best_by_symbol(metrics):
        lines.append(symbol_table_row(metric))
    return "\n".join(lines)


def describe_metric(metric: ForecastMetric) -> str:
    return (
        f"{metric.model} span={metric.span} bar={metric.bar_minutes}m "
        f"h={metric.horizon_bars} history={metric.history_bars} "
        f"accuracy={metric.directional_accuracy:.2%} coverage={metric.coverage:.2%} "
        f"edge={metric.mean_signed_edge_bps:.3f}bps rmse={metric.rmse_bps:.3f}bps"
    )


def config_table_header() -> str:
    return (
        f"{'model':<16} {'span':<9} {'bar':>5} {'h':>3} {'hist':>6} "
        f"{'acc':>8} {'cov':>8} {'edge':>9} {'rmse':>9} {'corr':>8}"
    )


def config_table_row(metric: ForecastMetric) -> str:
    return (
        f"{metric.model:<16} {metric.span:<9} {metric.bar_minutes:>4}m "
        f"{metric.horizon_bars:>3} {metric.history_bars:>6} "
        f"{metric.directional_accuracy:>7.2%} {metric.coverage:>7.2%} "
        f"{metric.mean_signed_edge_bps:>8.3f} {metric.rmse_bps:>8.3f} "
        f"{metric.correlation:>8.3f}"
    )


def symbol_table_header() -> str:
    return (
        f"{'model':<16} {'symbol':<9} {'bar':>5} {'h':>3} {'hist':>6} "
        f"{'acc':>8} {'cov':>8} {'edge':>9} {'rmse':>9} {'corr':>8}"
    )


def symbol_table_row(metric: ForecastMetric) -> str:
    return (
        f"{metric.model:<16} {metric.symbol:<9} {metric.bar_minutes:>4}m "
        f"{metric.horizon_bars:>3} {metric.history_bars:>6} "
        f"{metric.directional_accuracy:>7.2%} {metric.coverage:>7.2%} "
        f"{metric.mean_signed_edge_bps:>8.3f} {metric.rmse_bps:>8.3f} "
        f"{metric.correlation:>8.3f}"
    )


def edge_sort_key(metric: ForecastMetric) -> tuple[float, float, int, str]:
    edge = (
        metric.mean_signed_edge_bps
        if np.isfinite(metric.mean_signed_edge_bps)
        else -np.inf
    )
    return (-edge, -metric.coverage, metric.observations, metric.model)


def accuracy_sort_key(metric: ForecastMetric) -> tuple[float, float, float, int, str]:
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


def rmse_sort_key(metric: ForecastMetric) -> tuple[float, float, int, str]:
    rmse = metric.rmse_bps if np.isfinite(metric.rmse_bps) else np.inf
    edge = (
        metric.mean_signed_edge_bps
        if np.isfinite(metric.mean_signed_edge_bps)
        else -np.inf
    )
    return (rmse, -edge, metric.observations, metric.model)


def best_by_coverage_floor(
    metrics: list[ForecastMetric],
    floors: list[float],
) -> list[tuple[float, ForecastMetric]]:
    rows: list[tuple[float, ForecastMetric]] = []
    overall = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and metric.observations > 0
        and metric.trades > 0
        and np.isfinite(metric.mean_signed_edge_bps)
    ]
    for floor in floors:
        candidates = [metric for metric in overall if metric.coverage >= floor]
        if candidates:
            rows.append((floor, sorted(candidates, key=edge_sort_key)[0]))
    return rows


def best_by_symbol(metrics: list[ForecastMetric]) -> list[ForecastMetric]:
    rows: list[ForecastMetric] = []
    symbols = sorted({metric.symbol for metric in metrics if metric.symbol != "ALL"})
    for symbol in symbols:
        candidates = [
            metric
            for metric in metrics
            if metric.symbol == symbol
            and metric.observations > 0
            and metric.trades > 0
            and np.isfinite(metric.mean_signed_edge_bps)
        ]
        if candidates:
            rows.append(sorted(candidates, key=edge_sort_key)[0])
    return rows


def plot_best_metric_by_model(
    metrics: list[ForecastMetric],
    path: Path,
    *,
    metric_name: str,
    title: str,
    label: str,
    lower_is_better: bool,
) -> None:
    selected = best_metric_per_model(
        metrics, metric_name, lower_is_better=lower_is_better
    )
    names = [metric.model for metric in selected]
    values = [float(getattr(metric, metric_name)) for metric in selected]
    fig, axis = plt.subplots(figsize=(11, 6.5))
    axis.barh(names[::-1], values[::-1], color="#1f77b4")
    if metric_name in {"directional_accuracy", "mean_signed_edge_bps"}:
        axis.axvline(
            0.5 if metric_name == "directional_accuracy" else 0.0, color="#444444"
        )
    axis.set_xlabel(label)
    axis.set_title(title)
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def best_metric_per_model(
    metrics: list[ForecastMetric],
    metric_name: str,
    *,
    lower_is_better: bool,
) -> list[ForecastMetric]:
    selected: list[ForecastMetric] = []
    for model in sorted({metric.model for metric in metrics if metric.symbol == "ALL"}):
        model_metrics = [
            metric
            for metric in metrics
            if metric.symbol == "ALL"
            and metric.model == model
            and np.isfinite(getattr(metric, metric_name))
        ]
        if not model_metrics:
            continue
        key = (
            (lambda metric: (float(getattr(metric, metric_name)), -metric.coverage))
            if lower_is_better
            else (
                lambda metric: (-float(getattr(metric, metric_name)), -metric.coverage)
            )
        )
        selected.append(sorted(model_metrics, key=key)[0])
    selected.sort(
        key=lambda metric: float(getattr(metric, metric_name)),
        reverse=not lower_is_better,
    )
    return selected


def plot_accuracy_edge_scatter(metrics: list[ForecastMetric], path: Path) -> None:
    selected = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and metric.trades > 0
        and np.isfinite(metric.directional_accuracy)
        and np.isfinite(metric.mean_signed_edge_bps)
    ]
    fig, axis = plt.subplots(figsize=(11, 7))
    scatter = axis.scatter(
        [metric.directional_accuracy for metric in selected],
        [metric.mean_signed_edge_bps for metric in selected],
        s=[30.0 + 160.0 * metric.coverage for metric in selected],
        c=[metric.bar_minutes for metric in selected],
        cmap="viridis",
        alpha=0.75,
        edgecolors="#222222",
        linewidths=0.35,
    )
    for metric in sorted(selected, key=edge_sort_key)[:8]:
        axis.annotate(
            f"{metric.model} {metric.span} {metric.bar_minutes}m h{metric.horizon_bars}",
            (metric.directional_accuracy, metric.mean_signed_edge_bps),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axis.axvline(0.5, color="#444444", linewidth=1, linestyle="--")
    axis.axhline(0.0, color="#444444", linewidth=1, linestyle="--")
    axis.set_xlabel("Directional trade accuracy")
    axis.set_ylabel("Mean signed edge, bps")
    axis.set_title("Directional accuracy versus signed edge")
    axis.grid(alpha=0.25)
    fig.colorbar(scatter, ax=axis, label="Bar minutes")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_edge_heatmap(metrics: list[ForecastMetric], path: Path) -> None:
    selected = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and metric.trades > 0
        and np.isfinite(metric.mean_signed_edge_bps)
    ]
    models = sorted({metric.model for metric in selected})
    bar_minutes = sorted({metric.bar_minutes for metric in selected})
    matrix = np.full((len(models), len(bar_minutes)), np.nan, dtype=np.float64)
    for row, model in enumerate(models):
        for column, minutes in enumerate(bar_minutes):
            candidates = [
                metric
                for metric in selected
                if metric.model == model and metric.bar_minutes == minutes
            ]
            if candidates:
                matrix[row, column] = sorted(candidates, key=edge_sort_key)[
                    0
                ].mean_signed_edge_bps

    fig, axis = plt.subplots(figsize=(8.5, max(5.5, 0.45 * len(models))))
    finite = matrix[np.isfinite(matrix)]
    limit = (
        max(abs(float(np.min(finite))), abs(float(np.max(finite))))
        if finite.size
        else 1.0
    )
    image = axis.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit)
    axis.set_xticks(
        np.arange(len(bar_minutes)), labels=[f"{minutes}m" for minutes in bar_minutes]
    )
    axis.set_yticks(np.arange(len(models)), labels=models)
    axis.set_title("Best signed edge by model and timeframe")
    for row in range(len(models)):
        for column in range(len(bar_minutes)):
            value = matrix[row, column]
            if np.isfinite(value):
                axis.text(
                    column, row, f"{value:.2f}", ha="center", va="center", fontsize=8
                )
    fig.colorbar(image, ax=axis, label="Mean signed edge, bps")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_top_configs(metrics: list[ForecastMetric], path: Path) -> None:
    selected = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and metric.trades > 0
        and np.isfinite(metric.mean_signed_edge_bps)
    ]
    top = sorted(selected, key=edge_sort_key)[:16]
    labels = [
        (
            f"{metric.model}\n{metric.span} {metric.bar_minutes}m "
            f"h{metric.horizon_bars} hist{metric.history_bars}"
        )
        for metric in top
    ]
    values = [metric.mean_signed_edge_bps for metric in top]
    fig, axis = plt.subplots(figsize=(12, 7))
    axis.barh(labels[::-1], values[::-1], color="#2ca02c")
    axis.axvline(0.0, color="#444444", linewidth=1)
    axis.set_xlabel("Mean signed edge, bps")
    axis.set_title("Top signed-edge configurations")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_coverage_floor_edge(
    rows: list[tuple[float, ForecastMetric]], path: Path
) -> None:
    if not rows:
        return
    labels = [f"{floor:.0%}" for floor, _ in rows]
    values = [metric.mean_signed_edge_bps for _, metric in rows]
    annotations = [
        f"{metric.model}\n{metric.span} {metric.bar_minutes}m h{metric.horizon_bars}"
        for _, metric in rows
    ]
    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.bar(labels, values, color="#1f77b4")
    axis.axhline(0.0, color="#444444", linewidth=1)
    upper = max(values) if values else 1.0
    if upper > 0.0:
        axis.set_ylim(top=upper * 1.22)
    for index, annotation in enumerate(annotations):
        axis.annotate(
            annotation,
            (index, values[index]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axis.set_xlabel("Minimum coverage")
    axis.set_ylabel("Mean signed edge, bps")
    axis.set_title("Best signed edge after coverage floor")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
