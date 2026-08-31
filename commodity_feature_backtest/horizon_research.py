from __future__ import annotations

import argparse
import csv
import logging
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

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
from commodity_feature_backtest.features import (
    average_true_range,
    commodity_channel_index,
    directional_movement_index,
    local_linear_kalman,
    rate_of_change,
    realized_semivariance_jump,
    regression_slope_tstat,
    relative_strength_index,
    shannon_entropy,
    stochastic_k,
    theil_sen_slope,
    variance_ratio,
    williams_r,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]


@dataclass(frozen=True)
class HorizonDataset:
    symbol: str
    horizon_bars: int
    feature_names: list[str]
    features: FloatArray
    labels: IntArray
    forward_returns: FloatArray


@dataclass(frozen=True)
class HorizonModelMetric:
    model: str
    horizon_bars: int
    train_rows: int
    test_rows: int
    observations: int
    trade_count: int
    classification_accuracy: float
    directional_trade_accuracy: float
    coverage: float
    hold_rate: float
    mean_signed_edge_bps: float
    total_signed_edge_bps: float


@dataclass(frozen=True)
class HorizonClassBalance:
    horizon_bars: int
    rows: int
    down_share: float
    hold_share: float
    up_share: float


@dataclass(frozen=True)
class PredictionResult:
    model: str
    horizon_bars: int
    truth: IntArray
    predictions: IntArray
    forward_returns: FloatArray


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    project_root = Path(__file__).resolve().parents[2]
    cache_dir = resolve_path(project_root, args.cache_dir)
    output_dir = resolve_path(project_root, args.output_dir)
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    interval = interval_from_minutes(args.bar_minutes)
    horizons = parse_int_list(args.horizons)
    symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]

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
        candles_by_symbol[candles.symbol] = candles

    if not candles_by_symbol:
        raise SystemExit("no usable Dukascopy candle data was loaded")

    metrics, balances, predictions = run_horizon_research(
        candles_by_symbol,
        horizons=horizons,
        train_fraction=args.train_fraction,
        no_trade_sigma=args.no_trade_sigma,
        no_trade_atr=args.no_trade_atr,
        cost_bps=args.cost_bps,
    )
    write_horizon_outputs(output_dir, metrics, balances, predictions)
    summary = format_horizon_summary(
        metrics,
        balances,
        start=start.isoformat(),
        end=end.isoformat(),
        bar_minutes=args.bar_minutes,
        skipped_symbols=skipped,
    )
    (output_dir / "horizon_summary.txt").write_text(summary + "\n", encoding="utf-8")
    sys.stdout.write(summary + "\n")
    sys.stdout.write(f"\nOutputs written to: {output_dir}\n")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research horizon-matched features and SVM UP/HOLD/DOWN forecasts."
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
    parser.add_argument(
        "--horizons", default="1,2,4,8", help="Forecast horizons in bars"
    )
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--no-trade-sigma", type=float, default=0.25)
    parser.add_argument("--no-trade-atr", type=float, default=0.10)
    parser.add_argument("--cost-bps", type=float, default=0.5)
    parser.add_argument(
        "--timeout", type=float, default=20.0, help="HTTP timeout in seconds"
    )
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", default="outputs_horizon_jan_2024_15m")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def parse_int_list(value: str) -> list[int]:
    parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not parsed:
        raise ValueError("at least one horizon is required")
    if any(item < 1 for item in parsed):
        raise ValueError("horizons must be positive")
    return sorted(set(parsed))


def horizon_windows(horizon: int) -> list[int]:
    if horizon < 1:
        raise ValueError("horizon must be positive")
    candidates = [round(horizon / 2), horizon, horizon * 2]
    return sorted({max(3, int(candidate)) for candidate in candidates})


def run_horizon_research(
    candles_by_symbol: dict[str, CandleData],
    *,
    horizons: list[int],
    train_fraction: float,
    no_trade_sigma: float,
    no_trade_atr: float,
    cost_bps: float,
) -> tuple[list[HorizonModelMetric], list[HorizonClassBalance], list[PredictionResult]]:
    if not 0.2 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.2 and 0.9")

    metrics: list[HorizonModelMetric] = []
    balances: list[HorizonClassBalance] = []
    predictions: list[PredictionResult] = []
    for horizon in horizons:
        datasets = [
            build_horizon_dataset(
                candles,
                horizon=horizon,
                no_trade_sigma=no_trade_sigma,
                no_trade_atr=no_trade_atr,
                cost_bps=cost_bps,
            )
            for candles in candles_by_symbol.values()
            if candles.size > horizon * 8 + 20
        ]
        datasets = [dataset for dataset in datasets if dataset.features.size]
        if not datasets:
            continue
        labels = np.concatenate([dataset.labels for dataset in datasets])
        balances.append(class_balance(horizon, labels))
        train_x, train_y, test_x, test_y, test_returns = chronological_split(
            datasets,
            train_fraction,
        )
        horizon_metrics, horizon_predictions = evaluate_models(
            horizon,
            train_x,
            train_y,
            test_x,
            test_y,
            test_returns,
            cost_bps=cost_bps,
        )
        metrics.extend(horizon_metrics)
        predictions.extend(horizon_predictions)
    return metrics, balances, predictions


def build_horizon_dataset(
    candles: CandleData,
    *,
    horizon: int,
    no_trade_sigma: float,
    no_trade_atr: float,
    cost_bps: float,
) -> HorizonDataset:
    windows = horizon_windows(horizon)
    feature_names = horizon_feature_names(windows)
    close = candles.close
    log_close = np.log(close)
    kalman = local_linear_kalman(log_close, level_variance=1e-7, slope_variance=1e-9)
    thresholds = no_trade_thresholds(
        candles,
        horizon=horizon,
        sigma_multiplier=no_trade_sigma,
        atr_multiplier=no_trade_atr,
        cost_bps=cost_bps,
    )
    forward_returns = np.full(close.size, np.nan, dtype=np.float64)
    forward_returns[:-horizon] = log_close[horizon:] - log_close[:-horizon]
    labels = np.where(
        forward_returns > thresholds,
        1,
        np.where(forward_returns < -thresholds, -1, 0),
    ).astype(np.int_)

    max_lookback = max(max(windows), max(windows) * 4)
    rows: list[list[float]] = []
    row_labels: list[int] = []
    row_returns: list[float] = []
    for index in range(max_lookback, close.size - horizon):
        if not np.isfinite(thresholds[index]) or not np.isfinite(
            forward_returns[index]
        ):
            continue
        row = build_feature_row(candles, kalman.slope_z, horizon=horizon, index=index)
        if np.all(np.isfinite(row)):
            rows.append(row)
            row_labels.append(int(labels[index]))
            row_returns.append(float(forward_returns[index]))

    return HorizonDataset(
        symbol=candles.symbol,
        horizon_bars=horizon,
        feature_names=feature_names,
        features=np.asarray(rows, dtype=np.float64),
        labels=np.asarray(row_labels, dtype=np.int_),
        forward_returns=np.asarray(row_returns, dtype=np.float64),
    )


def horizon_feature_names(windows: list[int]) -> list[str]:
    names = ["kalman_slope_z", "abs_kalman_slope_z", "kalman_slope_z_change_h"]
    for window in windows:
        names.extend(
            [
                f"roc_{window}",
                f"regression_tstat_{window}",
                f"regression_r2_{window}",
                f"theil_sen_{window}",
                f"rsj_{window}",
                f"entropy_{window}",
                f"atr_pct_{window}",
                f"rsi_{window}",
                f"cci_{window}",
                f"stochastic_k_{window}",
                f"williams_r_{window}",
                f"adx_{window}",
                f"sma_gap_{window}",
                f"ema_gap_{window}",
                f"vr_q{window}",
            ]
        )
    return names


def build_feature_row(
    candles: CandleData,
    kalman_slope_z: FloatArray,
    *,
    horizon: int,
    index: int,
) -> list[float]:
    row = [
        float(kalman_slope_z[index]),
        float(abs(kalman_slope_z[index])),
        float(kalman_slope_z[index] - kalman_slope_z[index - horizon]),
    ]
    for window in horizon_windows(horizon):
        start = index - window + 1
        close = candles.close[start : index + 1]
        high = candles.high[start : index + 1]
        low = candles.low[start : index + 1]
        regression = regression_slope_tstat(np.log(close))
        ema = exponential_moving_average(close)
        vr_lookback = window * 4
        vr_start = index - vr_lookback + 1
        row.extend(
            [
                rate_of_change(close),
                regression.t_stat,
                regression.r_squared,
                theil_sen_slope(np.log(close)),
                realized_semivariance_jump(close),
                shannon_entropy(np.diff(np.log(close)), bins=8),
                average_true_range(high, low, close) / close[-1],
                relative_strength_index(close),
                commodity_channel_index(high, low, close),
                stochastic_k(high, low, close),
                williams_r(high, low, close),
                directional_movement_index(high, low, close),
                float(np.log(close[-1] / np.mean(close))),
                float(np.log(close[-1] / ema)),
                variance_ratio(candles.close[vr_start : index + 1], q=window),
            ]
        )
    return row


def exponential_moving_average(values: FloatArray) -> float:
    alpha = 2.0 / (values.size + 1.0)
    result = float(values[0])
    for value in values[1:]:
        result = alpha * float(value) + (1.0 - alpha) * result
    return result


def no_trade_thresholds(
    candles: CandleData,
    *,
    horizon: int,
    sigma_multiplier: float,
    atr_multiplier: float,
    cost_bps: float,
) -> FloatArray:
    if sigma_multiplier < 0.0 or atr_multiplier < 0.0:
        raise ValueError("no-trade multipliers must be non-negative")
    close = candles.close
    log_close = np.log(close)
    returns = np.r_[np.nan, np.diff(log_close)]
    log_true_ranges = log_true_range(candles.high, candles.low, candles.close)
    sigma = rolling_nanstd(returns, window=max(3, horizon))
    atr = rolling_nanmean(log_true_ranges, window=max(3, horizon))
    noise_threshold = sigma_multiplier * np.sqrt(float(horizon)) * sigma
    atr_threshold = atr_multiplier * np.sqrt(float(horizon)) * atr
    cost_threshold = np.full(close.size, cost_bps / 10_000.0, dtype=np.float64)
    return np.asarray(
        np.maximum.reduce([noise_threshold, atr_threshold, cost_threshold]),
        dtype=np.float64,
    )


def log_true_range(high: FloatArray, low: FloatArray, close: FloatArray) -> FloatArray:
    log_high = np.log(high)
    log_low = np.log(low)
    log_close = np.log(close)
    previous_close = np.r_[log_close[0], log_close[:-1]]
    return np.asarray(
        np.maximum.reduce(
            [
                log_high - log_low,
                np.abs(log_high - previous_close),
                np.abs(log_low - previous_close),
            ]
        ),
        dtype=np.float64,
    )


def rolling_nanmean(values: FloatArray, *, window: int) -> FloatArray:
    output = np.full(values.size, np.nan, dtype=np.float64)
    for index in range(window - 1, values.size):
        selected = values[index - window + 1 : index + 1]
        selected = selected[np.isfinite(selected)]
        if selected.size:
            output[index] = float(np.mean(selected))
    return output


def rolling_nanstd(values: FloatArray, *, window: int) -> FloatArray:
    output = np.full(values.size, np.nan, dtype=np.float64)
    for index in range(window - 1, values.size):
        selected = values[index - window + 1 : index + 1]
        selected = selected[np.isfinite(selected)]
        if selected.size >= 2:
            output[index] = float(np.std(selected, ddof=1))
    return output


def chronological_split(
    datasets: list[HorizonDataset],
    train_fraction: float,
) -> tuple[FloatArray, IntArray, FloatArray, IntArray, FloatArray]:
    train_features: list[FloatArray] = []
    train_labels: list[IntArray] = []
    test_features: list[FloatArray] = []
    test_labels: list[IntArray] = []
    test_returns: list[FloatArray] = []
    for dataset in datasets:
        split = int(dataset.features.shape[0] * train_fraction)
        split = min(max(split, 20), dataset.features.shape[0] - 5)
        train_features.append(dataset.features[:split])
        train_labels.append(dataset.labels[:split])
        test_features.append(dataset.features[split:])
        test_labels.append(dataset.labels[split:])
        test_returns.append(dataset.forward_returns[split:])
    return (
        np.vstack(train_features),
        np.concatenate(train_labels),
        np.vstack(test_features),
        np.concatenate(test_labels),
        np.concatenate(test_returns),
    )


def evaluate_models(
    horizon: int,
    train_x: FloatArray,
    train_y: IntArray,
    test_x: FloatArray,
    test_y: IntArray,
    test_returns: FloatArray,
    *,
    cost_bps: float,
) -> tuple[list[HorizonModelMetric], list[PredictionResult]]:
    models = {
        "always_hold": np.zeros(test_y.size, dtype=np.int_),
        "baseline_majority": np.full(
            test_y.size, majority_class(train_y), dtype=np.int_
        ),
        "kalman_z_rule": kalman_rule_predictions(test_x[:, 0], threshold=1.0),
    }
    if np.unique(train_y).size >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            linear = make_pipeline(
                StandardScaler(),
                LinearSVC(class_weight="balanced", max_iter=20_000, random_state=7),
            )
            rbf = make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", class_weight="balanced", gamma="scale", C=1.0),
            )
            linear.fit(train_x, train_y)
            rbf.fit(train_x, train_y)
        models["svm_linear"] = linear.predict(test_x).astype(np.int_)
        models["svm_rbf"] = rbf.predict(test_x).astype(np.int_)

    metrics: list[HorizonModelMetric] = []
    predictions: list[PredictionResult] = []
    for name, predicted in models.items():
        predicted = predicted.astype(np.int_)
        metrics.append(
            evaluate_prediction(
                name,
                horizon,
                train_rows=train_x.shape[0],
                truth=test_y,
                predicted=predicted,
                forward_returns=test_returns,
                cost_bps=cost_bps,
            )
        )
        predictions.append(
            PredictionResult(name, horizon, test_y, predicted, test_returns)
        )
    return metrics, predictions


def kalman_rule_predictions(slope_z: FloatArray, *, threshold: float) -> IntArray:
    return np.where(np.abs(slope_z) >= threshold, np.sign(slope_z), 0.0).astype(np.int_)


def majority_class(labels: IntArray) -> int:
    if labels.size == 0:
        raise ValueError("labels must not be empty")
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])


def evaluate_prediction(
    model: str,
    horizon: int,
    *,
    train_rows: int,
    truth: IntArray,
    predicted: IntArray,
    forward_returns: FloatArray,
    cost_bps: float,
) -> HorizonModelMetric:
    if not (truth.size == predicted.size == forward_returns.size):
        raise ValueError(
            "truth, predicted, and forward_returns must have matching lengths"
        )
    trade_mask = predicted != 0
    signed_returns = (
        predicted[trade_mask] * forward_returns[trade_mask] - cost_bps / 10_000.0
    )
    trade_hits = np.sign(predicted[trade_mask]) == np.sign(forward_returns[trade_mask])
    return HorizonModelMetric(
        model=model,
        horizon_bars=horizon,
        train_rows=train_rows,
        test_rows=int(truth.size),
        observations=int(truth.size),
        trade_count=int(np.count_nonzero(trade_mask)),
        classification_accuracy=(
            float(np.mean(predicted == truth)) if truth.size else float("nan")
        ),
        directional_trade_accuracy=(
            float(np.mean(trade_hits)) if trade_hits.size else float("nan")
        ),
        coverage=float(np.mean(trade_mask)) if trade_mask.size else 0.0,
        hold_rate=float(np.mean(predicted == 0)) if predicted.size else 0.0,
        mean_signed_edge_bps=mean_bps(signed_returns),
        total_signed_edge_bps=sum_bps(signed_returns),
    )


def class_balance(horizon: int, labels: IntArray) -> HorizonClassBalance:
    rows = int(labels.size)
    if rows == 0:
        return HorizonClassBalance(horizon, 0, 0.0, 0.0, 0.0)
    return HorizonClassBalance(
        horizon_bars=horizon,
        rows=rows,
        down_share=float(np.mean(labels == -1)),
        hold_share=float(np.mean(labels == 0)),
        up_share=float(np.mean(labels == 1)),
    )


def mean_bps(returns: FloatArray) -> float:
    if returns.size == 0:
        return float("nan")
    return float(np.mean(returns) * 10_000.0)


def sum_bps(returns: FloatArray) -> float:
    if returns.size == 0:
        return 0.0
    return float(np.sum(returns) * 10_000.0)


def metric_sort_key(
    metric: HorizonModelMetric,
) -> tuple[int, float, float, float, int, str]:
    valid = int(np.isfinite(metric.classification_accuracy))
    accuracy = (
        metric.classification_accuracy
        if np.isfinite(metric.classification_accuracy)
        else -1.0
    )
    edge = (
        metric.mean_signed_edge_bps
        if np.isfinite(metric.mean_signed_edge_bps)
        else -np.inf
    )
    return (
        -valid,
        -accuracy,
        -edge,
        -metric.coverage,
        metric.horizon_bars,
        metric.model,
    )


def edge_sort_key(metric: HorizonModelMetric) -> tuple[float, int, str]:
    edge = (
        metric.mean_signed_edge_bps
        if np.isfinite(metric.mean_signed_edge_bps)
        else -np.inf
    )
    return (-edge, metric.horizon_bars, metric.model)


def format_horizon_summary(
    metrics: list[HorizonModelMetric],
    balances: list[HorizonClassBalance],
    *,
    start: str,
    end: str,
    bar_minutes: int,
    skipped_symbols: list[str],
) -> str:
    ranked = sorted(metrics, key=metric_sort_key)
    best_accuracy = ranked[0]
    edge_ranked = sorted(metrics, key=edge_sort_key)
    best_edge = edge_ranked[0]
    lines = [
        f"Horizon-matched feature research: {start} to {end}",
        f"Bar size: {bar_minutes} minutes",
        f"Best classification accuracy: {best_accuracy.model} h={best_accuracy.horizon_bars} "
        f"accuracy={best_accuracy.classification_accuracy:.2%} "
        f"coverage={best_accuracy.coverage:.2%} edge={best_accuracy.mean_signed_edge_bps:.3f} bps",
        f"Best mean signed edge: {best_edge.model} h={best_edge.horizon_bars} "
        f"accuracy={best_edge.classification_accuracy:.2%} "
        f"coverage={best_edge.coverage:.2%} edge={best_edge.mean_signed_edge_bps:.3f} bps",
    ]
    if skipped_symbols:
        lines.append("Skipped symbols: " + ", ".join(skipped_symbols))
    lines.extend(["", "Adaptive UP/HOLD/DOWN class balance:"])
    lines.append(f"{'horizon':>7} {'rows':>7} {'down':>7} {'hold':>7} {'up':>7}")
    for balance in balances:
        lines.append(
            f"{balance.horizon_bars:>7} {balance.rows:>7} "
            f"{balance.down_share:>6.1%} {balance.hold_share:>6.1%} "
            f"{balance.up_share:>6.1%}"
        )
    lines.extend(["", "Model ranking:"])
    lines.append(
        f"{'model':<16} {'horizon':>7} {'class_acc':>9} {'trade_acc':>9} "
        f"{'coverage':>9} {'hold':>7} {'edge_bps':>9} {'trades':>7}"
    )
    for metric in ranked:
        lines.append(
            f"{metric.model:<16} {metric.horizon_bars:>7} "
            f"{metric.classification_accuracy:>8.2%} "
            f"{metric.directional_trade_accuracy:>8.2%} "
            f"{metric.coverage:>8.2%} {metric.hold_rate:>6.1%} "
            f"{metric.mean_signed_edge_bps:>9.3f} {metric.trade_count:>7}"
        )
    return "\n".join(lines)


def write_horizon_outputs(
    output_dir: Path,
    metrics: list[HorizonModelMetric],
    balances: list[HorizonClassBalance],
    predictions: list[PredictionResult],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(output_dir / "horizon_model_metrics.csv", metrics)
    write_balances(output_dir / "horizon_class_balance.csv", balances)
    plot_model_metric(
        metrics,
        output_dir / "horizon_model_classification_accuracy.png",
        field="classification_accuracy",
        title="UP/HOLD/DOWN classification accuracy",
        label="Classification accuracy",
    )
    plot_model_metric(
        metrics,
        output_dir / "horizon_model_signed_edge.png",
        field="mean_signed_edge_bps",
        title="Mean signed edge by horizon",
        label="Mean signed edge, bps",
    )
    plot_class_balance(balances, output_dir / "horizon_no_trade_class_balance.png")
    plot_trade_accuracy_vs_coverage(
        metrics, output_dir / "horizon_trade_accuracy_coverage.png"
    )
    best_accuracy = sorted(metrics, key=metric_sort_key)[0]
    best_edge = sorted(metrics, key=edge_sort_key)[0]
    plot_confusion(
        predictions,
        best_accuracy,
        output_dir / "horizon_best_confusion.png",
        title_prefix="Best accuracy",
    )
    plot_confusion(
        predictions,
        best_edge,
        output_dir / "horizon_best_edge_confusion.png",
        title_prefix="Best signed edge",
    )


def write_metrics(path: Path, metrics: list[HorizonModelMetric]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "horizon_bars",
                "train_rows",
                "test_rows",
                "observations",
                "trade_count",
                "classification_accuracy",
                "directional_trade_accuracy",
                "coverage",
                "hold_rate",
                "mean_signed_edge_bps",
                "total_signed_edge_bps",
            ]
        )
        for metric in metrics:
            writer.writerow(
                [
                    metric.model,
                    metric.horizon_bars,
                    metric.train_rows,
                    metric.test_rows,
                    metric.observations,
                    metric.trade_count,
                    metric.classification_accuracy,
                    metric.directional_trade_accuracy,
                    metric.coverage,
                    metric.hold_rate,
                    metric.mean_signed_edge_bps,
                    metric.total_signed_edge_bps,
                ]
            )


def write_balances(path: Path, balances: list[HorizonClassBalance]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["horizon_bars", "rows", "down_share", "hold_share", "up_share"]
        )
        for balance in balances:
            writer.writerow(
                [
                    balance.horizon_bars,
                    balance.rows,
                    balance.down_share,
                    balance.hold_share,
                    balance.up_share,
                ]
            )


def plot_model_metric(
    metrics: list[HorizonModelMetric],
    path: Path,
    *,
    field: str,
    title: str,
    label: str,
) -> None:
    models = sorted({metric.model for metric in metrics})
    horizons = sorted({metric.horizon_bars for metric in metrics})
    x_positions = np.arange(len(horizons), dtype=np.float64)
    width = 0.8 / max(1, len(models))
    fig, axis = plt.subplots(figsize=(11, 6.5))
    for offset, model in enumerate(models):
        values = []
        for horizon in horizons:
            metric = next(
                item
                for item in metrics
                if item.model == model and item.horizon_bars == horizon
            )
            values.append(float(getattr(metric, field)))
        axis.bar(
            x_positions + (offset - (len(models) - 1) / 2.0) * width,
            values,
            width=width,
            label=model,
        )
    if field == "classification_accuracy":
        axis.axhline(1.0 / 3.0, color="#444444", linewidth=1, linestyle="--")
    else:
        axis.axhline(0.0, color="#444444", linewidth=1, linestyle="--")
    axis.set_xticks(x_positions, labels=[str(horizon) for horizon in horizons])
    axis.set_xlabel("Forecast horizon, bars")
    axis.set_ylabel(label)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_class_balance(balances: list[HorizonClassBalance], path: Path) -> None:
    horizons = [balance.horizon_bars for balance in balances]
    down = np.array([balance.down_share for balance in balances], dtype=np.float64)
    hold = np.array([balance.hold_share for balance in balances], dtype=np.float64)
    up = np.array([balance.up_share for balance in balances], dtype=np.float64)
    x_positions = np.arange(len(horizons))
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.bar(x_positions, down, label="DOWN", color="#d62728")
    axis.bar(x_positions, hold, bottom=down, label="HOLD", color="#7f7f7f")
    axis.bar(x_positions, up, bottom=down + hold, label="UP", color="#2ca02c")
    axis.set_xticks(x_positions, labels=[str(horizon) for horizon in horizons])
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Forecast horizon, bars")
    axis.set_ylabel("Class share")
    axis.set_title("Adaptive no-trade class balance")
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_trade_accuracy_vs_coverage(
    metrics: list[HorizonModelMetric], path: Path
) -> None:
    fig, axis = plt.subplots(figsize=(10, 6.5))
    horizons = sorted({metric.horizon_bars for metric in metrics})
    for horizon in horizons:
        selected = [
            metric
            for metric in metrics
            if metric.horizon_bars == horizon
            and np.isfinite(metric.coverage)
            and np.isfinite(metric.directional_trade_accuracy)
        ]
        if not selected:
            continue
        sizes = []
        for metric in selected:
            edge = metric.mean_signed_edge_bps
            finite_edge = edge if np.isfinite(edge) else 0.0
            sizes.append(80.0 + 25.0 * max(finite_edge, -2.0))
        axis.scatter(
            [metric.coverage for metric in selected],
            [metric.directional_trade_accuracy for metric in selected],
            s=sizes,
            label=f"h={horizon}",
            alpha=0.8,
        )
        for metric in selected:
            axis.annotate(
                metric.model,
                (metric.coverage, metric.directional_trade_accuracy),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8,
            )
    axis.axhline(0.5, color="#444444", linewidth=1, linestyle="--")
    axis.set_xlabel("Trade coverage")
    axis.set_ylabel("Directional trade accuracy")
    axis.set_title("Trade accuracy versus coverage")
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(
    predictions: list[PredictionResult],
    metric: HorizonModelMetric,
    path: Path,
    *,
    title_prefix: str,
) -> None:
    selected = next(
        prediction
        for prediction in predictions
        if prediction.model == metric.model
        and prediction.horizon_bars == metric.horizon_bars
    )
    matrix = confusion_matrix(selected.truth, selected.predictions, labels=[-1, 0, 1])
    matrix = matrix.astype(np.float64)
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_totals > 0.0,
    )
    fig, axis = plt.subplots(figsize=(6.5, 5.8))
    image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = ["DOWN", "HOLD", "UP"]
    axis.set_xticks(np.arange(3), labels=labels)
    axis.set_yticks(np.arange(3), labels=labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"{title_prefix} confusion: {metric.model}, h={metric.horizon_bars}")
    for row in range(3):
        for column in range(3):
            axis.text(
                column,
                row,
                f"{normalized[row, column]:.1%}\n{int(matrix[row, column])}",
                ha="center",
                va="center",
                color="white" if normalized[row, column] > 0.5 else "black",
                fontsize=9,
            )
    fig.colorbar(image, ax=axis, label="Row share")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
