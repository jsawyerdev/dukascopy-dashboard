from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from numpy.typing import NDArray

from commodity_feature_backtest.dukascopy import CandleData
from commodity_feature_backtest.features import (
    autoregressive_yule_walker,
    dfa_hurst,
    directional_change,
    l1_trend_filter,
    local_linear_kalman,
    path_overreaction,
    realized_semivariance_jump,
    regression_slope_tstat,
    shannon_entropy,
    ssa_terminal_forecast,
    theil_sen_slope,
    variance_ratio,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool]

BAR_PERIODS_PER_YEAR = {
    1: 252 * 24 * 60,
    5: 252 * 24 * 12,
    15: 252 * 24 * 4,
    30: 252 * 24 * 2,
    60: 252 * 24,
}

ROLLING_STRATEGIES = [
    "vr_4",
    "vr_8",
    "vr_16",
    "rsj",
    "ssa_forecast",
    "l1_trend",
    "ar_4",
    "dfa_hurst",
    "theil_sen",
    "regression_tstat",
    "path_overreaction",
    "entropy_gated_regression",
    "trend_consensus",
]


@dataclass(frozen=True)
class StrategyMetric:
    symbol: str
    strategy: str
    bars: int
    observations: int
    trades: int
    coverage: float
    accuracy: float
    total_return: float
    sharpe: float
    max_drawdown: float


@dataclass(frozen=True)
class SignalEvaluation:
    metric: StrategyMetric
    returns: FloatArray
    hit_mask: BoolArray
    hits: BoolArray
    equity: FloatArray


def compute_signals(
    candles: CandleData,
    *,
    window: int = 72,
    dc_threshold: float = 0.001,
) -> dict[str, FloatArray]:
    if candles.size < window + 2:
        raise ValueError(f"{candles.symbol} needs at least {window + 2} candles")
    close = candles.close
    log_close = np.log(close)
    log_open = np.log(candles.open)
    log_high = np.log(candles.high)
    log_low = np.log(candles.low)
    size = candles.size
    signals = {name: np.zeros(size, dtype=np.float64) for name in ROLLING_STRATEGIES}
    signals["kalman_slope_z"] = np.zeros(size, dtype=np.float64)
    signals["directional_change"] = np.zeros(size, dtype=np.float64)

    kalman = local_linear_kalman(log_close, level_variance=1e-7, slope_variance=1e-9)
    signals["kalman_slope_z"] = thresholded_sign(kalman.slope_z, threshold=1.0)
    dc_state = directional_change(close, dc_threshold).state.astype(np.float64)
    signals["directional_change"] = dc_state

    up_overreaction, down_overreaction = path_overreaction(
        log_open,
        log_high,
        log_low,
        log_close,
    )
    overreaction_delta = down_overreaction - up_overreaction

    for index in range(window, size):
        start = index - window + 1
        segment = close[start : index + 1]
        log_segment = log_close[start : index + 1]
        segment_returns = np.diff(log_segment)
        momentum = sign_scalar(log_close[index] - log_close[start])
        if momentum == 0.0:
            momentum = sign_scalar(segment_returns[-1])

        for horizon in (4, 8, 16):
            vr_value = variance_ratio(segment, q=horizon)
            if np.isfinite(vr_value):
                if vr_value > 1.05:
                    signals[f"vr_{horizon}"][index] = momentum
                elif vr_value < 0.95:
                    signals[f"vr_{horizon}"][index] = -momentum

        rsj_value = realized_semivariance_jump(segment)
        if abs(rsj_value) > 0.05:
            signals["rsj"][index] = sign_scalar(rsj_value)

        ssa_signal = ssa_terminal_forecast(
            log_segment,
            window=min(36, log_segment.size - 1),
            components=2,
        )
        signals["ssa_forecast"][index] = sign_scalar(ssa_signal)

        l1_trend = l1_trend_filter(
            log_segment,
            penalty=0.0005,
            max_iter=60,
            tolerance=1e-5,
        )
        signals["l1_trend"][index] = sign_scalar(l1_trend[-1] - l1_trend[-2])

        ar_forecast = autoregressive_yule_walker(segment_returns, order=4).forecast
        if abs(ar_forecast) > 1e-8:
            signals["ar_4"][index] = sign_scalar(ar_forecast)

        hurst = dfa_hurst(segment_returns)
        if np.isfinite(hurst):
            if hurst > 0.55:
                signals["dfa_hurst"][index] = momentum
            elif hurst < 0.45:
                signals["dfa_hurst"][index] = -momentum

        theil_sen = theil_sen_slope(log_segment)
        signals["theil_sen"][index] = sign_scalar(theil_sen)

        regression = regression_slope_tstat(log_segment)
        if abs(regression.t_stat) >= 1.0:
            signals["regression_tstat"][index] = sign_scalar(regression.t_stat)

        signals["path_overreaction"][index] = sign_scalar(overreaction_delta[index])

        entropy = shannon_entropy(segment_returns, bins=8)
        if entropy <= 0.80 and abs(regression.t_stat) >= 1.0:
            signals["entropy_gated_regression"][index] = sign_scalar(regression.t_stat)

        consensus_votes = np.array(
            [
                signals["kalman_slope_z"][index],
                signals["vr_8"][index],
                signals["rsj"][index],
                signals["directional_change"][index],
                signals["regression_tstat"][index],
            ],
            dtype=np.float64,
        )
        vote_sum = float(np.sum(consensus_votes))
        if abs(vote_sum) >= 3.0:
            signals["trend_consensus"][index] = sign_scalar(vote_sum)

    return dict(sorted(signals.items()))


def evaluate_signal(
    symbol: str,
    strategy: str,
    close: FloatArray,
    signal: FloatArray,
    *,
    bar_minutes: int,
    cost_bps: float,
) -> SignalEvaluation:
    if close.size != signal.size:
        raise ValueError("close and signal must have matching lengths")
    future_returns = np.diff(np.log(close))
    position = np.nan_to_num(signal[:-1], nan=0.0)
    position = np.clip(np.sign(position), -1.0, 1.0)
    turnover = np.abs(np.diff(np.r_[0.0, position]))
    strategy_returns = position * future_returns - turnover * (cost_bps / 10_000.0)
    hit_mask = (position != 0.0) & (future_returns != 0.0)
    hits = np.sign(position[hit_mask]) == np.sign(future_returns[hit_mask])
    metric = metric_from_returns(
        symbol,
        strategy,
        bars=future_returns.size,
        observations=int(hit_mask.sum()),
        trades=int(np.count_nonzero(turnover)),
        returns=strategy_returns,
        hits=hits,
        bar_minutes=bar_minutes,
    )
    equity = np.exp(np.cumsum(strategy_returns))
    return SignalEvaluation(metric, strategy_returns, hit_mask, hits, equity)


def run_backtest(
    candles_by_symbol: dict[str, CandleData],
    *,
    window: int = 72,
    dc_threshold: float = 0.001,
    bar_minutes: int = 5,
    cost_bps: float = 0.5,
) -> tuple[list[StrategyMetric], dict[tuple[str, str], SignalEvaluation]]:
    evaluations: dict[tuple[str, str], SignalEvaluation] = {}
    for symbol, candles in candles_by_symbol.items():
        signals = compute_signals(candles, window=window, dc_threshold=dc_threshold)
        for strategy, signal in signals.items():
            evaluation = evaluate_signal(
                symbol,
                strategy,
                candles.close,
                signal,
                bar_minutes=bar_minutes,
                cost_bps=cost_bps,
            )
            evaluations[(symbol, strategy)] = evaluation

    metrics = [evaluation.metric for evaluation in evaluations.values()]
    metrics.extend(overall_metrics(evaluations, bar_minutes=bar_minutes))
    return sorted(metrics, key=metric_sort_key), evaluations


def overall_metrics(
    evaluations: dict[tuple[str, str], SignalEvaluation],
    *,
    bar_minutes: int,
) -> list[StrategyMetric]:
    strategies = sorted({strategy for _, strategy in evaluations})
    metrics: list[StrategyMetric] = []
    for strategy in strategies:
        matching = [
            evaluation
            for (symbol, current_strategy), evaluation in evaluations.items()
            if current_strategy == strategy and symbol != "ALL"
        ]
        if not matching:
            continue
        returns = np.concatenate([evaluation.returns for evaluation in matching])
        hits = np.concatenate([evaluation.hits for evaluation in matching])
        observations = int(
            sum(evaluation.metric.observations for evaluation in matching)
        )
        trades = int(sum(evaluation.metric.trades for evaluation in matching))
        bars = int(sum(evaluation.metric.bars for evaluation in matching))
        metrics.append(
            metric_from_returns(
                "ALL",
                strategy,
                bars=bars,
                observations=observations,
                trades=trades,
                returns=returns,
                hits=hits,
                bar_minutes=bar_minutes,
            )
        )
    return metrics


def metric_from_returns(
    symbol: str,
    strategy: str,
    *,
    bars: int,
    observations: int,
    trades: int,
    returns: FloatArray,
    hits: BoolArray,
    bar_minutes: int,
) -> StrategyMetric:
    accuracy = float(np.mean(hits)) if hits.size else float("nan")
    coverage = observations / bars if bars else 0.0
    total_return = float(np.exp(np.sum(returns)) - 1.0) if returns.size else 0.0
    periods_per_year = BAR_PERIODS_PER_YEAR.get(
        bar_minutes, 252 * 24 * 60 / bar_minutes
    )
    volatility = float(np.std(returns, ddof=1)) if returns.size > 1 else 0.0
    sharpe = (
        float(np.mean(returns) / volatility * np.sqrt(periods_per_year))
        if volatility > 0.0
        else float("nan")
    )
    equity = np.exp(np.cumsum(returns))
    max_drawdown = calculate_max_drawdown(equity)
    return StrategyMetric(
        symbol=symbol,
        strategy=strategy,
        bars=bars,
        observations=observations,
        trades=trades,
        coverage=coverage,
        accuracy=accuracy,
        total_return=total_return,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
    )


def calculate_max_drawdown(equity: FloatArray) -> float:
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1.0
    return float(np.min(drawdown))


def thresholded_sign(values: FloatArray, *, threshold: float) -> FloatArray:
    return np.where(np.abs(values) >= threshold, np.sign(values), 0.0).astype(
        np.float64
    )


def sign_scalar(value: float) -> float:
    if not np.isfinite(value) or value == 0.0:
        return 0.0
    return 1.0 if value > 0.0 else -1.0


def metric_sort_key(
    metric: StrategyMetric,
) -> tuple[int, float, float, float, str, str]:
    valid = int(np.isfinite(metric.accuracy))
    accuracy = metric.accuracy if np.isfinite(metric.accuracy) else -1.0
    return (
        -valid,
        -accuracy,
        -metric.coverage,
        -metric.total_return,
        metric.symbol,
        metric.strategy,
    )


def write_metrics_csv(path: Path, metrics: list[StrategyMetric]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "symbol",
                "strategy",
                "bars",
                "observations",
                "trades",
                "coverage",
                "accuracy",
                "total_return",
                "sharpe",
                "max_drawdown",
            ]
        )
        for metric in metrics:
            writer.writerow(
                [
                    metric.symbol,
                    metric.strategy,
                    metric.bars,
                    metric.observations,
                    metric.trades,
                    metric.coverage,
                    metric.accuracy,
                    metric.total_return,
                    metric.sharpe,
                    metric.max_drawdown,
                ]
            )


def best_overall_metric(metrics: list[StrategyMetric]) -> StrategyMetric:
    overall = [
        metric
        for metric in metrics
        if metric.symbol == "ALL"
        and np.isfinite(metric.accuracy)
        and metric.observations > 0
    ]
    if not overall:
        raise ValueError("no overall metrics with observations")
    return sorted(overall, key=metric_sort_key)[0]


def top_overall_strategies(metrics: list[StrategyMetric], *, limit: int) -> list[str]:
    return [
        metric.strategy
        for metric in sorted(metrics, key=metric_sort_key)
        if metric.symbol == "ALL"
        and np.isfinite(metric.accuracy)
        and metric.observations > 0
    ][:limit]


def hit_series(evaluation: SignalEvaluation) -> FloatArray:
    values = np.full(evaluation.hit_mask.size, np.nan, dtype=np.float64)
    values[evaluation.hit_mask] = evaluation.hits.astype(np.float64)
    return values


def rolling_nanmean(
    values: FloatArray, *, window: int, min_count: int = 1
) -> FloatArray:
    if window < 1:
        raise ValueError("window must be positive")
    if min_count < 1:
        raise ValueError("min_count must be positive")
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    cumulative_sum = np.r_[0.0, np.cumsum(filled)]
    cumulative_count = np.r_[0.0, np.cumsum(finite.astype(np.float64))]
    end = np.arange(1, values.size + 1)
    start = np.maximum(0, end - window)
    sums = cumulative_sum[end] - cumulative_sum[start]
    counts = cumulative_count[end] - cumulative_count[start]
    output = np.full(values.size, np.nan, dtype=np.float64)
    return np.asarray(
        np.divide(sums, counts, out=output, where=counts >= min_count),
        dtype=np.float64,
    )


def format_summary(
    metrics: list[StrategyMetric],
    *,
    start: str,
    end: str,
    bar_minutes: int,
    cost_bps: float,
    skipped_symbols: list[str],
) -> str:
    best = best_overall_metric(metrics)
    overall = [
        metric
        for metric in sorted(metrics, key=metric_sort_key)
        if metric.symbol == "ALL" and np.isfinite(metric.accuracy)
    ]
    lines = [
        f"Backtest window: {start} to {end}",
        f"Bar size: {bar_minutes} minutes",
        f"Cost model: {cost_bps:.3f} bps per position change",
        f"Most accurate overall: {best.strategy} "
        f"accuracy={best.accuracy:.2%} coverage={best.coverage:.2%} "
        f"total_return={best.total_return:.2%} sharpe={best.sharpe:.2f}",
    ]
    if skipped_symbols:
        lines.append("Skipped symbols: " + ", ".join(skipped_symbols))
    lines.extend(["", "Overall ranking by directional accuracy:"])
    lines.append(
        f"{'strategy':<28} {'accuracy':>9} {'coverage':>9} {'return':>9} {'sharpe':>8} {'obs':>7}"
    )
    for metric in overall:
        lines.append(
            f"{metric.strategy:<28} {metric.accuracy:>8.2%} "
            f"{metric.coverage:>8.2%} {metric.total_return:>8.2%} "
            f"{metric.sharpe:>8.2f} {metric.observations:>7}"
        )
    return "\n".join(lines)


def plot_accuracy(metrics: list[StrategyMetric], path: Path) -> None:
    overall = [
        metric
        for metric in sorted(metrics, key=metric_sort_key)
        if metric.symbol == "ALL" and np.isfinite(metric.accuracy)
    ]
    names = [metric.strategy for metric in overall]
    accuracies = [metric.accuracy for metric in overall]
    fig, axis = plt.subplots(figsize=(12, 7))
    colors = ["#1f77b4" if index else "#2ca02c" for index in range(len(names))]
    axis.barh(names[::-1], accuracies[::-1], color=colors[::-1])
    axis.axvline(0.5, color="#444444", linewidth=1, linestyle="--")
    axis.set_xlabel("Directional accuracy")
    axis.set_title("Overall next-bar directional accuracy")
    axis.set_xlim(0.0, max(0.65, max(accuracies, default=0.0) + 0.03))
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_equity_curves(
    metrics: list[StrategyMetric],
    evaluations: dict[tuple[str, str], SignalEvaluation],
    path: Path,
    *,
    max_strategies: int = 5,
) -> None:
    top = top_overall_strategies(metrics, limit=max_strategies)
    fig, axis = plt.subplots(figsize=(12, 7))
    for strategy in top:
        returns = np.concatenate(
            [
                evaluation.returns
                for (symbol, current_strategy), evaluation in evaluations.items()
                if current_strategy == strategy and symbol != "ALL"
            ]
        )
        equity = np.exp(np.cumsum(returns))
        axis.plot(equity, linewidth=1.4, label=strategy)
    axis.set_title("Pooled equity curves for top accuracy signals")
    axis.set_xlabel("Pooled bar index")
    axis.set_ylabel("Equity multiple")
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_best_signal_equity_by_symbol(
    metrics: list[StrategyMetric],
    evaluations: dict[tuple[str, str], SignalEvaluation],
    path: Path,
) -> None:
    best_strategy = best_overall_metric(metrics).strategy
    fig, axis = plt.subplots(figsize=(12, 7))
    for symbol in sorted({symbol for symbol, _ in evaluations}):
        evaluation = evaluations.get((symbol, best_strategy))
        if evaluation is not None:
            axis.plot(evaluation.equity, linewidth=1.3, label=symbol)
    axis.set_title(f"{best_strategy} equity by commodity")
    axis.set_xlabel("Bar index")
    axis.set_ylabel("Equity multiple")
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_rolling_accuracy(
    metrics: list[StrategyMetric],
    evaluations: dict[tuple[str, str], SignalEvaluation],
    path: Path,
    *,
    max_strategies: int = 5,
    window: int = 500,
) -> None:
    top = top_overall_strategies(metrics, limit=max_strategies)
    fig, axis = plt.subplots(figsize=(12, 7))
    for strategy in top:
        series = np.concatenate(
            [
                hit_series(evaluation)
                for (symbol, current_strategy), evaluation in sorted(
                    evaluations.items()
                )
                if current_strategy == strategy and symbol != "ALL"
            ]
        )
        rolling = rolling_nanmean(series, window=window, min_count=max(25, window // 5))
        axis.plot(rolling, linewidth=1.3, label=strategy)
    axis.axhline(0.5, color="#444444", linewidth=1, linestyle="--")
    axis.set_title(f"Rolling directional accuracy, {window} pooled bars")
    axis.set_xlabel("Pooled bar index")
    axis.set_ylabel("Directional accuracy")
    axis.set_ylim(0.35, 0.65)
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_accuracy_return_scatter(metrics: list[StrategyMetric], path: Path) -> None:
    overall = [
        metric
        for metric in sorted(metrics, key=metric_sort_key)
        if metric.symbol == "ALL" and np.isfinite(metric.accuracy)
    ]
    accuracy = np.array([metric.accuracy for metric in overall], dtype=np.float64)
    returns = np.array([metric.total_return for metric in overall], dtype=np.float64)
    coverage = np.array([metric.coverage for metric in overall], dtype=np.float64)
    sharpe = np.array([metric.sharpe for metric in overall], dtype=np.float64)

    fig, axis = plt.subplots(figsize=(11, 7))
    scatter = axis.scatter(
        accuracy,
        returns,
        s=60.0 + 600.0 * coverage,
        c=np.nan_to_num(sharpe, nan=0.0),
        cmap="coolwarm",
        alpha=0.82,
        edgecolors="#222222",
        linewidths=0.5,
    )
    for metric in overall:
        axis.annotate(
            metric.strategy,
            (metric.accuracy, metric.total_return),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axis.axvline(0.5, color="#444444", linewidth=1, linestyle="--")
    axis.axhline(0.0, color="#444444", linewidth=1, linestyle="--")
    axis.set_title("Accuracy versus return")
    axis.set_xlabel("Directional accuracy")
    axis.set_ylabel("Total return")
    axis.grid(alpha=0.25)
    fig.colorbar(scatter, ax=axis, label="Sharpe")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_best_strategy_by_symbol(metrics: list[StrategyMetric], path: Path) -> None:
    symbols = sorted({metric.symbol for metric in metrics if metric.symbol != "ALL"})
    best_by_symbol = [
        sorted(
            [
                metric
                for metric in metrics
                if metric.symbol == symbol
                and np.isfinite(metric.accuracy)
                and metric.observations > 0
            ],
            key=metric_sort_key,
        )[0]
        for symbol in symbols
    ]
    fig, axis = plt.subplots(figsize=(11, 6))
    y_positions = np.arange(len(best_by_symbol))
    accuracies = [metric.accuracy for metric in best_by_symbol]
    axis.barh(y_positions, accuracies, color="#2ca02c")
    axis.axvline(0.5, color="#444444", linewidth=1, linestyle="--")
    axis.set_yticks(y_positions, labels=[metric.symbol for metric in best_by_symbol])
    axis.set_xlabel("Directional accuracy")
    axis.set_title("Best signal per commodity")
    axis.set_xlim(0.0, max(0.65, max(accuracies, default=0.0) + 0.03))
    axis.grid(axis="x", alpha=0.25)
    for row, metric in enumerate(best_by_symbol):
        axis.text(
            metric.accuracy + 0.006,
            row,
            f"{metric.strategy} {metric.accuracy:.1%}",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_accuracy_heatmap(metrics: list[StrategyMetric], path: Path) -> None:
    asset_metrics = [
        metric
        for metric in metrics
        if metric.symbol != "ALL"
        and np.isfinite(metric.accuracy)
        and metric.observations > 0
    ]
    symbols = sorted({metric.symbol for metric in asset_metrics})
    strategies = [
        metric.strategy
        for metric in sorted(metrics, key=metric_sort_key)
        if metric.symbol == "ALL" and np.isfinite(metric.accuracy)
    ]
    matrix = np.full((len(symbols), len(strategies)), np.nan, dtype=np.float64)
    lookup = {(metric.symbol, metric.strategy): metric for metric in asset_metrics}
    for row, symbol in enumerate(symbols):
        for column, strategy in enumerate(strategies):
            metric = lookup.get((symbol, strategy))
            if metric is not None:
                matrix[row, column] = metric.accuracy

    fig, axis = plt.subplots(figsize=(max(12, len(strategies) * 0.75), 5.5))
    image = axis.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.35, vmax=0.65)
    axis.set_xticks(
        np.arange(len(strategies)), labels=strategies, rotation=45, ha="right"
    )
    axis.set_yticks(np.arange(len(symbols)), labels=symbols)
    axis.set_title("Accuracy by commodity and signal")
    for row in range(len(symbols)):
        for column in range(len(strategies)):
            value = matrix[row, column]
            if np.isfinite(value):
                axis.text(
                    column,
                    row,
                    f"{value:.1%}",
                    ha="center",
                    va="center",
                    color="white" if value < 0.55 else "black",
                    fontsize=8,
                )
    fig.colorbar(image, ax=axis, label="Directional accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report_outputs(
    output_dir: Path,
    metrics: list[StrategyMetric],
    evaluations: dict[tuple[str, str], SignalEvaluation],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_metrics_csv(output_dir / "metrics.csv", metrics)
    plot_accuracy(metrics, output_dir / "accuracy_by_signal.png")
    plot_equity_curves(metrics, evaluations, output_dir / "equity_curves.png")
    plot_accuracy_heatmap(metrics, output_dir / "accuracy_heatmap.png")
    plot_accuracy_return_scatter(metrics, output_dir / "accuracy_return_scatter.png")
    plot_best_signal_equity_by_symbol(
        metrics,
        evaluations,
        output_dir / "best_signal_equity_by_symbol.png",
    )
    plot_best_strategy_by_symbol(metrics, output_dir / "best_strategy_by_commodity.png")
    plot_rolling_accuracy(metrics, evaluations, output_dir / "rolling_accuracy.png")
