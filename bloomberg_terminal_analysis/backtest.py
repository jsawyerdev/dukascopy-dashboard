"""Walk-forward backtest of the session_bias engine against real returns.

Tests the ALREADY-BUILT, pre-specified session-bias label (Bullish/Bearish/
Neutral -> +1/-1/0 position) for out-of-sample predictive power on the next
trading day's return, net of a data-derived transaction cost, against two
controls (plain momentum, buy-and-hold), plus a joint regression testing
whether the bias score carries information beyond momentum.

This deliberately does not retune, threshold-search, or cherry-pick among
the three session_bias sub-rules: doing so on this same data would be
exactly the data-snooping/multiple-hypothesis trap this project's README
warns about. The combined score and its existing thresholds are the single,
pre-specified hypothesis under test - see README's "Backtest" section for
what a pass or fail here does and does not establish.

At each decision point only sessions already complete as of that date are
used (no lookahead): the bias computed from sessions up to and including
day T is used to predict day T -> T+1's return, exactly as the CLI/
dashboard would have shown it live on day T.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import dukascopy_python
import numpy as np
import numpy.typing as npt
import pandas as pd

from . import data, session_bias
from .cli import configure_logging
from .config import DEFAULT_TICK_SIZES, INSTRUMENTS

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
_LABEL_POSITION = {"Bullish": 1.0, "Bearish": -1.0, "Neutral / Balanced": 0.0}


@dataclass(frozen=True)
class BacktestResult:
    """Summary statistics for one instrument's walk-forward backtest."""

    security: str
    n_sessions: int
    n_directional: int
    hit_rate: float
    cost_bps: float
    bias_sharpe_gross: float
    bias_sharpe_net: float
    momentum_sharpe_net: float
    buyhold_sharpe: float
    bias_ols_tstat: float
    momentum_ols_tstat: float
    permutation_pvalue: float


def annualized_sharpe(returns: npt.NDArray[np.float64]) -> float:
    """Annualized Sharpe ratio of a daily return series (no risk-free rate).

    A "constant" series can still show a nonzero std of ~1e-19 from float64
    summation order, not real variance, so this treats anything below 1e-12
    (far above float64 noise, far below any real daily-return volatility) as
    zero rather than comparing exactly to 0.0.
    """
    std = returns.std(ddof=1)
    if std < 1e-12:
        return 0.0
    return float(returns.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def apply_transaction_cost(
    positions: npt.NDArray[np.float64],
    gross_returns: npt.NDArray[np.float64],
    cost_bps: float,
) -> npt.NDArray[np.float64]:
    """Subtract a cost proportional to position turnover (full spread per unit changed)."""
    turnover = np.abs(np.diff(positions, prepend=0.0))
    cost = turnover * (cost_bps / 10_000.0)
    return gross_returns - cost


def ols_regression(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """OLS coefficients and classical (homoskedastic) t-statistics. ``x`` includes the
    intercept column."""
    n, k = x.shape
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    residuals = y - x @ beta
    dof = n - k
    sigma2 = float(residuals @ residuals) / dof
    xtx_inv = np.linalg.inv(x.T @ x)
    se = np.sqrt(np.diag(xtx_inv) * sigma2)
    tstats = beta / se
    return beta, tstats


def permutation_pvalue(
    positions: npt.NDArray[np.float64],
    returns: npt.NDArray[np.float64],
    cost_bps: float,
    *,
    n_perm: int,
    rng: np.random.Generator,
) -> float:
    """One-sided permutation p-value: fraction of random position-orderings (same
    multiset of positions, same realized returns) whose net mean return matches or
    beats the observed one. Makes no distributional assumption about the returns."""

    def net_mean(pos: npt.NDArray[np.float64]) -> float:
        gross = pos * returns
        net = apply_transaction_cost(pos, gross, cost_bps)
        return float(net.mean())

    observed = net_mean(positions)
    at_least_as_good = 1  # add-one smoothing: never report p=0
    for _ in range(n_perm):
        if net_mean(rng.permutation(positions)) >= observed:
            at_least_as_good += 1
    return at_least_as_good / (n_perm + 1)


def estimate_spread_bps(security: str, *, lookback_days: int) -> float:
    """Mean relative bid/ask spread on daily closes, as a data-derived one-way cost."""
    instrument = INSTRUMENTS[security]
    end = datetime.now(UTC)
    start = end - timedelta(days=lookback_days)
    bid = data.fetch_daily_history(security, lookback_days=lookback_days)
    ask_raw: pd.DataFrame = dukascopy_python.fetch(
        instrument,
        dukascopy_python.INTERVAL_DAY_1,
        dukascopy_python.OFFER_SIDE_ASK,
        start,
        end,
    )
    ask_raw.index = pd.to_datetime(ask_raw.index, utc=True)
    aligned = pd.DataFrame({"bid": bid["Close"], "ask": ask_raw["close"]}).dropna()
    mid = (aligned["bid"] + aligned["ask"]) / 2
    relative_spread = (aligned["ask"] - aligned["bid"]) / mid
    return float(relative_spread.mean() * 10_000)


def run_backtest(
    security: str,
    *,
    lookback_days: int = 730,
    bias_sessions: int = 5,
    tick_size: float | None = None,
    value_area_fraction: float = 0.70,
    initial_balance_brackets: int = 2,
    intraday_interval: str = dukascopy_python.INTERVAL_MIN_30,
    n_permutations: int = 2000,
    seed: int = 0,
) -> BacktestResult:
    """Walk the session_bias engine forward through history and score it."""
    if tick_size is None:
        tick_size = DEFAULT_TICK_SIZES[security]

    daily = data.fetch_daily_history(security, lookback_days=lookback_days)
    intraday = data.fetch_intraday_history(
        security, lookback_days=lookback_days, interval=intraday_interval
    )
    all_sessions = data.split_into_sessions(intraday)
    # A handful of historical sessions (holidays, thin liquidity, feed gaps)
    # have fewer bars than initial_balance_brackets needs; skip them rather
    # than fail the whole multi-year walk-forward over a handful of days.
    usable_sessions = [
        (d, bars) for d, bars in all_sessions if len(bars) >= initial_balance_brackets
    ]
    skipped = len(all_sessions) - len(usable_sessions)
    if skipped:
        logger.warning(
            "%s: skipping %d/%d session(s) with fewer than %d bars",
            security,
            skipped,
            len(all_sessions),
            initial_balance_brackets,
        )
    records = session_bias.build_session_records(
        usable_sessions,
        tick_size=tick_size,
        value_area_fraction=value_area_fraction,
        initial_balance_brackets=initial_balance_brackets,
    )
    if len(records) < bias_sessions + 2:
        raise ValueError(
            f"only {len(records)} sessions available for {security!r}; "
            f"need at least {bias_sessions + 2}"
        )

    daily_dates = pd.DatetimeIndex(daily.index).date
    daily_closes = daily["Close"].to_numpy()

    bias_positions: list[float] = []
    bias_scores: list[float] = []
    momentum_returns: list[float] = []
    next_returns: list[float] = []

    for i in range(bias_sessions - 1, len(records)):
        window = records[i - bias_sessions + 1 : i + 1]
        bias = session_bias.compute_session_bias(window)
        decision_date = pd.Timestamp(window[-1].date).date()

        matches = np.flatnonzero(daily_dates == decision_date)
        if matches.size == 0:
            continue
        idx = int(matches[0])
        if idx + 1 >= daily_closes.size or idx - bias_sessions + 1 < 0:
            continue

        bias_positions.append(_LABEL_POSITION[bias.label])
        bias_scores.append(float(bias.score))
        momentum_returns.append(
            daily_closes[idx] / daily_closes[idx - bias_sessions + 1] - 1.0
        )
        next_returns.append(daily_closes[idx + 1] / daily_closes[idx] - 1.0)

    n = len(next_returns)
    if n < 30:
        raise ValueError(
            f"only {n} aligned decision points for {security!r}; too few for a meaningful backtest"
        )

    positions = np.array(bias_positions)
    scores = np.array(bias_scores)
    momentum = np.array(momentum_returns)
    returns = np.array(next_returns)
    momentum_positions = np.sign(momentum)

    cost_bps = estimate_spread_bps(security, lookback_days=lookback_days)

    gross = positions * returns
    net = apply_transaction_cost(positions, gross, cost_bps)
    momentum_net = apply_transaction_cost(
        momentum_positions, momentum_positions * returns, cost_bps
    )

    directional = positions != 0
    n_directional = int(directional.sum())
    hit_rate = (
        float(np.mean(np.sign(returns[directional]) == positions[directional]))
        if n_directional
        else float("nan")
    )

    design = np.column_stack([np.ones(n), momentum, scores])
    _, tstats = ols_regression(design, returns)

    rng = np.random.default_rng(seed)
    p_value = permutation_pvalue(
        positions, returns, cost_bps, n_perm=n_permutations, rng=rng
    )

    return BacktestResult(
        security=security,
        n_sessions=n,
        n_directional=n_directional,
        hit_rate=hit_rate,
        cost_bps=cost_bps,
        bias_sharpe_gross=annualized_sharpe(gross),
        bias_sharpe_net=annualized_sharpe(net),
        momentum_sharpe_net=annualized_sharpe(momentum_net),
        buyhold_sharpe=annualized_sharpe(returns),
        bias_ols_tstat=float(tstats[2]),
        momentum_ols_tstat=float(tstats[1]),
        permutation_pvalue=p_value,
    )


_COLUMNS = [
    "Security",
    "N",
    "N.dir",
    "Hit%",
    "Cost(bps)",
    "SharpeG",
    "SharpeN",
    "MomSharpe",
    "B&H Sharpe",
    "Bias-t",
    "Mom-t",
    "p-value",
]


def _print_report(results: list[BacktestResult]) -> None:
    from rich.console import Console
    from rich.table import Table

    table = Table(title="Session-bias walk-forward backtest (not investment advice)")
    for column in _COLUMNS:
        table.add_column(
            column, justify="right" if column != "Security" else "left", overflow="fold"
        )

    for r in results:
        style = "bold green" if r.permutation_pvalue < 0.05 else "dim"
        table.add_row(
            r.security,
            str(r.n_sessions),
            str(r.n_directional),
            f"{r.hit_rate:.1%}" if not np.isnan(r.hit_rate) else "n/a",
            f"{r.cost_bps:.2f}",
            f"{r.bias_sharpe_gross:+.2f}",
            f"{r.bias_sharpe_net:+.2f}",
            f"{r.momentum_sharpe_net:+.2f}",
            f"{r.buyhold_sharpe:+.2f}",
            f"{r.bias_ols_tstat:+.2f}",
            f"{r.momentum_ols_tstat:+.2f}",
            f"[{style}]{r.permutation_pvalue:.3f}[/{style}]",
        )
    Console().print(table)
    print(
        "N=aligned sessions, N.dir=directional calls, Hit%=direction accuracy on those, "
        "Cost=data-derived one-way spread, SharpeG/N=bias strategy gross/net annualized Sharpe, "
        "MomSharpe=momentum-control net Sharpe, B&H=buy-and-hold Sharpe, "
        "Bias-t/Mom-t=OLS t-stats for next-day return ~ momentum + bias_score, "
        "p-value=permutation test on the bias strategy's net mean return (green if < 0.05)."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--security", default="gold", choices=sorted(INSTRUMENTS))
    parser.add_argument(
        "--all", action="store_true", help="backtest all four instruments"
    )
    parser.add_argument("--lookback-days", type=int, default=730)
    parser.add_argument("--bias-sessions", type=int, default=5)
    parser.add_argument("--tpo-tick-size", type=float, default=None)
    parser.add_argument("--value-area-fraction", type=float, default=0.70)
    parser.add_argument("--initial-balance-brackets", type=int, default=2)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_logging(args.log_level)

    securities = sorted(INSTRUMENTS) if args.all else [args.security]
    results: list[BacktestResult] = []
    for security in securities:
        logger.info("backtesting %s...", security)
        try:
            results.append(
                run_backtest(
                    security,
                    lookback_days=args.lookback_days,
                    bias_sessions=args.bias_sessions,
                    tick_size=args.tpo_tick_size,
                    value_area_fraction=args.value_area_fraction,
                    initial_balance_brackets=args.initial_balance_brackets,
                    n_permutations=args.permutations,
                    seed=args.seed,
                )
            )
        except Exception as exc:  # noqa: BLE001 - continue the batch, report at the end
            logger.error("failed: %s: %s", security, exc)

    if not results:
        raise RuntimeError("no instrument produced a result")
    _print_report(results)


if __name__ == "__main__":
    main()
