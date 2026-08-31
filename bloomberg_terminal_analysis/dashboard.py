"""Bloomberg-terminal-style static analysis dashboard.

Combines three analytical families into one static PNG, each panel showing
its computed statistics directly on the chart so the numbers behind the
picture are visible, not just the picture:

  - Upper: raw price line chart with local swing highs/lows and drawdown
    (retracement) shading. No indicator overlay.
  - Lower-left: TPO Market Profile for one session - POC, VAH/VAL, Initial
    Balance, range extension, single prints, poor high/low.
  - Lower-right: security-vs-benchmark daily-return regression with marginal
    return histograms - beta, alpha, correlation, R^2.
  - Bottom strip: rebased cumulative performance, security vs benchmark.

matplotlib only renders precomputed numpy/pandas arrays; every statistic
shown is computed in price_analysis.py / regression.py / tpo_profile.py.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from . import terminal_style as ts
from .price_analysis import PriceAnalysis
from .regression import RegressionResult
from .session_bias import SessionBias
from .tpo_profile import TPOSession, bracket_touch_grid


def render_dashboard(
    *,
    security: str,
    benchmark: str,
    daily: pd.DataFrame,
    merged: pd.DataFrame,
    price_analysis: PriceAnalysis,
    regression: RegressionResult,
    tpo_session: TPOSession,
    tpo_highs: np.ndarray,
    tpo_lows: np.ndarray,
    tpo_tick_size: float,
    tpo_session_date: str,
    tpo_bracket_label: str,
    value_area_fraction: float,
    initial_balance_brackets: int,
    session_bias: SessionBias,
) -> Figure:
    """Build the full dashboard figure. Caller is responsible for saving it."""
    ts.apply_terminal_style()
    fig = plt.figure(figsize=(19, 11.5), dpi=150)

    fig.text(
        0.045,
        0.98,
        f"{security.upper()}  -  STATIC TERMINAL ANALYSIS",
        color=ts.AMBER,
        fontsize=13,
        fontfamily="monospace",
        fontweight="bold",
        va="top",
    )
    _draw_header(fig, security, benchmark, daily, regression)

    # top is well clear of the header bar (ends at y=0.95): the price panel's
    # title floats ~0.02 above its own axes box, so it needs that much room
    # below the header or the two rows of text collide.
    gs = fig.add_gridspec(
        nrows=3,
        ncols=2,
        height_ratios=[3.1, 3.4, 1.3],
        left=0.045,
        right=0.975,
        top=0.86,
        bottom=0.055,
        hspace=0.55,
        wspace=0.16,
    )

    ax_price = fig.add_subplot(gs[0, :])
    _render_price_panel(ax_price, daily, price_analysis, security)

    ax_tpo = fig.add_subplot(gs[1, 0])
    _render_tpo_panel(
        ax_tpo,
        tpo_session,
        tpo_highs,
        tpo_lows,
        tick_size=tpo_tick_size,
        security=security,
        session_date=tpo_session_date,
        bracket_label=tpo_bracket_label,
        value_area_fraction=value_area_fraction,
        initial_balance_brackets=initial_balance_brackets,
    )

    sub_reg = gs[1, 1].subgridspec(
        2, 2, width_ratios=[4, 1], height_ratios=[1, 4], wspace=0.06, hspace=0.06
    )
    ax_scatter = fig.add_subplot(sub_reg[1, 0])
    ax_hist_top = fig.add_subplot(sub_reg[0, 0], sharex=ax_scatter)
    ax_hist_right = fig.add_subplot(sub_reg[1, 1], sharey=ax_scatter)
    _render_regression_panel(
        ax_scatter,
        ax_hist_top,
        ax_hist_right,
        regression,
        security=security,
        benchmark=benchmark,
    )

    ax_rel = fig.add_subplot(gs[2, :])
    _render_relative_performance_panel(
        ax_rel, merged, security=security, benchmark=benchmark, bias=session_bias
    )

    return fig


def _draw_header(
    fig: Figure,
    security: str,
    benchmark: str,
    daily: pd.DataFrame,
    regression: RegressionResult,
) -> None:
    last = daily.iloc[-1]
    prev_close = (
        float(daily["Close"].iloc[-2]) if len(daily) > 1 else float(last["Close"])
    )
    change = float(last["Close"]) - prev_close
    change_pct = change / prev_close if prev_close else 0.0

    fields = {
        "Last": f"{last['Close']:.2f}",
        "Chg": f"{change:+.2f} ({change_pct:+.2%})",
        "Open": f"{last['Open']:.2f}",
        "High": f"{last['High']:.2f}",
        "Low": f"{last['Low']:.2f}",
        "Volume": f"{last['Volume']:,.2f}",
        f"Beta vs {benchmark}": f"{regression.beta:.2f}",
        "Range": f"{daily.index.min().date()} - {daily.index.max().date()}",
    }
    value_colors = {"Chg": ts.GREEN if change >= 0 else ts.RED}
    ts.draw_header_bar(
        fig, (0.045, 0.905, 0.93, 0.05), fields, value_colors=value_colors
    )


def _render_price_panel(
    ax: Axes, daily: pd.DataFrame, pa: PriceAnalysis, security: str
) -> None:
    dates = daily.index
    closes = daily["Close"].to_numpy()
    running_max = np.maximum.accumulate(closes)

    ax.plot(dates, closes, color=ts.AMBER, linewidth=1.1, zorder=3)
    ax.fill_between(
        dates,
        closes,
        running_max,
        where=closes < running_max,
        color=ts.RED,
        alpha=0.18,
        interpolate=True,
        zorder=2,
    )

    if pa.swing_high_idx.size:
        ax.scatter(
            dates[pa.swing_high_idx],
            closes[pa.swing_high_idx],
            marker="v",
            color="white",
            s=16,
            zorder=4,
        )
    if pa.swing_low_idx.size:
        ax.scatter(
            dates[pa.swing_low_idx],
            closes[pa.swing_low_idx],
            marker="^",
            color="white",
            s=16,
            zorder=4,
        )

    ymin, ymax = float(closes.min()), float(closes.max())
    pad = (ymax - ymin) * 0.08 or 1.0
    ax.set_ylim(ymin - pad, ymax + pad)

    event_idx = np.union1d(pa.swing_high_idx, pa.swing_low_idx)
    if event_idx.size:
        y_events = np.full(event_idx.size, ymin - pad * 0.55)
        ax.scatter(
            dates[event_idx],
            y_events,
            color="#FFD400",
            s=10,
            marker="o",
            zorder=4,
            clip_on=False,
        )

    trough = pa.max_drawdown_trough_idx
    ax.annotate(
        f"MAX DD {pa.max_drawdown:.1%}",
        xy=(dates[trough], closes[trough]),
        xytext=(12, -18),
        textcoords="offset points",
        color=ts.RED,
        fontsize=ts.ANNOTATION_FONTSIZE,
        fontfamily="monospace",
        arrowprops={"arrowstyle": "-", "color": ts.RED, "linewidth": 0.8},
    )

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(ax.xaxis.get_major_locator())
    )
    ax.set_ylabel("Price")
    ts.style_axes(ax, f"{security} Price - Swings, Drawdown & Event Markers")


def _render_tpo_panel(
    ax: Axes,
    session: TPOSession,
    highs: np.ndarray,
    lows: np.ndarray,
    *,
    tick_size: float,
    security: str,
    session_date: str,
    bracket_label: str,
    value_area_fraction: float,
    initial_balance_brackets: int,
) -> None:
    prices, labels, touched = bracket_touch_grid(highs, lows, tick_size=tick_size)
    profile = session.profile
    n_brackets = len(labels)

    ax.axvspan(
        -0.5, initial_balance_brackets - 0.5, color="#00CFFF", alpha=0.05, zorder=0
    )
    ax.axhspan(profile.val, profile.vah, color=ts.AMBER, alpha=0.07, zorder=0)

    in_value_area = (prices >= profile.val) & (prices <= profile.vah)
    for i, price in enumerate(prices):
        color = ts.AMBER if in_value_area[i] else ts.DIM
        weight = "bold" if price == profile.poc else "normal"
        for b in range(n_brackets):
            if touched[i, b]:
                ax.text(
                    b,
                    price,
                    labels[b],
                    fontsize=ts.DENSE_TICK_FONTSIZE,
                    color="white" if price == profile.poc else color,
                    fontfamily="monospace",
                    fontweight=weight,
                    ha="center",
                    va="center",
                )

    ax.axhline(profile.poc, color="white", linewidth=0.8, linestyle="--", zorder=1)
    ax.axhline(profile.vah, color=ts.AMBER, linewidth=0.7, linestyle=":", zorder=1)
    ax.axhline(profile.val, color=ts.AMBER, linewidth=0.7, linestyle=":", zorder=1)

    if session.single_prints.size:
        ax.scatter(
            np.full(session.single_prints.size, n_brackets - 0.15),
            session.single_prints,
            marker="_",
            color=ts.RED,
            s=60,
            zorder=4,
        )

    stats = (
        f"POC  {profile.poc:.4g}\n"
        f"VAH  {profile.vah:.4g}\n"
        f"VAL  {profile.val:.4g}\n"
        f"VA%  {profile.achieved_fraction:.0%} (target {value_area_fraction:.0%})\n"
        f"IB   {session.initial_balance_low:.4g}-{session.initial_balance_high:.4g}\n"
        f"RExt +{session.range_extension_up:.4g} / -{session.range_extension_down:.4g}\n"
        f"Structure  {'Balanced' if session.is_balanced else 'Directional'}\n"
        f"Poor High/Low  {session.poor_high}/{session.poor_low}"
    )
    # x in data coords (clear of the letter columns), y in axes-fraction (pinned to
    # the top regardless of price range) so the box stays inside this panel only.
    ts.stat_box(ax, n_brackets + 0.6, 0.98, stats, transform=ax.get_xaxis_transform())

    price_min, price_max = float(prices.min()), float(prices.max())
    pad = tick_size * 2.5
    ax.set_ylim(price_min - pad, price_max + pad)
    ax.set_xlim(-0.7, n_brackets + 8.0)
    ax.set_xticks(range(n_brackets))
    ax.set_xticklabels(labels, fontsize=ts.DENSE_TICK_FONTSIZE)
    ax.set_ylabel("Price")
    ax.set_xlabel(f"TPO bracket ({bracket_label})")
    ts.style_axes(ax, f"{security} TPO Profile - {session_date} ({tick_size:g} tick)")


def _render_regression_panel(
    ax_scatter: Axes,
    ax_hist_top: Axes,
    ax_hist_right: Axes,
    reg: RegressionResult,
    *,
    security: str,
    benchmark: str,
) -> None:
    x_pct, y_pct = reg.x * 100, reg.y * 100

    ax_scatter.scatter(
        x_pct, y_pct, s=10, color=ts.AMBER, alpha=0.45, edgecolors="none"
    )
    xs = np.array([x_pct.min(), x_pct.max()])
    ax_scatter.plot(
        xs, reg.alpha * 100 + reg.beta * xs, color=ts.RED, linewidth=1.6, zorder=4
    )
    ax_scatter.axhline(0, color=ts.SPINE, linewidth=0.6)
    ax_scatter.axvline(0, color=ts.SPINE, linewidth=0.6)

    stats = (
        f"Beta   {reg.beta:.3f}\n"
        f"Alpha  {reg.alpha * 100:.3f}%\n"
        f"Corr   {reg.correlation:.3f}\n"
        f"R^2    {reg.r_squared:.3f}\n"
        f"p      {reg.p_value:.2e}\n"
        f"n      {reg.x.size}"
    )
    ts.stat_box(ax_scatter, 0.02, 0.98, stats)

    ax_hist_top.hist(x_pct, bins=30, color=ts.AMBER, alpha=0.6)
    ax_hist_right.hist(
        y_pct, bins=30, orientation="horizontal", color=ts.AMBER, alpha=0.6
    )
    for ax in (ax_hist_top, ax_hist_right):
        ax.set_facecolor(ts.BACKGROUND)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(labelbottom=False, labelleft=False, bottom=False, left=False)
    plt.setp(ax_hist_top.get_xticklabels(), visible=False)
    plt.setp(ax_hist_right.get_yticklabels(), visible=False)

    ax_scatter.set_xlabel(f"{benchmark} daily return (%)")
    ax_scatter.set_ylabel(f"{security} daily return (%)")
    # Title goes on ax_hist_top, not ax_scatter: ax_scatter's title would float
    # in the space ax_hist_top already occupies (shared x, stacked with a small
    # hspace) and get visually clipped by the histogram bars.
    ts.style_axes(ax_scatter, "")
    ax_hist_top.set_title(
        f"{security} vs {benchmark} - Return Regression".upper(),
        loc="left",
        fontsize=ts.TITLE_FONTSIZE,
        color=ts.AMBER,
        fontfamily="monospace",
    )


def _draw_bias_box(ax: Axes, bias: SessionBias) -> None:
    """Draw the next-session bias readout: label/score/regime plus every
    rule that fired, so the score is never shown without its reasoning."""
    color = {"Bullish": ts.GREEN, "Bearish": ts.RED}.get(bias.label, ts.DIM)
    regime_line = (
        f"REGIME: {bias.regime.upper()} "
        f"({bias.directional_sessions}/{bias.total_sessions} directional)"
    )
    lines = [
        f"NEXT-SESSION BIAS: {bias.label.upper()} ({bias.score:+d})",
        regime_line,
        *(f"- {rule}" for rule in bias.rules),
    ]
    ts.stat_box(ax, 0.60, 0.95, "\n".join(lines), color=color)


def _render_relative_performance_panel(
    ax: Axes, merged: pd.DataFrame, *, security: str, benchmark: str, bias: SessionBias
) -> None:
    sec_cum = merged["security_close"] / merged["security_close"].iloc[0] * 100
    bench_cum = merged["benchmark_close"] / merged["benchmark_close"].iloc[0] * 100

    ax.plot(merged.index, sec_cum, color=ts.AMBER, linewidth=1.1, label=security)
    ax.plot(merged.index, bench_cum, color="#66CCFF", linewidth=1.1, label=benchmark)
    ax.axhline(100, color=ts.SPINE, linewidth=0.6)

    _draw_bias_box(ax, bias)

    legend = ax.legend(
        loc="upper left",
        fontsize=ts.STAT_FONTSIZE,
        facecolor="black",
        edgecolor=ts.SPINE,
        framealpha=0.85,
    )
    for text in legend.get_texts():
        text.set_color(ts.AMBER)
        text.set_fontfamily("monospace")

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(ax.xaxis.get_major_locator())
    )
    ax.set_ylabel("Rebased = 100")
    ts.style_axes(ax, "Relative Performance")


def save_dashboard(fig: Figure, path: str) -> None:
    """Save the dashboard figure, preserving the terminal background color."""
    fig.savefig(path, facecolor=fig.get_facecolor())
