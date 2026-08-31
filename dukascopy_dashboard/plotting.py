# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Single-axis overlay plot: price and every engineered feature, z-score normalized."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .features import FEATURE_COLUMNS
from .indicators import INDICATOR_COLUMNS

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid")

# Price drawn thick and dark; features drawn thin in a fixed, distinguishable order.
PRICE_COLOR = "#1a1a1a"
OVERLAY_COLUMNS = FEATURE_COLUMNS + INDICATOR_COLUMNS
FEATURE_PALETTE = sns.color_palette("tab20", n_colors=len(OVERLAY_COLUMNS))


def _robust_zscore(series: pd.Series) -> pd.Series:
    """Median/IQR normalization: resistant to the single wick/gap outlier that
    would otherwise dominate a mean/std z-score and flatten every other line."""
    median = series.median()
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    if not iqr or pd.isna(iqr):
        return series * 0.0
    return (series - median) / iqr


def plot_instrument(
    label: str, df: pd.DataFrame, output_dir: Path, show: bool = False
) -> Path:
    """Render price + all features z-score normalized on one shared y-axis; save PNG."""
    data = df.dropna(subset=["close"]).copy()

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.plot(
        data.index,
        _robust_zscore(data["close"]),
        label="close (price)",
        color=PRICE_COLOR,
        linewidth=2.2,
        zorder=len(OVERLAY_COLUMNS) + 1,
    )

    for color, column in zip(FEATURE_PALETTE, OVERLAY_COLUMNS, strict=True):
        if column not in data.columns:
            continue
        ax.plot(
            data.index,
            _robust_zscore(data[column]),
            label=column,
            color=color,
            linewidth=0.9,
            alpha=0.85,
        )

    ax.set_title(f"{label.upper()} — price and feature overlay (robust z-score)")
    ax.set_xlabel("time (UTC)")
    ax.set_ylabel("(x - median) / IQR")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{label}.png"
    fig.savefig(out_path, dpi=150)
    logger.info("wrote %s", out_path)

    if show:
        plt.show()
    plt.close(fig)
    return out_path
