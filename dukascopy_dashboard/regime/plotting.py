# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Price + regime-state timeline: two stacked single-axis panels sharing x.

Never a dual-axis overlay of price and a categorical label -- price gets its
own panel, the regime timeline gets its own panel below it, joined only by a
shared x-axis.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid")

PRICE_COLOR = "#1a1a1a"
NOVEL_COLOR = "#d62728"


def plot_regime_timeline(
    label: str,
    price: pd.Series,
    regimes: pd.DataFrame,
    output_dir: Path,
    show: bool = False,
) -> Path:
    """regimes must have columns: label, novel_regime_candidate, split; indexed
    like price. Renders price on top and a colored regime-state strip below,
    with the most recent bar's label called out."""
    ordered_labels = list(
        dict.fromkeys(regimes["label"])
    )  # first-appearance order, stable per run
    palette = dict(
        zip(
            ordered_labels,
            sns.color_palette("tab10", n_colors=len(ordered_labels)),
            strict=True,
        )
    )

    fig, (ax_price, ax_regime) = plt.subplots(
        2,
        1,
        figsize=(16, 8),
        sharex=True,
        height_ratios=[3, 1],
        gridspec_kw={"hspace": 0.06},
    )

    ax_price.plot(price.index, price.values, color=PRICE_COLOR, linewidth=1.4)
    ax_price.set_ylabel("close")
    ax_price.set_title(f"{label.upper()} — price and regime timeline")

    for state_label in ordered_labels:
        mask = regimes["label"] == state_label
        ax_regime.fill_between(
            regimes.index,
            0,
            1,
            where=mask,
            step="post",
            color=palette[state_label],
            label=state_label,
            linewidth=0,
        )

    novel_mask = regimes["novel_regime_candidate"]
    if novel_mask.any():
        ax_regime.scatter(
            regimes.index[novel_mask],
            [1.08] * int(novel_mask.sum()),
            marker="v",
            s=14,
            color=NOVEL_COLOR,
            label="novel_regime_candidate",
            clip_on=False,
        )

    holdout_start = regimes.index[regimes["split"] == "holdout"].min()
    if pd.notna(holdout_start):
        for ax in (ax_price, ax_regime):
            ax.axvline(
                holdout_start, color="gray", linestyle="--", linewidth=1, alpha=0.7
            )
        ax_price.text(
            holdout_start,
            ax_price.get_ylim()[1],
            " holdout →",
            fontsize=8,
            color="gray",
            va="top",
        )

    current_label = regimes["label"].iloc[-1]
    current_time = regimes.index[-1]
    ax_price.annotate(
        f"now: {current_label}",
        xy=(current_time, price.iloc[-1]),
        xytext=(-10, 15),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        ha="right",
        arrowprops={"arrowstyle": "->", "color": PRICE_COLOR},
    )

    ax_regime.set_yticks([])
    ax_regime.set_ylim(0, 1.15)
    ax_regime.set_xlabel("time (UTC)")
    ax_regime.legend(
        loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False, ncols=1
    )
    fig.autofmt_xdate()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{label}_regime_timeline.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    logger.info("wrote %s", out_path)

    if show:
        plt.show()
    plt.close(fig)
    return out_path
