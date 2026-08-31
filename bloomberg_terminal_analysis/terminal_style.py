"""Matplotlib styling helpers for a Bloomberg-terminal look.

Black background, amber primary text/lines, faint white gridlines, monospace
throughout. Kept separate from the panel-drawing code in ``dashboard.py`` so
the "terminal chrome" (rcParams, axis styling, header bar) stays reusable and
independent of any one panel's data.

Font sizes are named constants, not magic numbers, so every panel that plays
the same visual role (a stat box, a dense tick label, an annotation) renders
at the same size.
"""

from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.figure import Figure

BACKGROUND = "#000000"
AMBER = "#FF9900"
DIM = "#8A8A8A"
GRID = "#FFFFFF"
SPINE = "#3A3A3A"
GREEN = "#00C805"
RED = "#FF3B30"

# Prefer a real monospace face over matplotlib's bundled DejaVu Sans Mono
# fallback when one is installed; degrades cleanly where it isn't.
MONOSPACE_STACK = ["Menlo", "Monaco", "DejaVu Sans Mono", "monospace"]

TITLE_FONTSIZE = 9
TICK_FONTSIZE = 8
DENSE_TICK_FONTSIZE = 7
STAT_FONTSIZE = 7.5
ANNOTATION_FONTSIZE = 8
HEADER_LABEL_FONTSIZE = 7.5
HEADER_VALUE_FONTSIZE = 10


def apply_terminal_style() -> None:
    """Set matplotlib rcParams so every subsequent figure gets the look."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "text.color": AMBER,
            "axes.labelcolor": AMBER,
            "axes.edgecolor": SPINE,
            "xtick.color": AMBER,
            "ytick.color": AMBER,
            "grid.color": GRID,
            "grid.alpha": 0.15,
            "font.family": "monospace",
            "font.monospace": MONOSPACE_STACK,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def style_axes(ax: Axes, title: str) -> None:
    """Apply the terminal panel look to one axes: amber title, faint grid,
    hidden top/right spines."""
    ax.set_title(
        title.upper(),
        loc="left",
        fontsize=TITLE_FONTSIZE,
        color=AMBER,
        fontfamily="monospace",
    )
    ax.tick_params(axis="both", colors=AMBER, labelsize=TICK_FONTSIZE)
    ax.grid(True, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_color(SPINE)


def stat_box(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    *,
    transform: object = None,
    color: str = AMBER,
) -> None:
    """Draw a boxed stat readout at (x, y) in ``transform`` coords (defaults
    to axes-fraction), anchored top-left. Used for every panel's "show the
    working" numbers box so they all match."""
    ax.text(
        x,
        y,
        text,
        transform=transform if transform is not None else ax.transAxes,
        fontsize=STAT_FONTSIZE,
        color=color,
        fontfamily="monospace",
        va="top",
        ha="left",
        bbox={"facecolor": "black", "edgecolor": SPINE, "boxstyle": "round,pad=0.4"},
    )


def draw_header_bar(
    fig: Figure,
    rect: tuple[float, float, float, float],
    fields: dict[str, str],
    *,
    value_colors: dict[str, str] | None = None,
) -> None:
    """Render a terminal-style quote header: dim gray labels, amber values,
    evenly spaced left to right across ``rect`` (figure-fraction coords).

    ``value_colors`` optionally overrides a field's value color (e.g. green
    or red for a signed daily change) by field name.
    """
    value_colors = value_colors or {}
    ax = fig.add_axes(rect)
    ax.set_facecolor(BACKGROUND)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    n = len(fields)
    for i, (label, value) in enumerate(fields.items()):
        x = (i + 0.5) / n
        color = value_colors.get(label, AMBER)
        ax.text(
            x,
            0.68,
            label.upper(),
            transform=ax.transAxes,
            fontsize=HEADER_LABEL_FONTSIZE,
            color=DIM,
            fontfamily="monospace",
            ha="center",
            va="center",
        )
        ax.text(
            x,
            0.22,
            value,
            transform=ax.transAxes,
            fontsize=HEADER_VALUE_FONTSIZE,
            color=color,
            fontfamily="monospace",
            fontweight="bold",
            ha="center",
            va="center",
        )
