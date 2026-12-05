"""Shared matplotlib style for report figures (static PNGs for the PDF)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order - colour follows the model, never its rank.
COLORS = {
    "lgbm": "#257de0",
    "baseline_logreg": "#f47230",
    "fallback_heuristic": "#00b894",
    "baseline_dummy": "#8a8a8a",
}
LABELS = {
    "lgbm": "LightGBM (selected)",
    "baseline_logreg": "Logistic regression baseline",
    "fallback_heuristic": "Fallback heuristic",
    "baseline_dummy": "Dummy (prior) baseline",
}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"


def style_axes(ax, title: str | None = None) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=11)


def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
