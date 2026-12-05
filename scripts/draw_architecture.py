"""Draws docs/architecture.png and docs/architecture.svg.

    python scripts/draw_architecture.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs"

INK, INK2 = "#191919", "#5c5c5c"
LANES = {
    "offline": ("#eaf2fc", "#257de0", "OFFLINE  ·  training pipeline (batch, re-run on retrain)"),
    "online": ("#fdf0e8", "#e0662a", "ONLINE  ·  real-time scoring service"),
    "monitor": ("#e6f6f1", "#0f9d78", "MONITORING  ·  daily job on logged traffic"),
}


def box(ax, x, y, w, h, title, sub, edge, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                lw=1.4, ec=edge, fc=fill, zorder=3))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=INK, zorder=4)
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=8.2,
            color=INK2, zorder=4, linespacing=1.25)


def arrow(ax, p, q, color=INK2, style="-|>", ls="-", rad=0.0, label=None, lpos=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, lw=1.3,
                                 color=color, ls=ls, zorder=2,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        lx, ly = lpos or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.18)
        ax.text(lx, ly, label, ha="center", va="center", fontsize=7.8, color=color,
                style="italic", zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9))


def lane(ax, y, h, key):
    fill, edge, label = LANES[key]
    ax.add_patch(FancyBboxPatch((0.15, y), 17.7, h, boxstyle="round,pad=0,rounding_size=0.2",
                                lw=0, fc=fill, zorder=0))
    ax.text(0.4, y + h - 0.28, label, fontsize=8.6, fontweight="bold", color=edge, va="center")


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 8.6))
    ax.set_xlim(-0.15, 18)
    ax.set_ylim(0, 10.3)
    ax.axis("off")

    ax.text(0.15, 10.05, "Credit-card fraud scoring: mini production ML system",
            fontsize=15, fontweight="bold", color=INK, va="center")

    # ---------------- offline lane
    lane(ax, 6.55, 3.15, "offline")
    b = "#257de0"
    box(ax, 0.45, 7.0, 2.6, 1.6, "creditcard.csv", "284,807 txns\n0.17 % fraud", b)
    box(ax, 3.55, 7.0, 3.0, 1.6, "data_pipeline.py", "schema check · dedupe\ntemporal 70/15/15 split\nleakage audit", b)
    box(ax, 7.05, 7.0, 3.2, 1.6, "train.py", "baselines + LightGBM grid\nselect on val PR-AUC\ncost-tuned threshold (val)", b)
    box(ax, 10.75, 7.0, 3.0, 1.6, "evaluate.py", "test set used once\nPR-AUC + bootstrap CI\nbusiness cost", b)
    box(ax, 14.25, 7.0, 3.4, 1.6, "artifacts/", "model.joblib · fallback.json\nmetadata.json\nreference_profile.json", b, "#f4f8fe")
    for x0, x1 in ((3.05, 3.55), (6.55, 7.05), (10.25, 10.75)):
        arrow(ax, (x0, 7.8), (x1, 7.8), b)
    arrow(ax, (8.65, 8.6), (15.95, 8.6), b, rad=-0.18, label="joblib / JSON export", lpos=(12.3, 9.38))

    # ---------------- online lane
    lane(ax, 3.35, 3.0, "online")
    o = "#e0662a"
    box(ax, 0.45, 3.75, 2.6, 1.7, "Client", "card switch / CLI\nPOST /predict\nPOST /predict/batch", o)
    box(ax, 3.55, 3.75, 3.0, 1.7, "FastAPI  app.py", "/health · /metrics\nrequest-id + timing\nstructured errors", o)
    box(ax, 7.05, 3.75, 3.2, 1.7, "Pydantic schemas", "extra=forbid · no NaN/inf\nbounds checks\nbad input → 422", o)
    box(ax, 10.75, 3.75, 3.0, 1.7, "FraudService", "loaded once at start-up\ncircuit breaker\nscore → threshold", o)
    box(ax, 14.25, 4.95, 3.4, 1.0, "1 · LightGBM pipeline", "clip → impute → scale → model", o, "#fff8f3")
    box(ax, 14.25, 3.8, 3.4, 0.95, "2 · Fallback heuristic", "pure-Python logistic · degraded=true", o, "#fff8f3")
    ax.text(15.95, 3.55, "3 · neither available → 503 + Retry-After", ha="center",
            fontsize=7.8, color=o, style="italic")
    arrow(ax, (3.05, 4.6), (3.55, 4.6), o)
    arrow(ax, (6.55, 4.6), (7.05, 4.6), o)
    arrow(ax, (10.25, 4.6), (10.75, 4.6), o)
    arrow(ax, (13.75, 4.95), (14.25, 5.4), o)
    arrow(ax, (13.75, 4.3), (14.25, 4.25), o, ls="--")
    arrow(ax, (15.95, 7.0), (15.95, 5.95), b, label="load", lpos=(16.35, 6.45))

    # ---------------- monitoring lane (flows right -> left, under the service)
    lane(ax, 0.2, 2.95, "monitor")
    m = "#0f9d78"
    box(ax, 14.25, 0.55, 3.4, 1.7, "/metrics endpoint", "requests · errors · degraded\nrolling p50 / p95 / p99", m)
    box(ax, 10.75, 0.55, 3.0, 1.7, "Prediction log", "features + score\n+ latency per request", m)
    box(ax, 7.05, 0.55, 3.2, 1.7, "drift.py", "PSI · KS (effect size)\nmissing-rate jumps\nvs frozen train reference", m)
    box(ax, 3.55, 0.55, 3.0, 1.7, "Alert rules", "PSI ≥ 0.10 warn\nPSI ≥ 0.25 alert\nmissing +5 pp → alert", m)
    box(ax, 0.45, 0.55, 2.6, 1.7, "Triage", "feed broken → fix\nworld changed →\nretrain", m)
    arrow(ax, (12.25, 3.75), (12.25, 2.25), m, ls="--", label="log", lpos=(12.6, 3.05))
    arrow(ax, (13.4, 3.75), (15.2, 2.25), m, ls="--")
    arrow(ax, (10.75, 1.4), (10.25, 1.4), m)
    arrow(ax, (7.05, 1.4), (6.55, 1.4), m)
    arrow(ax, (3.55, 1.4), (3.05, 1.4), m)
    # retrain loop: orthogonal path up the left margin into the offline pipeline
    xs, ys = [0.45, 0.3, 0.3], [1.4, 1.4, 7.8]
    ax.plot(xs, ys, color=b, lw=1.3, ls="--", zorder=2)
    arrow(ax, (0.3, 7.8), (0.45, 7.8), b)
    ax.text(0.12, 4.6, "retrain: re-run pipeline", rotation=90, ha="center", va="center",
            fontsize=7.8, color=b, style="italic")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "architecture.png", dpi=150, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "architecture.svg", bbox_inches="tight", facecolor="white")
    print("wrote docs/architecture.png and .svg")


if __name__ == "__main__":
    main()
