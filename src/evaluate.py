"""Final, ONE-TIME evaluation on the held-out TEST period + report figures.

Run (after src.train):
    python -m src.evaluate
    python -m src.evaluate --skip-leakage-demo

Outputs:
    reports/test_metrics.json, reports/test_metrics.md
    reports/leakage_demo.json      (temporal vs random split comparison)
    reports/figures/*.png          (PR curves, confusion matrix, cost curve, ...)
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split

from src.config import (
    AMOUNT_COL,
    ARTIFACT_DIR,
    FIGURE_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_FEATURES,
    REPORT_DIR,
    TARGET,
)
from src.data_pipeline import load_splits
from src.features import ENGINEERED_FEATURES
from src.metrics import bootstrap_pr_auc, business_cost, classification_report_dict
from src.plotting import COLORS, INK, INK_2, LABELS, plt, save, style_axes
from src.serving.fallback import FallbackScorer

logger = logging.getLogger(__name__)

ORDER = ["baseline_dummy", "baseline_logreg", "fallback_heuristic", "lgbm"]


def _baseline_thresholds(report_dir: Path) -> dict:
    sel = json.loads((report_dir / "model_selection.json").read_text())
    return {b["model"]: b["threshold"] for b in sel["baselines"]}


def score_all(test: pd.DataFrame, artifact_dir: Path, report_dir: Path):
    meta = json.loads((artifact_dir / "metadata.json").read_text())
    thr = _baseline_thresholds(report_dir)
    X = test[RAW_FEATURES]
    fb = FallbackScorer.load(artifact_dir / "fallback.json")
    scores = {
        "baseline_dummy": joblib.load(artifact_dir / "baseline_dummy.joblib").predict_proba(X)[:, 1],
        "baseline_logreg": joblib.load(artifact_dir / "baseline_logreg.joblib").predict_proba(X)[:, 1],
        "fallback_heuristic": np.array(fb.predict_proba(X.to_dict(orient="records"))),
        "lgbm": joblib.load(artifact_dir / "model.joblib").predict_proba(X)[:, 1],
    }
    thresholds = {
        "baseline_dummy": thr["baseline_dummy"],
        "baseline_logreg": thr["baseline_logreg"],
        "fallback_heuristic": fb.threshold,
        "lgbm": meta["decision_threshold"],
    }
    return scores, thresholds, meta


# ------------------------------------------------------------------ figures
def plot_pr_curves(y, scores, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name in ORDER:
        if name == "baseline_dummy":
            ax.axhline(y.mean(), color=COLORS[name], ls="--", lw=1.5,
                       label=f"{LABELS[name]} (AP={y.mean():.3f})")
            continue
        p, r, _ = precision_recall_curve(y, scores[name])
        ap = average_precision_score(y, scores[name])
        ax.plot(r, p, color=COLORS[name], lw=2, label=f"{LABELS[name]} (AP={ap:.3f})")
    ax.set_xlabel("Recall (share of fraud caught)", color=INK_2)
    ax.set_ylabel("Precision (share of alerts that are fraud)", color=INK_2)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    style_axes(ax, "Precision-recall on the test period")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    save(fig, path)


def plot_confusion(rep, path):
    m = np.array([[rep["tn"], rep["fp"]], [rep["fn"], rep["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(np.log1p(m), cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=12,
                color="white" if np.log1p(v) > np.log1p(m).max() * 0.6 else INK)
    ax.set_xticks([0, 1], ["Pred legit", "Pred fraud"])
    ax.set_yticks([0, 1], ["Actual legit", "Actual fraud"])
    ax.set_title(f"LightGBM @ threshold {rep['threshold']:.3f}", loc="left",
                 color=INK, fontsize=11)
    save(fig, path)


def plot_cost_curve(y, s, amounts, chosen, path):
    grid = np.linspace(0.01, 0.99, 99)
    costs = [business_cost(y, s >= t, amounts) for t in grid]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(grid, costs, color=COLORS["lgbm"], lw=2)
    ax.axvline(chosen, color=INK_2, ls="--", lw=1)
    ax.annotate(f"chosen on validation: {chosen:.3f}", (chosen, max(costs)),
                xytext=(6, -12), textcoords="offset points", fontsize=8.5, color=INK_2)
    ax.set_xlabel("Decision threshold", color=INK_2)
    ax.set_ylabel("Expected cost (test period)", color=INK_2)
    style_axes(ax, "Business cost vs threshold (LightGBM)")
    save(fig, path)


def plot_score_hist(y, s, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bins = np.linspace(0, 1, 41)
    ax.hist(s[y == 0], bins=bins, color="#8a8a8a", alpha=0.8, label="legitimate", log=True)
    ax.hist(s[y == 1], bins=bins, color=COLORS["lgbm"], alpha=0.9, label="fraud", log=True)
    ax.set_xlabel("Predicted fraud probability", color=INK_2)
    ax.set_ylabel("Transactions (log scale)", color=INK_2)
    style_axes(ax, "Score separation on the test period")
    ax.legend(frameon=False, fontsize=9)
    save(fig, path)


def plot_importance(model, path, top: int = 15):
    clf = model.named_steps["clf"]
    imp = clf.booster_.feature_importance(importance_type="gain")
    s = pd.Series(imp, index=ENGINEERED_FEATURES).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.barh(s.index, s.values / s.values.sum(), color=COLORS["lgbm"], height=0.7)
    ax.set_xlabel("Share of total split gain", color=INK_2)
    style_axes(ax, "LightGBM feature importance (gain)")
    ax.grid(axis="y", visible=False)
    save(fig, path)


# ------------------------------------------------------------------ leakage demo
def leakage_demo(splits, params: dict, temporal_test_ap: float) -> dict:
    """Same model, same params - only the split differs. The gap shows how much
    a naive shuffled split would overstate performance."""
    from src.train import make_lgbm

    full = pd.concat([splits.train, splits.val, splits.test], ignore_index=True)
    tr, te = train_test_split(full, test_size=len(splits.test) / len(full),
                              stratify=full[TARGET], random_state=RANDOM_STATE)
    m = make_lgbm(params).fit(tr[RAW_FEATURES], tr[TARGET])
    ap_random = float(average_precision_score(te[TARGET],
                                              m.predict_proba(te[RAW_FEATURES])[:, 1]))
    return {
        "temporal_split_test_pr_auc": round(temporal_test_ap, 4),
        "random_stratified_split_test_pr_auc": round(ap_random, 4),
        "optimism_gap": round(ap_random - temporal_test_ap, 4),
        "note": "random split mixes future transactions into training (look-ahead).",
    }


# ------------------------------------------------------------------ main
def run(data_dir: Path = PROCESSED_DIR, artifact_dir: Path = ARTIFACT_DIR,
        report_dir: Path = REPORT_DIR, leakage: bool = True) -> dict:
    splits = load_splits(data_dir)
    test = splits.test
    y = test[TARGET].to_numpy()
    amounts = test[AMOUNT_COL].to_numpy()
    scores, thresholds, meta = score_all(test, artifact_dir, report_dir)

    results = {}
    for name in ORDER:
        rep = classification_report_dict(y, scores[name], thresholds[name], amounts)
        if name != "baseline_dummy":
            lo, hi = bootstrap_pr_auc(y, scores[name])
            rep["pr_auc_ci95"] = [round(lo, 4), round(hi, 4)]
        results[name] = rep
    # ablation: same LightGBM, naive 0.5 threshold instead of cost-tuned
    results["lgbm_at_0.5"] = classification_report_dict(y, scores["lgbm"], 0.5, amounts)

    out = {"test_rows": int(len(y)), "test_frauds": int(y.sum()),
           "model_version": meta["model_version"], "results": results}

    if leakage:
        out["leakage_demo"] = leakage_demo(splits, meta["params"], results["lgbm"]["pr_auc"])
        (report_dir / "leakage_demo.json").write_text(json.dumps(out["leakage_demo"], indent=2))
        logger.info("Leakage demo: %s", out["leakage_demo"])

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "test_metrics.json").write_text(json.dumps(out, indent=2))
    (report_dir / "test_metrics.md").write_text(to_markdown(results))

    plot_pr_curves(y, scores, FIGURE_DIR / "pr_curves.png")
    plot_confusion(results["lgbm"], FIGURE_DIR / "confusion_matrix.png")
    plot_cost_curve(y, scores["lgbm"], amounts, thresholds["lgbm"], FIGURE_DIR / "cost_curve.png")
    plot_score_hist(y, scores["lgbm"], FIGURE_DIR / "score_distribution.png")
    plot_importance(joblib.load(artifact_dir / "model.joblib"), FIGURE_DIR / "feature_importance.png")

    logger.info("\n%s", to_markdown(results))
    return out


def to_markdown(results: dict) -> str:
    cols = ["pr_auc", "roc_auc", "recall_at_p90", "precision", "recall", "f1",
            "f1_macro", "accuracy", "tp", "fp", "fn", "business_cost"]
    lines = ["| model | " + " | ".join(cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for name, r in results.items():
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append("-" if v is None else (f"{v:,.0f}" if c == "business_cost"
                                                else f"{v:.4f}" if isinstance(v, float) else str(v)))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    no_model = next(iter(results.values()))["cost_no_model"]
    lines.append(f"\nCost with no fraud model at all: {no_model:,.0f}")
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=PROCESSED_DIR)
    p.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    p.add_argument("--skip-leakage-demo", action="store_true")
    a = p.parse_args()
    run(a.data_dir, a.artifact_dir, leakage=not a.skip_leakage_demo)


if __name__ == "__main__":
    main()
