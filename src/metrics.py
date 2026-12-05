"""Metric + cost utilities shared by training, evaluation and tests.

Why these metrics (fraud rate ~0.17 %):
* Accuracy is meaningless - "always legit" scores 99.8 %.
* PR-AUC (average precision) focuses on the rare positive class and is the
  primary model-selection metric. ROC-AUC is reported for reference only:
  it is inflated by the huge number of easy true negatives.
* Recall @ Precision >= 90 % answers the operational question "how much fraud
  do we catch if analysts tolerate at most 1 false alarm per 10 alerts?".
* Expected business cost ties the threshold to money: a missed fraud costs its
  amount, every alert costs a fixed review fee.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FN_MIN_COST, FP_REVIEW_COST, TARGET_PRECISION


def recall_at_precision(y_true, scores, min_precision: float = TARGET_PRECISION) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def business_cost(y_true, y_pred, amounts,
                  fp_cost: float = FP_REVIEW_COST,
                  fn_min_cost: float = FN_MIN_COST) -> float:
    """Total cost = missed-fraud losses + review cost of every raised alert."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    amounts = np.asarray(amounts, dtype=float)
    fn_loss = np.maximum(amounts[y_true & ~y_pred], fn_min_cost).sum()
    review = fp_cost * y_pred.sum()          # TP and FP alerts are both reviewed
    return float(fn_loss + review)


def tune_threshold(y_true, scores, amounts, n_grid: int = 2000) -> dict:
    """Pick the threshold that minimises business cost (call on VALIDATION only)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    grid = np.unique(np.quantile(scores, np.linspace(0, 1, n_grid)))
    grid = np.unique(np.concatenate([grid, np.linspace(0.01, 0.99, 99)]))
    costs = np.array([business_cost(y_true, scores >= t, amounts) for t in grid])
    best = int(np.argmin(costs))
    return {
        "threshold": float(grid[best]),
        "cost_at_threshold": float(costs[best]),
        "cost_no_model": business_cost(y_true, np.zeros_like(y_true), amounts),
    }


def classification_report_dict(y_true, scores, threshold: float, amounts) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    return {
        "pr_auc": float(average_precision_score(y_true, scores)) if has_both else None,
        "roc_auc": float(roc_auc_score(y_true, scores)) if has_both else None,
        "recall_at_p90": recall_at_precision(y_true, scores) if has_both else None,
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float((y_pred == y_true).mean()),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "business_cost": business_cost(y_true, y_pred, amounts),
        "cost_no_model": business_cost(y_true, np.zeros_like(y_pred), amounts),
    }


def bootstrap_pr_auc(y_true, scores, n_boot: int = 300, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap CI for PR-AUC - with ~70 test frauds the point estimate is noisy."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y_true[idx], scores[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
