"""Train baselines + LightGBM, tune the decision threshold on VALIDATION,
and export production artifacts.

Run:
    python -m src.train            # full search
    python -m src.train --fast     # 2 candidates (CI / smoke test)

Artifacts written to artifacts/:
    model.joblib              preprocessing + LightGBM in ONE sklearn Pipeline
    baseline_logreg.joblib    class-weighted logistic regression baseline
    baseline_dummy.joblib     prior (majority-class) baseline
    fallback.json             pure-Python heuristic scorer spec
    metadata.json             version, threshold, features, lineage, val metrics
    reference_profile.json    drift-monitoring reference distributions
    reference_sample.csv      raw sample for KS tests
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import (
    AMOUNT_COL,
    ARTIFACT_DIR,
    MODEL_NAME,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_FEATURES,
    REPORT_DIR,
    TARGET,
)
from src.data_pipeline import load_splits
from src.features import ENGINEERED_FEATURES, build_preprocessor
from src.metrics import classification_report_dict, tune_threshold
from src.monitoring.drift import build_reference_profile, build_reference_sample
from src.serving.fallback import FallbackScorer, fit_fallback

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ models
def make_dummy() -> Pipeline:
    return Pipeline([("pre", build_preprocessor()),
                     ("clf", DummyClassifier(strategy="prior"))])


def make_logreg() -> Pipeline:
    return Pipeline([("pre", build_preprocessor()),
                     ("clf", LogisticRegression(class_weight="balanced", C=0.1,
                                                max_iter=2000))])


def make_lgbm(params: dict) -> Pipeline:
    clf = LGBMClassifier(
        objective="binary",
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        **params,
    )
    return Pipeline([("pre", build_preprocessor()), ("clf", clf)])


def lgbm_search_space(neg_pos_ratio: float, fast: bool) -> list[dict]:
    """Small, explicit grid. scale_pos_weight is the class-weighted loss term:
    1 = unweighted (ablation), sqrt(ratio) = moderate, ratio = fully balanced."""
    weights = {"none": 1.0, "sqrt": round(float(np.sqrt(neg_pos_ratio)), 2),
               "balanced": round(float(neg_pos_ratio), 2)}
    if fast:
        return [
            {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 15,
             "min_child_samples": 50, "scale_pos_weight": weights["sqrt"]},
            {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 15,
             "min_child_samples": 50, "scale_pos_weight": weights["none"]},
        ]
    grid = itertools.product(
        [300, 600],            # n_estimators
        [15, 31],              # num_leaves
        [50, 200],             # min_child_samples (regularises rare-class splits)
        weights.values(),      # scale_pos_weight
    )
    return [{"n_estimators": n, "learning_rate": 0.03, "num_leaves": nl,
             "min_child_samples": mc, "scale_pos_weight": w}
            for n, nl, mc, w in grid]


# ------------------------------------------------------------------ helpers
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _fit_and_score(name: str, model: Pipeline, X_tr, y_tr, X_va, y_va, amt_va) -> dict:
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    scores = model.predict_proba(X_va)[:, 1]
    tuned = tune_threshold(y_va, scores, amt_va)
    rep = classification_report_dict(y_va, scores, tuned["threshold"], amt_va)
    rep.update({"model": name, "fit_seconds": round(fit_s, 2)})
    return {"model": model, "scores": scores, "report": rep}


# ------------------------------------------------------------------ main
def run(data_dir: Path = PROCESSED_DIR, artifact_dir: Path = ARTIFACT_DIR,
        report_dir: Path = REPORT_DIR, fast: bool = False) -> dict:
    splits = load_splits(data_dir)
    X_tr, y_tr = splits.train[RAW_FEATURES], splits.train[TARGET].to_numpy()
    X_va, y_va = splits.val[RAW_FEATURES], splits.val[TARGET].to_numpy()
    amt_va = splits.val[AMOUNT_COL].to_numpy()

    ratio = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    logger.info("Train rows=%d frauds=%d neg:pos=%.0f:1", len(y_tr), y_tr.sum(), ratio)

    # 1) baselines
    results = {
        "baseline_dummy": _fit_and_score("baseline_dummy", make_dummy(),
                                         X_tr, y_tr, X_va, y_va, amt_va),
        "baseline_logreg": _fit_and_score("baseline_logreg", make_logreg(),
                                          X_tr, y_tr, X_va, y_va, amt_va),
    }
    for k in results:
        r = results[k]["report"]
        logger.info("%-16s val PR-AUC=%s F1=%.3f", k, r["pr_auc"], r["f1"])

    # 2) LightGBM search - selection criterion = validation PR-AUC
    candidates = []
    for i, params in enumerate(lgbm_search_space(ratio, fast)):
        res = _fit_and_score(f"lgbm_{i}", make_lgbm(params), X_tr, y_tr, X_va, y_va, amt_va)
        res["report"]["params"] = params
        candidates.append(res)
        logger.info("lgbm_%02d %s val PR-AUC=%.4f", i, params, res["report"]["pr_auc"])
    best = max(candidates, key=lambda r: r["report"]["pr_auc"])
    results["lgbm"] = best
    logger.info("Selected %s (val PR-AUC=%.4f, threshold=%.4f)",
                best["report"]["model"], best["report"]["pr_auc"], best["report"]["threshold"])

    # 3) fallback heuristic (fit on train, threshold tuned on val)
    fb_spec = fit_fallback(splits.train, y_tr)
    fb_scores = np.array(FallbackScorer(fb_spec).predict_proba(
        splits.val[RAW_FEATURES].to_dict(orient="records")))
    fb_spec["threshold"] = tune_threshold(y_va, fb_scores, amt_va)["threshold"]
    fb_report = classification_report_dict(y_va, fb_scores, fb_spec["threshold"], amt_va)
    fb_report["model"] = "fallback_heuristic"

    # 4) export artifacts
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], artifact_dir / "model.joblib")
    joblib.dump(results["baseline_logreg"]["model"], artifact_dir / "baseline_logreg.joblib")
    joblib.dump(results["baseline_dummy"]["model"], artifact_dir / "baseline_dummy.joblib")
    (artifact_dir / "fallback.json").write_text(json.dumps(fb_spec, indent=2))

    profile = build_reference_profile(splits.train, best["scores"])
    profile["note"] = "feature reference = train; score reference = validation scores"
    (artifact_dir / "reference_profile.json").write_text(json.dumps(profile, indent=2))
    build_reference_sample(splits.train, best["scores"]).to_csv(
        artifact_dir / "reference_sample.csv", index=False)

    version = f"{MODEL_NAME}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
    train_csv = data_dir / "train.csv"
    metadata = {
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "LightGBM (sklearn Pipeline with fitted preprocessor)",
        "params": best["report"]["params"],
        "decision_threshold": best["report"]["threshold"],
        "threshold_policy": "minimise expected business cost on validation",
        "raw_features": RAW_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "train_rows": int(len(y_tr)), "train_frauds": int(y_tr.sum()),
        "train_data_sha256_16": _sha256(train_csv) if train_csv.exists() else None,
        "validation_metrics": {k: v for k, v in best["report"].items() if k != "params"},
        "fallback_threshold": fb_spec["threshold"],
        "library_versions": _lib_versions(),
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    selection = {
        "selection_metric": "validation PR-AUC",
        "baselines": [results[k]["report"] for k in ("baseline_dummy", "baseline_logreg")],
        "lgbm_candidates": [c["report"] for c in candidates],
        "fallback_heuristic": fb_report,
        "selected": best["report"]["model"],
    }
    (report_dir / "model_selection.json").write_text(json.dumps(selection, indent=2))
    logger.info("Artifacts written to %s (version %s)", artifact_dir, version)
    return metadata


def _lib_versions() -> dict:
    import lightgbm
    import sklearn
    return {"lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=PROCESSED_DIR)
    p.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    p.add_argument("--fast", action="store_true", help="2-candidate search for smoke tests")
    a = p.parse_args()
    run(a.data_dir, a.artifact_dir, fast=a.fast)


if __name__ == "__main__":
    main()
