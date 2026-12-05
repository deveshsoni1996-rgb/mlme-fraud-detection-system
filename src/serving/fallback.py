"""Heuristic fallback scorer - used when the primary model cannot score.

A tiny logistic regression on the 5 strongest components + log(Amount),
exported as plain JSON (coefficients, medians, means, stds). Scoring it needs
only the Python standard library, so it keeps working even if the LightGBM
artifact is corrupt, a library upgrade breaks unpickling, or the model hangs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

FALLBACK_FEATURES = ["V14", "V12", "V10", "V17", "V4"]


def _design(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FALLBACK_FEATURES].astype(float).copy()
    X["log_amount"] = np.log1p(df["Amount"].astype(float).clip(lower=0))
    return X


def fit_fallback(train_df: pd.DataFrame, y: np.ndarray) -> dict:
    """Fit on TRAIN only and return a JSON-serialisable spec."""
    X = _design(train_df)
    medians = X.median()
    X = X.fillna(medians)
    means, stds = X.mean(), X.std(ddof=0).replace(0, 1.0)
    Z = (X - means) / stds
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.1)
    clf.fit(Z, y)
    return {
        "features": list(X.columns),
        "medians": medians.round(8).to_dict(),
        "means": means.round(8).to_dict(),
        "stds": stds.round(8).to_dict(),
        "coef": dict(zip(X.columns, clf.coef_[0].round(8).tolist())),
        "intercept": float(clf.intercept_[0]),
        "threshold": 0.5,      # overwritten after tuning on validation
    }


class FallbackScorer:
    """Pure-Python scorer: no numpy/sklearn/lightgbm needed at inference."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.threshold = float(spec["threshold"])

    @classmethod
    def load(cls, path: Path | str) -> "FallbackScorer":
        return cls(json.loads(Path(path).read_text()))

    def score_one(self, rec: dict) -> float:
        s = self.spec
        z = s["intercept"]
        for f in s["features"]:
            if f == "log_amount":
                a = rec.get("Amount")
                v = math.log1p(max(float(a), 0.0)) if a is not None else None
            else:
                v = rec.get(f)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                v = s["medians"][f]
            z += s["coef"][f] * (float(v) - s["means"][f]) / s["stds"][f]
        z = max(min(z, 50.0), -50.0)
        return 1.0 / (1.0 + math.exp(-z))

    def predict_proba(self, records: list[dict]) -> list[float]:
        return [self.score_one(r) for r in records]
