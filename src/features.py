"""Feature engineering + preprocessing transformers.

All transformers follow the scikit-learn fit/transform contract, so they are
fitted ONLY on the training partition (inside a Pipeline) and simply applied
to validation, test and live inference data -> no leakage by construction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import AMOUNT_COL, PCA_COLS, RAW_FEATURES, TIME_COL

SECONDS_PER_DAY = 86_400

ENGINEERED_FEATURES = ["hour_sin", "hour_cos", "log_amount", *PCA_COLS]
_I_TIME = RAW_FEATURES.index(TIME_COL)
_I_AMOUNT = RAW_FEATURES.index(AMOUNT_COL)
_I_PCA = [RAW_FEATURES.index(c) for c in PCA_COLS]


class FraudFeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless feature engineering.

    * ``Time`` is a running counter (seconds since the first transaction in the
      dump). Used raw it would let the model learn *when the dataset was
      recorded* instead of *what fraud looks like*, and it never repeats in
      production. We keep only the cyclical time-of-day signal (sin/cos).
    * ``Amount`` is heavily right-skewed -> ``log1p``.
    * Missing columns are added as NaN so the downstream imputer handles them.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401 - sklearn API
        return self

    def transform(self, X) -> np.ndarray:
        # Pure numpy after one reindex: ~10x faster than column-wise pandas,
        # which matters for single-record online latency.
        df = pd.DataFrame(X).reindex(columns=RAW_FEATURES)
        try:
            arr = df.to_numpy(dtype="float64", na_value=np.nan)
        except (TypeError, ValueError):          # strings / mixed types
            arr = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")

        t = arr[:, _I_TIME]
        amount = arr[:, _I_AMOUNT]
        hour = (t % SECONDS_PER_DAY) / 3600.0
        with np.errstate(invalid="ignore"):
            amount = np.where(amount >= 0, amount, np.nan)   # negative -> missing
        out = np.empty((arr.shape[0], len(ENGINEERED_FEATURES)), dtype="float64")
        out[:, 0] = np.sin(2 * np.pi * hour / 24.0)
        out[:, 1] = np.cos(2 * np.pi * hour / 24.0)
        out[:, 2] = np.log1p(amount)
        out[:, 3:] = arr[:, _I_PCA]
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_FEATURES)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise each feature to the [lower, upper] quantiles seen in TRAIN.

    Protects the model from extreme / adversarial outliers at inference time
    (e.g. V14 = 1e6) without rejecting the request. NaNs pass through.
    """

    def __init__(self, lower: float = 0.001, upper: float = 0.999):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype="float64")
        self.lower_bounds_ = np.nanquantile(arr, self.lower, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper, axis=0)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype="float64")
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)


def build_preprocessor() -> Pipeline:
    """Feature building -> outlier clipping -> median imputation -> scaling."""
    return Pipeline(
        steps=[
            ("features", FraudFeatureBuilder()),
            ("clip", QuantileClipper()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
