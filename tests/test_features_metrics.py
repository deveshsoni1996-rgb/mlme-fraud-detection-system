import numpy as np
import pandas as pd

from src.config import PCA_COLS, RAW_FEATURES
from src.features import ENGINEERED_FEATURES, FraudFeatureBuilder, QuantileClipper
from src.metrics import business_cost, recall_at_precision, tune_threshold


def test_feature_builder_shape_and_cyclical_hour():
    df = pd.DataFrame([{"Time": 0.0, "Amount": 0.0, **{c: 0.0 for c in PCA_COLS}},
                       {"Time": 86_400.0, "Amount": 0.0, **{c: 0.0 for c in PCA_COLS}}])
    out = FraudFeatureBuilder().transform(df)
    assert out.shape == (2, len(ENGINEERED_FEATURES))
    np.testing.assert_allclose(out[0, :2], out[1, :2], atol=1e-9)  # same hour next day


def test_feature_builder_tolerates_missing_columns_strings_and_negatives():
    df = pd.DataFrame([{"Time": "100", "Amount": -3.0, "V1": "abc"}])
    out = FraudFeatureBuilder().transform(df)
    assert np.isnan(out[0, ENGINEERED_FEATURES.index("log_amount")])  # negative -> NaN
    assert np.isnan(out[0, ENGINEERED_FEATURES.index("V1")])          # junk -> NaN
    assert np.isnan(out[0, ENGINEERED_FEATURES.index("V28")])         # absent -> NaN
    assert np.isfinite(out[0, 0])                                     # "100" coerced


def test_clipper_uses_train_bounds():
    train = np.arange(1000, dtype=float).reshape(-1, 1)
    c = QuantileClipper(0.01, 0.99).fit(train)
    assert c.transform(np.array([[1e9]]))[0, 0] <= train.max()
    assert np.isnan(c.transform(np.array([[np.nan]]))[0, 0])


def test_business_cost():
    y = np.array([1, 1, 0, 0])
    pred = np.array([1, 0, 1, 0])
    amt = np.array([100.0, 200.0, 50.0, 1.0])
    # FN on 200 + 2 alerts x 5
    assert business_cost(y, pred, amt) == 200 + 2 * 5


def test_recall_at_precision_perfect_model():
    y = np.array([0, 0, 1, 1])
    assert recall_at_precision(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_tune_threshold_beats_no_model():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.01).astype(int)
    s = np.clip(y * 0.7 + rng.random(5000) * 0.4, 0, 1)
    res = tune_threshold(y, s, np.full(5000, 100.0))
    assert res["cost_at_threshold"] < res["cost_no_model"]
    assert 0 < res["threshold"] < 1


def test_raw_feature_order_is_stable():
    assert RAW_FEATURES[:2] == ["Time", "Amount"] and RAW_FEATURES[2:] == PCA_COLS
