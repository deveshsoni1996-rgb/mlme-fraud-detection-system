import json

import numpy as np
import pandas as pd
import pytest

from src.config import ID_COL, RAW_FEATURES, TARGET, TIME_COL
from src.data_pipeline import Splits, clean, leakage_audit, temporal_split
from src.features import build_preprocessor


def test_split_is_chronological_and_disjoint(splits):
    assert splits.train[TIME_COL].max() <= splits.val[TIME_COL].min()
    assert splits.val[TIME_COL].max() <= splits.test[TIME_COL].min()
    ids = [set(s[ID_COL]) for s in (splits.train, splits.val, splits.test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_split_proportions(splits):
    n = sum(len(s) for s in (splits.train, splits.val, splits.test))
    assert abs(len(splits.train) / n - 0.70) < 0.01
    assert abs(len(splits.val) / n - 0.15) < 0.01


def test_audit_report_written(workdir):
    audit = json.loads((workdir["reports"] / "leakage_audit.json").read_text())
    assert audit["checks"]["chronological_order_respected"] is True
    assert audit["checks"]["transaction_id_overlap"] == 0


def test_audit_fails_on_shuffled_split(splits):
    bad = Splits(train=splits.test, val=splits.val, test=splits.train)  # future in train
    with pytest.raises(AssertionError):
        leakage_audit(bad, {})


def test_clean_removes_exact_duplicates():
    row = {c: 1.0 for c in RAW_FEATURES} | {TARGET: 0}
    df = pd.DataFrame([row, row, row | {TIME_COL: 5.0}])
    out, stats = clean(df)
    assert stats["exact_duplicates_removed"] == 1 and len(out) == 2


def test_preprocessor_statistics_come_from_train_only(splits):
    """Scaler mean must equal the TRAIN feature mean, not train+test."""
    pre = build_preprocessor().fit(splits.train[RAW_FEATURES])
    feats = pre.named_steps["features"].transform(splits.train[RAW_FEATURES])
    clipped = pre.named_steps["clip"].transform(feats)
    imputed = pre.named_steps["impute"].transform(clipped)
    np.testing.assert_allclose(pre.named_steps["scale"].mean_, imputed.mean(axis=0), rtol=1e-9)


def test_temporal_split_handles_unsorted_input(splits):
    df = pd.concat([splits.test, splits.train, splits.val]).sample(frac=1, random_state=0)
    s = temporal_split(df)
    assert s.train[TIME_COL].max() <= s.test[TIME_COL].min()
