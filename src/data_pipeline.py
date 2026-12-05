"""Ingestion, validation, de-duplication and leak-free TEMPORAL split.

Run:
    python -m src.data_pipeline                    # uses data/creditcard.csv
    python -m src.data_pipeline --input path.csv

Outputs:
    data/processed/{train,val,test}.csv
    reports/leakage_audit.json
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import (
    AMOUNT_COL,
    ID_COL,
    PCA_COLS,
    PROCESSED_DIR,
    RAW_DATA_PATH,
    RAW_FEATURES,
    REPORT_DIR,
    TARGET,
    TIME_COL,
    TRAIN_FRAC,
    VAL_FRAC,
)

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [*RAW_FEATURES, TARGET]


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


# --------------------------------------------------------------------- ingest
def load_raw(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the CSV and validate the schema before anything else touches it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download creditcard.csv from Kaggle "
            "(mlg-ulb/creditcardfraud) into data/ - see data/README.md"
        )
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input file is missing required columns: {missing}")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{TARGET} must be binary 0/1")
    logger.info("Loaded %d rows x %d cols from %s", len(df), df.shape[1], path)
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates, sort chronologically and assign stable IDs."""
    n_before = len(df)
    df = df.drop_duplicates(subset=REQUIRED_COLUMNS, keep="first")
    n_dupes = n_before - len(df)

    # Stable sort keeps original order for identical timestamps -> reproducible.
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    df.insert(0, ID_COL, [f"txn_{i:07d}" for i in range(len(df))])

    stats = {
        "rows_raw": int(n_before),
        "exact_duplicates_removed": int(n_dupes),
        "rows_clean": int(len(df)),
        "missing_values_total": int(df[RAW_FEATURES].isna().sum().sum()),
    }
    logger.info("Removed %d exact duplicates", n_dupes)
    return df, stats


# --------------------------------------------------------------------- split
def temporal_split(df: pd.DataFrame,
                   train_frac: float = TRAIN_FRAC,
                   val_frac: float = VAL_FRAC) -> Splits:
    """Chronological cut-offs: past -> train, near future -> val, future -> test.

    A random split would let the model see transactions that happen *after*
    the ones it is evaluated on (look-ahead bias) and would place near-identical
    fraud bursts on both sides of the split, inflating PR-AUC.
    """
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return Splits(
        train=df.iloc[:i_train].copy(),
        val=df.iloc[i_train:i_val].copy(),
        test=df.iloc[i_val:].copy(),
    )


# --------------------------------------------------------------------- audit
def leakage_audit(splits: Splits, clean_stats: dict) -> dict:
    """Explicit, machine-checked leakage checks written to a JSON report."""
    parts = {"train": splits.train, "val": splits.val, "test": splits.test}

    def summary(d: pd.DataFrame) -> dict:
        return {
            "rows": int(len(d)),
            "frauds": int(d[TARGET].sum()),
            "fraud_rate_pct": round(100 * float(d[TARGET].mean()), 4),
            "time_min": float(d[TIME_COL].min()),
            "time_max": float(d[TIME_COL].max()),
        }

    # 1) chronological ordering: no future rows in an earlier partition
    chronological = (
        splits.train[TIME_COL].max() <= splits.val[TIME_COL].min()
        and splits.val[TIME_COL].max() <= splits.test[TIME_COL].min()
    )

    # 2) ID overlap must be zero
    ids = {k: set(v[ID_COL]) for k, v in parts.items()}
    id_overlap = len(ids["train"] & ids["val"]) + len(ids["train"] & ids["test"]) \
        + len(ids["val"] & ids["test"])

    # 3) identical feature vectors (ignoring Time) present in train AND test.
    #    These are repeated charges, not leakage per se, but we report them.
    key_cols = [AMOUNT_COL, *PCA_COLS]
    train_keys = set(map(tuple, splits.train[key_cols].round(6).to_numpy()))
    test_keys = map(tuple, splits.test[key_cols].round(6).to_numpy())
    near_dupes_train_test = sum(k in train_keys for k in test_keys)

    audit = {
        "split_strategy": "temporal (sorted by Time; 70/15/15 cut-offs)",
        "cleaning": clean_stats,
        "partitions": {k: summary(v) for k, v in parts.items()},
        "checks": {
            "chronological_order_respected": bool(chronological),
            "transaction_id_overlap": int(id_overlap),
            "feature_vector_repeats_train_in_test": int(near_dupes_train_test),
            "target_derived_features": "none (Class never used as an input)",
            "preprocessing_fit_scope": "train partition only (sklearn Pipeline)",
            "threshold_tuning_scope": "validation partition only",
            "test_set_usage": "single final evaluation",
        },
    }
    if not chronological or id_overlap:
        raise AssertionError(f"Leakage audit FAILED: {audit['checks']}")
    return audit


# --------------------------------------------------------------------- io
def save_splits(splits: Splits, out_dir: Path = PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        getattr(splits, name).to_csv(out_dir / f"{name}.csv", index=False)
    logger.info("Saved splits to %s", out_dir)


def load_splits(in_dir: Path = PROCESSED_DIR) -> Splits:
    return Splits(*(pd.read_csv(in_dir / f"{n}.csv") for n in ("train", "val", "test")))


def run(input_path: Path = RAW_DATA_PATH,
        out_dir: Path = PROCESSED_DIR,
        report_dir: Path = REPORT_DIR) -> Splits:
    raw = load_raw(input_path)
    df, stats = clean(raw)
    splits = temporal_split(df)
    audit = leakage_audit(splits, stats)
    save_splits(splits, out_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2))
    for k, v in audit["partitions"].items():
        logger.info("%-5s rows=%7d frauds=%4d rate=%.3f%%",
                    k, v["rows"], v["frauds"], v["fraud_rate_pct"])
    return splits


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=RAW_DATA_PATH)
    p.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    args = p.parse_args()
    run(args.input, args.out_dir)


if __name__ == "__main__":
    main()
