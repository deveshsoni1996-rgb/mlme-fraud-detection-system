"""Batch scoring CLI - vectorised inference over an unseen CSV file.

    python -m src.serving.predict_batch --input data/processed/test.csv \
        --output outputs/scores.csv

* Validates the file schema before scoring (missing Time/Amount -> exit 2).
* Row-level validation: rows with invalid Time/Amount are written with
  status="rejected" instead of failing the whole job.
* Scores in chunks (bounded memory), logs progress and throughput.
* Output: transaction_id, fraud_probability, is_fraud, status, degraded, model_version
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AMOUNT_COL, ARTIFACT_DIR, ID_COL, PCA_COLS, RAW_FEATURES, TIME_COL
from src.serving.model_service import FraudService

logger = logging.getLogger("fraud.batch")


def validate_rows(df: pd.DataFrame) -> pd.Series:
    """True where the row is scorable."""
    t = pd.to_numeric(df[TIME_COL], errors="coerce")
    a = pd.to_numeric(df[AMOUNT_COL], errors="coerce")
    return t.notna() & (t >= 0) & a.notna() & (a >= 0) & np.isfinite(a)


def score_file(input_path: Path, output_path: Path, artifact_dir: Path = ARTIFACT_DIR,
               chunk_size: int = 50_000, service: FraudService | None = None) -> dict:
    service = service or FraudService(artifact_dir)
    header = pd.read_csv(input_path, nrows=0).columns
    missing_required = [c for c in (TIME_COL, AMOUNT_COL) if c not in header]
    if missing_required:
        raise ValueError(f"input is missing required columns {missing_required}")
    missing_optional = [c for c in PCA_COLS if c not in header]
    if missing_optional:
        logger.warning("Columns %s missing - will be imputed with train medians",
                       missing_optional)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_total = n_rejected = n_degraded = n_flagged = 0
    first = True
    for chunk in pd.read_csv(input_path, chunksize=chunk_size):
        if ID_COL not in chunk:
            chunk[ID_COL] = [f"row_{n_total + i}" for i in range(len(chunk))]
        X = chunk.reindex(columns=RAW_FEATURES).apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)
        ok = validate_rows(chunk).to_numpy()

        out = pd.DataFrame({ID_COL: chunk[ID_COL].astype(str).to_numpy(),
                            "fraud_probability": np.nan, "is_fraud": pd.NA,
                            "status": np.where(ok, "scored", "rejected"),
                            "degraded": False,
                            "model_version": service.model_version})
        if ok.any():
            proba, thr, degraded = service.score_frame(X[ok])
            out.loc[ok, "fraud_probability"] = np.round(proba, 6)
            out.loc[ok, "is_fraud"] = proba >= thr
            out.loc[ok, "degraded"] = degraded
            n_degraded += int(ok.sum()) if degraded else 0
            n_flagged += int((proba >= thr).sum())
        out.to_csv(output_path, mode="w" if first else "a", header=first, index=False)
        first = False
        n_total += len(chunk)
        n_rejected += int((~ok).sum())
        logger.info("scored %d rows so far", n_total)

    elapsed = time.perf_counter() - t0
    summary = {"rows": n_total, "rejected": n_rejected, "degraded": n_degraded,
               "flagged_fraud": n_flagged, "seconds": round(elapsed, 3),
               "records_per_sec": round(n_total / elapsed, 1) if elapsed else None,
               "output": str(output_path)}
    logger.info("Batch done: %s", summary)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    p.add_argument("--chunk-size", type=int, default=50_000)
    a = p.parse_args()
    try:
        score_file(a.input, a.output, a.artifact_dir, a.chunk_size)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Batch job failed: %s", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
