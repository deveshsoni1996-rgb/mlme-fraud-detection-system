"""Central configuration: paths, feature lists, split ratios and business costs.

Everything that another module needs to agree on lives here, so training,
serving and monitoring can never silently disagree about feature order.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "creditcard.csv"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

# ---------------------------------------------------------------- schema
TARGET = "Class"                       # 1 = fraud, 0 = legitimate
ID_COL = "transaction_id"              # created during ingestion
TIME_COL = "Time"                      # seconds since first transaction
AMOUNT_COL = "Amount"
PCA_COLS = [f"V{i}" for i in range(1, 29)]

# Raw columns the model receives (training and inference use the SAME list).
RAW_FEATURES = [TIME_COL, AMOUNT_COL, *PCA_COLS]

# ---------------------------------------------------------------- split
# Strict chronological split: oldest 70 % train, next 15 % val, newest 15 % test.
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

RANDOM_STATE = 42

# ---------------------------------------------------------------- business costs
# A missed fraud (FN) costs the transaction amount (charge-back).
# A false alarm (FP) costs a fixed manual-review / customer-friction cost.
FP_REVIEW_COST = 5.0
# Floor so that very small frauds still carry some cost (fees, admin).
FN_MIN_COST = 10.0

# Operating constraint used for the "Recall @ Precision" metric.
TARGET_PRECISION = 0.90

# ---------------------------------------------------------------- monitoring
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_PVALUE_ALERT = 0.01

MODEL_NAME = "fraud-lgbm"
