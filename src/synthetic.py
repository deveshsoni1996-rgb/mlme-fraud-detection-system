"""Synthetic stand-in data with the SAME schema as Kaggle's creditcard.csv.

Used ONLY for unit tests / CI and smoke runs when the real file is absent.
All reported results in the report come from the real dataset.

    python -m src.synthetic --rows 50000 --out data/synthetic_creditcard.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PCA_COLS

# Components that carry most of the fraud signal in the real data.
_SIGNAL = {"V14": -6.0, "V12": -5.0, "V10": -4.5, "V17": -5.5, "V4": 3.5, "V11": 3.0}


def make_synthetic(n_rows: int = 50_000, fraud_rate: float = 0.002,
                   seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n_rows) < fraud_rate).astype(int)
    time = np.sort(rng.uniform(0, 172_792, n_rows)).round()
    data = {"Time": time}
    for col in PCA_COLS:
        v = rng.normal(0, 1, n_rows)
        if col in _SIGNAL:
            # only ~70 % of frauds are "obvious" -> realistic overlap
            obvious = (y == 1) & (rng.random(n_rows) < 0.7)
            v = v + obvious * _SIGNAL[col] * rng.uniform(0.5, 1.2, n_rows)
        data[col] = v
    amount = rng.lognormal(3.0, 1.4, n_rows)
    amount[y == 1] = rng.lognormal(3.5, 1.8, int(y.sum()))
    data["Amount"] = amount.round(2)
    data["Class"] = y
    return pd.DataFrame(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=50_000)
    p.add_argument("--out", type=Path, default=Path("data/synthetic_creditcard.csv"))
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic(a.rows).to_csv(a.out, index=False)
    print(f"wrote {a.out}")
