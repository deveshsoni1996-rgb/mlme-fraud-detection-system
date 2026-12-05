"""Shared fixtures: build a tiny end-to-end system on synthetic data once per
test session, so tests never depend on the Kaggle file or pre-built artifacts."""
from __future__ import annotations

import pytest

from src import data_pipeline, train
from src.synthetic import make_synthetic


@pytest.fixture(scope="session")
def workdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("system")
    raw = root / "creditcard.csv"
    make_synthetic(n_rows=30_000, fraud_rate=0.004, seed=1).to_csv(raw, index=False)
    data_dir, art_dir, rep_dir = root / "processed", root / "artifacts", root / "reports"
    data_pipeline.run(raw, data_dir, rep_dir)
    train.run(data_dir, art_dir, rep_dir, fast=True)
    return {"root": root, "raw": raw, "data": data_dir,
            "artifacts": art_dir, "reports": rep_dir}


@pytest.fixture(scope="session")
def splits(workdir):
    return data_pipeline.load_splits(workdir["data"])


@pytest.fixture()
def client(workdir, monkeypatch):
    from fastapi.testclient import TestClient

    from src.serving.app import app

    monkeypatch.setenv("MODEL_DIR", str(workdir["artifacts"]))
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def valid_payload():
    from src.config import PCA_COLS
    return {"transaction_id": "t1", "Time": 1000.0, "Amount": 25.5,
            **{c: 0.1 for c in PCA_COLS}}
