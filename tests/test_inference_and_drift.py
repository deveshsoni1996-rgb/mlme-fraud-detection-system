import json

import joblib
import numpy as np
import pandas as pd

from src.config import ID_COL, RAW_FEATURES
from src.monitoring.drift import drift_report, psi, simulate_shift
from src.serving.fallback import FallbackScorer
from src.serving.model_service import FraudService
from src.serving.predict_batch import score_file


def test_artifacts_exist(workdir):
    for f in ("model.joblib", "fallback.json", "metadata.json",
              "reference_profile.json", "reference_sample.csv"):
        assert (workdir["artifacts"] / f).exists(), f


def test_serialized_model_is_deterministic(workdir, splits):
    X = splits.test[RAW_FEATURES].head(200)
    a = joblib.load(workdir["artifacts"] / "model.joblib").predict_proba(X)[:, 1]
    b = joblib.load(workdir["artifacts"] / "model.joblib").predict_proba(X)[:, 1]
    np.testing.assert_array_equal(a, b)


def test_service_matches_raw_pipeline(workdir, splits):
    svc = FraudService(workdir["artifacts"])
    recs = splits.test[[ID_COL, *RAW_FEATURES]].head(50).to_dict(orient="records")
    via_service = np.array([p["fraud_probability"] for p in svc.score(recs)])
    direct = joblib.load(workdir["artifacts"] / "model.joblib").predict_proba(
        splits.test[RAW_FEATURES].head(50))[:, 1]
    np.testing.assert_allclose(via_service, direct, atol=1e-6)


def test_fallback_is_pure_python_and_ranks_fraud_higher(workdir, splits):
    fb = FallbackScorer.load(workdir["artifacts"] / "fallback.json")
    df = splits.test
    s = np.array(fb.predict_proba(df[RAW_FEATURES].to_dict(orient="records")))
    assert s[df["Class"] == 1].mean() > s[df["Class"] == 0].mean()
    assert 0 <= fb.score_one({"Amount": None}) <= 1        # everything missing still works


def test_batch_cli_writes_ids_and_rejects_bad_rows(workdir, splits, tmp_path):
    df = splits.test.head(100).copy()
    df.loc[df.index[0], "Amount"] = -5          # invalid
    df.loc[df.index[1], "Time"] = np.nan        # invalid
    df.loc[df.index[2], "V3"] = np.nan          # imputable -> still scored
    inp, out = tmp_path / "in.csv", tmp_path / "out.csv"
    df.to_csv(inp, index=False)
    summary = score_file(inp, out, workdir["artifacts"], chunk_size=30)
    res = pd.read_csv(out)
    assert len(res) == 100 and summary["rejected"] == 2
    assert list(res[ID_COL]) == list(df[ID_COL])
    assert res.loc[2, "status"] == "scored"
    assert res.loc[0, "status"] == "rejected" and np.isnan(res.loc[0, "fraud_probability"])


def test_psi_properties():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    assert psi(p, p) == 0.0
    assert psi(p, np.array([0.7, 0.1, 0.1, 0.1])) > 0.25


def test_drift_detects_simulated_incident(workdir, splits):
    art = workdir["artifacts"]
    profile = json.loads((art / "reference_profile.json").read_text())
    ref = pd.read_csv(art / "reference_sample.csv")
    stable = drift_report(profile, ref, splits.val, None).set_index("feature")
    shifted = drift_report(profile, ref, simulate_shift(splits.val), None).set_index("feature")
    assert stable.loc["V14", "status"] == "OK"
    assert shifted.loc["V14", "status"] == "ALERT"
    assert shifted.loc["Amount", "status"] == "ALERT"
    assert shifted.loc["V10", "status"] == "ALERT"            # missing-rate spike


def test_prediction_log_feeds_drift_job(workdir, splits, tmp_path, monkeypatch):
    """Requests logged by the service can be read straight back by the drift job."""
    from src.monitoring.drift import run as run_drift

    log = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    svc = FraudService(workdir["artifacts"])
    recs = splits.test[[ID_COL, *RAW_FEATURES]].head(300).to_dict(orient="records")
    for i in range(0, 300, 50):
        svc.score(recs[i:i + 50])
    rows = pd.read_json(log, lines=True)
    assert len(rows) == 300 and {"score", "latency_ms", "Amount"} <= set(rows.columns)
    res = run_drift(log, workdir["artifacts"], tmp_path, windows=2)
    assert {r["feature"] for r in res["current_period"]} >= {"Amount", "V14", "score"}
