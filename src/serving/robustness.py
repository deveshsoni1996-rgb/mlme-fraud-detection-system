"""Edge-case / robustness evaluation of the live API contract.

Sends a fixed battery of good, borderline and malformed requests through the
real FastAPI app (in-process TestClient) and records how each is handled.

    python -m src.serving.robustness      -> reports/robustness.md / .json
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.config import PCA_COLS, REPORT_DIR
from src.serving.app import app


def base_payload() -> dict:
    return {"transaction_id": "txn_test_1", "Time": 40000.0, "Amount": 149.62,
            **{c: 0.0 for c in PCA_COLS}}


def _with(**kw) -> dict:
    p = base_payload()
    p.update(kw)
    return p


def _without(*keys) -> dict:
    p = base_payload()
    for k in keys:
        p.pop(k)
    return p


CASES = [
    # (name, path, kwargs for client.post, expected status, what we check)
    ("valid transaction", "/predict", {"json": base_payload()}, 200),
    ("all V1-V28 missing (imputed)", "/predict", {"json": _without(*PCA_COLS)}, 200),
    ("V10 explicitly null", "/predict", {"json": _with(V10=None)}, 200),
    ("extreme but legal outlier V14=999", "/predict", {"json": _with(V14=999.0)}, 200),
    ("huge Amount 9,999,999", "/predict", {"json": _with(Amount=9_999_999.0)}, 200),
    ("numeric string Amount '149.6' (coerced)", "/predict", {"json": _with(Amount="149.6")}, 200),
    ("out-of-bounds V14=1e6", "/predict", {"json": _with(V14=1e6)}, 422),
    ("negative Amount", "/predict", {"json": _with(Amount=-5)}, 422),
    ("non-numeric Amount 'abc'", "/predict", {"json": _with(Amount="abc")}, 422),
    ("missing required Amount", "/predict", {"json": _without("Amount")}, 422),
    ("unknown extra field", "/predict", {"json": _with(card_number="4111")}, 422),
    ("NaN value", "/predict",
     {"content": json.dumps(_with(V1=float("nan"))),
      "headers": {"content-type": "application/json"}}, 422),
    ("Infinity value", "/predict",
     {"content": json.dumps(_with(V2=float("inf"))),
      "headers": {"content-type": "application/json"}}, 422),
    ("empty JSON object", "/predict", {"json": {}}, 422),
    ("body is not JSON", "/predict",
     {"content": "hello", "headers": {"content-type": "application/json"}}, 422),
    ("bad transaction_id chars", "/predict", {"json": _with(transaction_id="id with spaces;")}, 422),
    ("empty batch", "/predict/batch", {"json": {"transactions": []}}, 422),
    ("batch of 1001 (over limit)", "/predict/batch",
     {"json": {"transactions": [base_payload()] * 1001}}, 422),
    ("batch with one bad record", "/predict/batch",
     {"json": {"transactions": [base_payload(), _with(Amount=-1)]}}, 422),
]


def _summary(resp) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:80]
    if resp.status_code == 200 and "fraud_probability" in body:
        extra = f", imputed={len(body['imputed_fields'])}" if body["imputed_fields"] else ""
        return f"p={body['fraud_probability']:.6f}, degraded={body['degraded']}{extra}"
    if resp.status_code == 200 and "predictions" in body:
        return f"n={body['n']}"
    if "detail" in body and isinstance(body["detail"], list) and body["detail"]:
        d = body["detail"][0]
        return f"{body['error']}: {'.'.join(map(str, d['loc']))} - {d['msg']}"[:110]
    return json.dumps(body)[:110]


def run(report_dir: Path = REPORT_DIR) -> list[dict]:
    rows = []
    with TestClient(app) as client:
        for name, path, kw, expected in CASES:
            r = client.post(path, **kw)
            rows.append({"case": name, "expected": expected, "status": r.status_code,
                         "pass": r.status_code == expected, "response": _summary(r)})

        # fault injection: primary model throws -> fallback must answer
        svc = client.app.state.service
        svc.force_model_failure = True
        r = client.post("/predict", json=base_payload())
        rows.append({"case": "primary model raises (fault injected)", "expected": 200,
                     "status": r.status_code,
                     "pass": r.status_code == 200 and r.json()["degraded"] is True,
                     "response": _summary(r)})
        h = client.get("/health").json()
        rows.append({"case": "/health after one model failure", "expected": 200,
                     "status": 200, "pass": h["status"] in ("ok", "degraded"),
                     "response": f"status={h['status']}"})

        # model AND fallback unavailable -> explicit 503
        fb = svc.fallback
        svc.fallback = None
        r = client.post("/predict", json=base_payload())
        rows.append({"case": "model and fallback both down", "expected": 503,
                     "status": r.status_code, "pass": r.status_code == 503,
                     "response": _summary(r)})
        svc.fallback = fb
        svc.force_model_failure = False

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "robustness.json").write_text(json.dumps(rows, indent=2))
    md = ["| # | case | expected | got | pass | response |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        md.append(f"| {i} | {r['case']} | {r['expected']} | {r['status']} | "
                  f"{'yes' if r['pass'] else 'NO'} | {r['response'].replace('|', '/')} |")
    (report_dir / "robustness.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return rows


if __name__ == "__main__":
    results = run()
    raise SystemExit(0 if all(r["pass"] for r in results) else 1)
