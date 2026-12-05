"""Record a real API session against the committed model -> docs/demo/api_transcript.md

    python scripts/capture_demo.py

Every request below is actually sent to the FastAPI app (in-process), and the
response shown is exactly what the service returned.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from src.config import PCA_COLS  # noqa: E402
from src.serving.app import app  # noqa: E402

OUT = ROOT / "docs" / "demo" / "api_transcript.md"

LEGIT = {"transaction_id": "txn_demo_001", "Time": 40000.0, "Amount": 49.99,
         **{c: 0.0 for c in PCA_COLS}}
# Pattern typical of the fraud class: strongly negative V14/V12/V10/V17, high V4/V11.
FRAUD_LIKE = {**LEGIT, "transaction_id": "txn_demo_002", "Amount": 1.0,
              "V14": -9.5, "V12": -8.0, "V10": -6.0, "V17": -9.0, "V4": 5.5, "V11": 4.5,
              "V3": -7.0, "V16": -6.0, "V7": -5.0}
PARTIAL = {"transaction_id": "txn_demo_003", "Time": 52000.0, "Amount": 12.5,
           "V14": -0.4, "V12": 0.3}


def _curl(method: str, path: str, body) -> str:
    if body is None:
        return f"curl -s {'' if method == 'GET' else '-X ' + method + ' '}http://127.0.0.1:8000{path}"
    payload = json.dumps(body, separators=(",", ":"))
    if len(payload) > 160:
        payload = payload[:150] + "...}"
    return (f"curl -s -X {method} http://127.0.0.1:8000{path} \\\n"
            f"  -H 'Content-Type: application/json' -d '{payload}'")


def main() -> None:
    steps = [
        ("Health check: is the model loaded?", "GET", "/health", None),
        ("Score an ordinary transaction", "POST", "/predict", LEGIT),
        ("Score a transaction with a typical fraud signature", "POST", "/predict", FRAUD_LIKE),
        ("Partial payload: 26 of 28 components missing (imputed with train medians)",
         "POST", "/predict", PARTIAL),
        ("Batch endpoint: three transactions in one call", "POST", "/predict/batch",
         {"transactions": [LEGIT, FRAUD_LIKE, PARTIAL]}),
        ("Malformed payload: negative amount and an unknown field -> 422", "POST", "/predict",
         {**LEGIT, "Amount": -10, "card_number": "4111111111111111"}),
    ]
    md = ["# Recorded API session", "",
          f"Recorded {datetime.now():%Y-%m-%d %H:%M} by `scripts/capture_demo.py` against the "
          "committed model in `artifacts/`. Every response below is real service output.", ""]

    with TestClient(app) as client:
        svc = client.app.state.service
        md += [f"Model version: `{svc.model_version}`, decision threshold: "
               f"`{svc.threshold}`", ""]
        for i, (title, method, path, body) in enumerate(steps, 1):
            r = client.get(path) if method == "GET" else client.post(path, json=body)
            md += [f"## {i}. {title}", "", "```bash", _curl(method, path, body), "```", "",
                   f"HTTP **{r.status_code}** · server time {r.headers.get('x-process-time-ms')} ms",
                   "", "```json", json.dumps(r.json(), indent=2), "```", ""]

        # graceful degradation demo
        svc.force_model_failure = True
        r = client.post("/predict", json=FRAUD_LIKE)
        svc.force_model_failure = False
        md += [f"## {len(steps) + 1}. Primary model fails -> fallback heuristic answers", "",
               "The LightGBM call is made to raise (fault injection). The service still "
               "answers, using the pure-Python fallback, and flags the response.", "",
               f"HTTP **{r.status_code}**", "", "```json", json.dumps(r.json(), indent=2), "```", ""]

        r = client.get("/metrics")
        md += [f"## {len(steps) + 2}. Operational metrics after this session", "",
               "```json", json.dumps(r.json(), indent=2), "```", ""]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
