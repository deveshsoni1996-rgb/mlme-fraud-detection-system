# Credit-Card Fraud Scoring: Mini Production ML System

[![CI](https://github.com/deveshsoni1996-rgb/mlme-fraud-detection-system/actions/workflows/ci.yml/badge.svg)](https://github.com/deveshsoni1996-rgb/mlme-fraud-detection-system/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-44%20passing-brightgreen)](tests/)
[![API](https://img.shields.io/badge/serving-FastAPI-009688)](src/serving/app.py)

An end-to-end fraud detection system on 284,807 real card transactions. It covers:

* a **leak-free temporal split** with a machine-checked leakage audit
* a **cost-aware LightGBM model** compared against honest baselines
* a **FastAPI scoring service** with strict input validation and a **fallback model**
* **measured p50/p95/p99 latency** and throughput
* a **drift-monitoring job** that has been shown to catch injected failures

> **Engineering first, not a leaderboard score.** PR-AUC is 0.747 on a later, unseen time window, versus 0.814 if the data had been split randomly. The gap of 0.067 is what a random split would have hidden.

Built for the BITS Pilani WILP *ML Model Engineering* assignment (Option B: transaction fraud detection) by **Devesh Soni**.

![Architecture](docs/architecture.png)

---

## Quickstart

```bash
git clone https://github.com/deveshsoni1996-rgb/mlme-fraud-detection-system.git
cd mlme-fraud-detection-system
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# download creditcard.csv from Kaggle into data/  (see data/README.md)
python run_pipeline.py                               # about 5 min: reproduces every number below
uvicorn src.serving.app:app --port 8000              # API docs at http://127.0.0.1:8000/docs
```

`run_pipeline.py` runs: split + leakage audit → train → evaluate → drift → robustness → demo capture → benchmark → tests. On Linux or macOS, `make all` does the same.

Scoring a transaction:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"transaction_id":"txn_demo_002","Time":40000,"Amount":1.0,"V14":-9.5,"V12":-8.0,"V10":-6.0,"V17":-9.0,"V4":5.5,"V11":4.5}'
```

```json
{
  "transaction_id": "txn_demo_002",
  "fraud_probability": 0.999997,
  "is_fraud": true,
  "threshold": 0.23,
  "model_version": "fraud-lgbm-20261205115519",
  "degraded": false,
  "imputed_fields": []
}
```

The service also exposes `/health`, `/metrics` and `/predict/batch`. A full recorded session is in [`docs/demo/api_transcript.md`](docs/demo/api_transcript.md).

---

## Results

**Held-out test period** (the last 15 % of time, 42,559 transactions, 52 frauds, used once):

| Model | PR-AUC [95 % CI] | Recall @ Precision ≥ 0.9 | Precision | Recall | F1 | Business cost |
|---|---|---|---|---|---|---|
| Dummy, predicts the base rate | 0.001 | 0.000 | – | 0.000 | 0.000 | 6,399 |
| Logistic regression baseline | 0.683 [0.57, 0.83] | 0.635 | 0.535 | 0.731 | 0.618 | 3,014 |
| Fallback heuristic (JSON, pure Python) | 0.614 [0.50, 0.76] | 0.500 | 0.538 | 0.673 | 0.598 | 3,112 |
| **LightGBM (selected)** | **0.747 [0.63, 0.86]** | **0.692** | **0.755** | 0.712 | **0.733** | **2,706** |

LightGBM catches **37 of 52 frauds with 12 false alarms**, so 3 in 4 alerts are real fraud. It **cuts expected cost by 58 %** compared with having no model, and matches logistic regression's recall with a third of the false alarms. The dummy model scores **99.88 % accuracy**, which is why accuracy is not used here. [Full metrics →](reports/test_metrics.md)

<p align="center">
  <img src="reports/figures/pr_curves.png" width="49%">
  <img src="reports/figures/cost_curve.png" width="49%">
</p>

**Serving performance** (1 uvicorn worker, 1,000 requests per row, Windows, 16 CPUs):

| Workload | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|
| `/predict`, sequential | 11.6 ms | **15.8 ms** | 19.5 ms | 83 req/s |
| `/predict`, 8 concurrent | 53.0 ms | 80.0 ms | 104.6 ms | 144 req/s |
| `/predict/batch`, 1,000 records | 150.7 ms | 172.6 ms | 184.0 ms | 6,637 records/s |
| Batch CLI, 42,559-row file | – | – | – | **13,206 records/s** |
| Model alone (no HTTP) | 2.2 ms | 3.1 ms | 3.9 ms | – |

The model is not the bottleneck: it takes 2.2 ms of the 11.6 ms. Under concurrency, one worker queues requests, so you scale with `--workers` or replicas. [Full analysis →](reports/benchmark.md)

**Robustness:** 22 of 22 edge cases behave as designed (missing fields imputed, outliers clipped, malformed input → 422, model failure → fallback, total failure → 503). [Table →](reports/robustness.md)

---

## What to look at first

| If you want to see… | Open |
|---|---|
| The full write-up | [`docs/DESIGN_DOC.md`](docs/DESIGN_DOC.md) |
| How leakage is prevented and proven | [`src/data_pipeline.py`](src/data_pipeline.py) · [`reports/leakage_audit.json`](reports/leakage_audit.json) · [`reports/leakage_demo.json`](reports/leakage_demo.json) |
| Model search, including the class-weight ablation | [`src/train.py`](src/train.py) · [`reports/model_selection.json`](reports/model_selection.json) |
| The serving contract and fallback ladder | [`src/serving/schemas.py`](src/serving/schemas.py) · [`src/serving/model_service.py`](src/serving/model_service.py) |
| Monitoring catching injected failures | [`src/monitoring/drift.py`](src/monitoring/drift.py) · [`reports/drift_report.json`](reports/drift_report.json) |
| A recorded API session | [`docs/demo/api_transcript.md`](docs/demo/api_transcript.md) |

---

## Design decisions worth explaining

**1 · Split by time, and measure what a random split would have hidden.**
The data is sorted by `Time` and cut 70 / 15 / 15, and an audit asserts that no future rows reach training. Running the same model on a random stratified split gives PR-AUC 0.814 instead of 0.747. That 0.067 of optimism is the size of the look-ahead leak.

**2 · Raw `Time` is dropped; only the time of day is kept.**
`Time` counts seconds since the start of the data dump, a value that never repeats in production. The model gets `hour_sin` / `hour_cos` instead, so it learns the daily fraud pattern rather than when the file was recorded.

**3 · Mild class weighting plus a cost-tuned threshold, not full rebalancing.**
Across 24 LightGBM configurations, fully balanced weighting (`scale_pos_weight` = 542) **dropped validation PR-AUC to as low as 0.41**, while √ratio (23) was best at 0.859. The rare class is handled at the decision threshold, chosen on validation to minimise *missed-fraud amount + €5 × alerts*. No SMOTE is used.

**4 · One pipeline object, so training and serving cannot drift apart.**
Clipping, imputation, scaling and the model are pickled as one sklearn `Pipeline`. Serving loads that single file; a test asserts that the API and the raw pipeline give the same probabilities (to 6 decimals).

**5 · Degrade gracefully instead of failing open.**
If LightGBM fails, a 6-coefficient logistic model stored as plain JSON answers instead (`degraded=true`). A circuit breaker stops calling a broken model, and only if both fail does the API return 503. Approving every payment during an outage is not an option.

**6 · Drift alerts are investigated, not obeyed.**
The test period trips PSI alerts on V1 and V3, but it falls entirely between 18:00 and 24:00, and evening transactions in the *training* data show the same shift. That is seasonality, not a fault. In the simulated incident, a nulled field is caught by the missing-rate check even though PSI misses it. See design doc section 6.

---

## Repository layout

```
mlme-fraud-detection-system/
├── src/
│   ├── config.py                 paths, feature list, costs, alert thresholds
│   ├── data_pipeline.py          schema check · dedupe · temporal split · leakage audit
│   ├── features.py               feature builder · quantile clipper · preprocessor
│   ├── metrics.py                PR-AUC · recall@precision · business cost · threshold tuning
│   ├── train.py                  baselines + LightGBM grid · artifact export
│   ├── evaluate.py               one-time test evaluation · bootstrap CI · figures
│   ├── serving/
│   │   ├── app.py                FastAPI service
│   │   ├── schemas.py            Pydantic request/response contract
│   │   ├── model_service.py      loading · scoring · fallback · circuit breaker · logging
│   │   ├── fallback.py           pure-Python heuristic scorer
│   │   ├── predict_batch.py      batch scoring CLI
│   │   ├── benchmark.py          p50/p95/p99 latency + throughput
│   │   └── robustness.py         22-case edge-case battery
│   └── monitoring/drift.py       PSI · KS · missing-rate · windows · simulated incident
├── scripts/                      capture_demo.py · draw_architecture.py
├── tests/                        44 tests: pipeline, features, schemas, API, inference, drift
├── artifacts/                    committed: model, fallback, metadata, drift reference
├── reports/                      committed: every metric table and figure
├── docs/                         design doc · architecture diagram · API transcript
├── run_pipeline.py · Makefile · Dockerfile · requirements.txt
└── .github/workflows/ci.yml      tests + full pipeline + Docker check on every push
```

**The data is not committed** (150 MB, Kaggle licence). Download it with the steps in [`data/README.md`](data/README.md). The model artifacts and every report **are** committed, so all results can be read without running anything.

---

## Assignment coverage

| Requirement | Where |
|---|---|
| **Phase 1:** problem formulation, leak-free splitting, train-only fitting | `src/data_pipeline.py`, `src/features.py`, `reports/leakage_audit.json`, design doc §§1–2 |
| **Phase 2:** baseline, model, imbalance handling, metric choice, serialisation | `src/train.py`, `src/evaluate.py`, `src/metrics.py`, `artifacts/`, design doc §3 |
| **Phase 3:** REST API + schema validation, batch CLI, decoupled artifacts | `src/serving/`, `Dockerfile`, design doc §4 |
| **Phase 4:** latency profiling, edge cases, drift monitoring, fallback | `src/serving/benchmark.py`, `src/serving/robustness.py`, `src/monitoring/drift.py`, design doc §§5–6 |
| Reproducibility | `run_pipeline.py`, pinned `requirements.txt`, 44 tests, CI on 2 Python versions, seeded |

---

## Running individual stages

```bash
python -m src.data_pipeline                     # split + leakage audit
python -m src.train                             # baselines + LightGBM search
python -m src.evaluate                          # test metrics + figures
python -m src.monitoring.drift --current data/processed/test.csv --simulate-shift
python -m src.serving.robustness                # edge-case battery
python scripts/capture_demo.py                  # record an API session
python -m src.serving.benchmark --spawn         # latency + throughput
python -m src.serving.predict_batch --input data/processed/test.csv --output outputs/scores.csv
python -m pytest -q                             # tests
docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
```

Set `PREDICTION_LOG=logs/predictions.jsonl` before starting the API to log every scored request. The drift job reads that file: `python -m src.monitoring.drift --current logs/predictions.jsonl`.

---

*Dataset: Machine Learning Group, Université Libre de Bruxelles, Credit Card Fraud Detection (Kaggle `mlg-ulb/creditcardfraud`).*
