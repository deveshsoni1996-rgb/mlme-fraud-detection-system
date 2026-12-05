# Mini Production ML System: Credit-Card Fraud Scoring

An end-to-end fraud-detection system built for the BITS Pilani WILP *ML Model
Engineering* assignment (Option B). It covers leak-free temporal splitting, a
cost-aware LightGBM model with baselines, serialised artifacts, a FastAPI
scoring service with Pydantic validation and a fallback path, a batch CLI,
latency profiling, and PSI/KS drift monitoring.

```
data/creditcard.csv
      │  src/data_pipeline.py   validate → dedupe → sort by Time → 70/15/15 split → leakage audit
      ▼
data/processed/{train,val,test}.csv
      │  src/train.py           baselines + LightGBM search (val PR-AUC) → cost-optimal threshold (val)
      ▼
artifacts/  model.joblib · fallback.json · metadata.json · reference_profile.json
      │
      ├── src/serving/app.py            FastAPI  /health /metrics /predict /predict/batch
      ├── src/serving/predict_batch.py  batch CLI (CSV in → scores CSV out)
      ├── src/evaluate.py               one-time test evaluation + figures
      ├── src/serving/benchmark.py      p50/p95/p99 latency, records/sec
      └── src/monitoring/drift.py       PSI + KS + missing-rate drift report
```

## 1. Setup

Requires **Python 3.12 or 3.13**.

```bash
git clone <this-repo-url>
cd mini-production-ml-system
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Download `creditcard.csv` from Kaggle into `data/` (see [data/README.md](data/README.md)).

## 2. Reproduce everything (one command)

```bash
python run_pipeline.py          # about 5 minutes; writes reports/ and reports/figures/
python run_pipeline.py --fast   # quick smoke run
```

Or step by step:

| Step | Command | Output |
|---|---|---|
| Split + leakage audit | `python -m src.data_pipeline` | `data/processed/*.csv`, `reports/leakage_audit.json` |
| Train | `python -m src.train` | `artifacts/*`, `reports/model_selection.json` |
| Test evaluation | `python -m src.evaluate` | `reports/test_metrics.{json,md}`, `reports/leakage_demo.json`, figures |
| Drift report | `python -m src.monitoring.drift --current data/processed/test.csv --simulate-shift` | `reports/drift_report.json`, figures |
| Edge cases | `python -m src.serving.robustness` | `reports/robustness.md` |
| Benchmark | `python -m src.serving.benchmark --spawn` | `reports/benchmark.{json,md}`, `latency_hist.png` |
| Tests | `python -m pytest -q` | 43 tests |

The tests build their own small system from synthetic data, so `pytest` works
even before the Kaggle file is downloaded.

## 3. Serve the model

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
# interactive docs: http://127.0.0.1:8000/docs
```

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"transaction_id\":\"txn_1\",\"Time\":40000,\"Amount\":149.62,\"V1\":-1.36,\"V2\":-0.07,\"V3\":2.54,\"V4\":1.38,\"V14\":-0.31}"
```

Example response (values are illustrative):

```json
{"transaction_id":"txn_1","fraud_probability":0.000412,"is_fraud":false,
 "threshold":0.11,"model_version":"fraud-lgbm-2026...","degraded":false,
 "imputed_fields":["V5","V6", "..."]}
```

Missing `V*` fields are imputed with training medians and listed in
`imputed_fields`. A malformed payload gets a structured **422** response, and
if neither the model nor the fallback can score, the service returns **503**
with a `Retry-After` header.

PowerShell users can send the same request with:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body '{"transaction_id":"txn_1","Time":40000,"Amount":149.62}'
```

## 4. Batch scoring

```bash
python -m src.serving.predict_batch --input data/processed/test.csv --output outputs/scores.csv
```

Each output row has `transaction_id, fraud_probability, is_fraud, status, degraded, model_version`.
Rows with an invalid `Time` or `Amount` are written with `status=rejected`
and do not stop the job.

## 5. Key design decisions

| Concern | Decision |
|---|---|
| Split | Strict chronological 70/15/15 split on `Time`. A random split would leak future fraud patterns into training. |
| Leakage | The preprocessing pipeline is fitted on train only. The threshold is tuned on validation only. The test set is used once. Checks are recorded in `leakage_audit.json`. |
| Features | Raw `Time` is dropped because it is a dataset counter; only the hour of day is kept (sin/cos). `Amount` is log-transformed. Outliers are clipped to train quantiles and missing values are filled with train medians. |
| Imbalance | Class-weighted loss (`scale_pos_weight` searched over 1, √ratio and ratio) plus a cost-tuned threshold. No oversampling. |
| Metrics | PR-AUC (selection metric), Recall@Precision≥0.9, F1, and business cost (a missed fraud costs its amount; each alert costs 5 for review). Accuracy is shown only to illustrate why it misleads here. |
| Serving | The model loads once at start-up, runs single-threaded per request, and is warmed up. `extra="forbid"` and `allow_inf_nan=False` reject malformed input. |
| Reliability | Primary model → pure-Python logistic fallback (`degraded=true`) → 503. A circuit breaker skips a failing model for 30 s. |
| Monitoring | PSI (warn 0.10, alert 0.25), KS with an effect-size guard, missing-rate jumps, and score-distribution PSI. `/metrics` exposes counters and latency percentiles. |

## 6. Repository layout

```
├── README.md
├── requirements.txt          pinned dependencies
├── run_pipeline.py           reproduce all results
├── Dockerfile                optional serving image
├── data/                     dataset goes here (git-ignored) + README
├── artifacts/                serialised model, fallback, metadata, drift reference
├── reports/                  metrics JSON/MD + figures used in the PDF report
├── src/
│   ├── config.py             paths, feature list, costs, thresholds
│   ├── data_pipeline.py      ingestion, cleaning, temporal split, leakage audit
│   ├── features.py           feature builder, quantile clipper, preprocessor
│   ├── metrics.py            PR-AUC, recall@precision, cost, threshold tuning
│   ├── train.py              baselines, LightGBM search, artifact export
│   ├── evaluate.py           test evaluation, figures, leakage demo
│   ├── plotting.py           shared figure style
│   ├── synthetic.py          synthetic stand-in data (tests only)
│   ├── serving/
│   │   ├── app.py            FastAPI service
│   │   ├── schemas.py        Pydantic request/response contracts
│   │   ├── model_service.py  model loading, scoring, fallback, circuit breaker
│   │   ├── fallback.py       pure-Python heuristic scorer
│   │   ├── predict_batch.py  batch CLI
│   │   ├── benchmark.py      latency / throughput profiling
│   │   └── robustness.py     edge-case battery
│   └── monitoring/
│       └── drift.py          PSI / KS / missing-rate drift report
└── tests/                    pytest: pipeline, features, schemas, API, inference, drift
```

## 7. Optional: Docker

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

## Dataset credit

Machine Learning Group, Université Libre de Bruxelles: *Credit Card Fraud Detection*, Kaggle (mlg-ulb/creditcardfraud).
