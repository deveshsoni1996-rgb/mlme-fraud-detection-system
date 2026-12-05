# Design Document: Credit-Card Fraud Scoring System

**Course:** ML Model Engineering, BITS Pilani WILP · Option B: Financial transaction fraud detection
**Author:** Devesh Soni
**Repository:** <https://github.com/deveshsoni1996-rgb/mlme-fraud-detection-system>
**Model version:** `fraud-lgbm-20261205115519` · every number below is reproduced by `python run_pipeline.py` and stored in `reports/`

![Architecture](architecture.png)

---

## 1. Problem formulation

A card issuer must decide, while a payment is being authorised, whether to let it through or hold it for review. Missing a fraud costs the full transaction amount as a charge-back. Flagging a legitimate payment costs an analyst review and some customer friction. The system therefore has to return a **calibrated fraud probability and a decision within the authorisation window** (tens of milliseconds), for every transaction, around the clock.

| Element | Definition |
|---|---|
| **Unit of prediction** | One card transaction |
| **Target** | `Class` = 1 if the transaction was fraudulent, 0 otherwise |
| **Inputs** | `Time` (seconds since the first transaction in the dump), `Amount`, and `V1`–`V28` (anonymised PCA components supplied by the issuer) |
| **Output** | `fraud_probability ∈ [0, 1]`, `is_fraud` (probability ≥ tuned threshold), `model_version`, `degraded` flag |
| **Serving paradigm** | **Online**: synchronous REST call per transaction (`POST /predict`), plus a micro-batch endpoint and a batch CLI for back-scoring files |

Formally, the model learns *f(x) = P(y = 1 | x)* and the decision rule is *ŷ = 1[f(x) ≥ t\*]*, where *t\** minimises expected business cost on the validation period:

```
cost(t) = Σ_{i: y_i=1, f(x_i)<t} max(amount_i, 10)  +  5 · |{i : f(x_i) ≥ t}|
          └──────── missed fraud (charge-back) ────┘   └─ every alert is reviewed ─┘
```

### Why these metrics

| Metric | Role | Reason |
|---|---|---|
| **PR-AUC** (average precision) | Model-selection metric | Measures quality on the rare positive class. A random model scores 0.0013 here, not 0.5 as on ROC-AUC. |
| **Recall @ Precision ≥ 0.90** | Operational metric | "If analysts accept at most 1 false alarm per 10 alerts, how much fraud do we catch?" |
| **Business cost** | Decision metric | Ties the threshold to money: charge-backs avoided against review effort spent. |
| F1 / F1-macro | Reported | Single-number summary at the chosen threshold |
| ROC-AUC, accuracy | Reported only to show why they mislead | The dummy "always legitimate" model scores **99.88 % accuracy** while catching zero fraud |

---

## 2. Data, ingestion and leak-free splitting

**Dataset.** ULB Machine Learning Group, *Credit Card Fraud Detection* (Kaggle `mlg-ulb/creditcardfraud`): 284,807 European card transactions over two days in September 2013, 492 frauds (0.172 %). `V1`–`V28` are PCA projections of confidential features, so they cannot be interpreted individually. This is a real limitation for feature reasoning. The dataset was still chosen because it is the standard public benchmark with real (not synthetic) fraud labels and a usable time axis.

**Ingestion** (`src/data_pipeline.py`):

1. The schema is validated before anything else runs: all 31 input columns plus a binary `Class` must be present.
2. **1,081 exact duplicate rows are removed**, leaving 283,726 rows. Duplicates straddling a split boundary are a direct leak.
3. Rows are sorted by `Time` (stable sort) and given stable IDs (`txn_0000000…`).
4. The data is split **chronologically, 70 / 15 / 15**.

| Partition | Rows | Frauds | Fraud rate | Time window (s) |
|---|---|---|---|---|
| Train | 198,608 | 366 | 0.184 % | 0 – 132,906 |
| Validation | 42,559 | 55 | 0.129 % | 132,906 – 151,320 |
| Test | 42,559 | 52 | 0.122 % | 151,320 – 172,792 |

**Why temporal, not stratified-random.** In production the model always scores transactions that happen *after* everything it was trained on. A random split lets the model learn from fraud that happens later than the transactions it is tested on. Fraud also arrives in bursts from the same compromised cards, so a random split puts near-identical transactions on both sides of the cut. The cost of getting this wrong was measured directly (`reports/leakage_demo.json`): **the same model and parameters score PR-AUC 0.814 on a random split but 0.747 on the temporal split, overstating performance by 0.067.**

**Leakage audit** (machine-checked; the pipeline raises an error if a check fails, see `reports/leakage_audit.json`):

| Check | Result |
|---|---|
| Train ends before validation starts; validation ends before test starts | ✅ |
| Transaction-ID overlap between partitions | 0 |
| Features derived from the target | none |
| Preprocessing (clipping bounds, imputation medians, scaler) fitted on | **train only** (inside one sklearn `Pipeline`) |
| Decision threshold tuned on | **validation only** |
| Test set used | **once**, in `src/evaluate.py` |
| Identical feature vectors (ignoring `Time`) in both train and test | 895, reported, not removed: these are repeated real charges, not copies |

A unit test (`test_preprocessor_statistics_come_from_train_only`) asserts that the fitted scaler's mean equals the *training* feature mean. Another (`test_audit_fails_on_shuffled_split`) proves that the audit catches a split with future data in training.

### Feature engineering

| Feature | Transform | Reason |
|---|---|---|
| `Time` → `hour_sin`, `hour_cos` | Seconds modulo 24 h, encoded on a circle | Raw `Time` is a dataset counter that never repeats in production. Using it would teach the model *when the dump was recorded*. Only the time-of-day signal is kept. |
| `Amount` → `log_amount` | `log1p`; negative → missing | Heavy right skew (max €25,691) |
| `V1`–`V28` | Passed through | Already decorrelated and centred by the issuer's PCA |
| All 31 features | Winsorised to the train 0.1 % / 99.9 % quantiles, median-imputed, standardised | Robust to extreme or adversarial inputs and to missing upstream fields at serving time |

The feature builder is pure NumPy after a single reindex. That brought the single-record model call from 9 ms to about 2 ms (section 5).

---

## 3. Modelling

### Baselines

| Model | Purpose |
|---|---|
| `DummyClassifier(prior)` | Ground truth for "no model": predicts the base rate for everyone |
| `LogisticRegression(class_weight="balanced", C=0.1)` on the same preprocessing | Interpretable linear baseline: the bar a complex model must clear |
| Fallback heuristic: 6-feature logistic regression exported as JSON | The degraded-mode scorer (section 4); also evaluated as a model |

### LightGBM and imbalance handling

24 configurations were trained on train and compared on validation PR-AUC: `n_estimators ∈ {300, 600}`, `num_leaves ∈ {15, 31}`, `min_child_samples ∈ {50, 200}`, and **`scale_pos_weight ∈ {1, √ratio = 23.3, ratio = 541.6}`**. `scale_pos_weight` is the class-weighted loss term. No oversampling (SMOTE or random) was used, because synthetic positives drawn near real ones inflate validation scores and distort probabilities.

**Effect of the loss weighting** (best validation PR-AUC per weight, from `reports/model_selection.json`):

| `scale_pos_weight` | Best val PR-AUC | Interpretation |
|---|---|---|
| 1 (unweighted) | 0.8586 | Already strong: gradient boosting handles the skew well |
| **23.3 (√ratio)** | **0.8590** ← selected | Moderate up-weighting gives the best ranking |
| 541.6 (fully balanced) | 0.7917 (as low as 0.414) | **Over-weighting damages ranking.** The model overfits the 366 training frauds. |

The headline lesson: *fully balancing* a 1:542 problem is harmful. Imbalance is better handled with a mild weight plus a **tuned decision threshold**.

**Selected:** 600 trees, learning rate 0.03, 31 leaves, `min_child_samples` 50, `scale_pos_weight` 23.3. **Threshold *t\** = 0.23**, chosen to minimise validation cost.

### Results on the held-out test period (used once)

| Model | PR-AUC [95 % bootstrap CI] | Recall@P≥0.9 | Precision | Recall | F1 | TP / FP / FN | Business cost |
|---|---|---|---|---|---|---|---|
| Dummy (prior) | 0.001 | 0.000 | – | 0.000 | 0.000 | 0 / 0 / 52 | 6,399 |
| Logistic regression | 0.683 [0.570, 0.829] | 0.635 | 0.535 | 0.731 | 0.618 | 38 / 33 / 14 | 3,014 |
| Fallback heuristic | 0.614 [0.497, 0.760] | 0.500 | 0.538 | 0.673 | 0.598 | 35 / 30 / 17 | 3,112 |
| **LightGBM @ 0.23** | **0.747 [0.633, 0.857]** | **0.692** | **0.755** | 0.712 | **0.733** | **37 / 12 / 15** | **2,706** |
| LightGBM @ 0.50 (ablation) | 0.747 | 0.692 | 0.822 | 0.712 | 0.763 | 37 / 8 / 15 | 2,686 |

![Precision-recall curves](../reports/figures/pr_curves.png)

**Interpretation**

* LightGBM **cuts expected cost from 6,399 to 2,706 (−58 %)** relative to having no model. It catches 37 of 52 frauds while raising 49 alerts: 3 in 4 alerts are real fraud.
* Against logistic regression it gives the same recall with **one third of the false alarms** (12 vs 33), and the best PR-AUC and Recall@P90. The bootstrap intervals overlap, though: with only 52 test frauds the ranking gap is suggestive, not statistically conclusive. That is an honest consequence of a two-day dataset.
* **Performance drops from validation (0.859) to test (0.747).** The test period is a later window, every transaction falls between 18:00 and 24:00, and its fraud rate is lower (0.122 % vs 0.184 %). Section 6 shows this is a real shift in the distribution, which is exactly what the temporal split is designed to expose.
* **Threshold ablation:** on test, the default 0.5 would have been marginally cheaper (2,686 vs 2,706, a difference of four review fees). The threshold was tuned on 55 validation frauds, so it carries sampling noise. Production should re-tune it monthly on the latest labelled window (section 6).
* **Accuracy is useless here:** every model, including the dummy, scores between 99.88 % and 99.95 %.

![Cost vs threshold](../reports/figures/cost_curve.png)

---

## 4. Production system and serving

### Components

| Concern | Implementation |
|---|---|
| **Artifacts** | `artifacts/model.joblib` holds preprocessing and LightGBM in **one** sklearn `Pipeline`, so serving cannot apply different transforms from training. `fallback.json` (plain JSON), `metadata.json` (version, threshold, parameters, training-data SHA-256, library versions), `reference_profile.json` + `reference_sample.csv` (frozen drift reference). |
| **Online API** (`src/serving/app.py`) | FastAPI with `GET /health`, `GET /metrics`, `POST /predict`, `POST /predict/batch` (≤ 1,000), and auto-generated OpenAPI docs at `/docs`. Every response carries `x-request-id` and `x-process-time-ms` headers. |
| **Input contract** (`schemas.py`) | Pydantic v2: `extra="forbid"` (typos and schema drift are rejected), `allow_inf_nan=False`, `Amount ∈ [0, 10⁷]`, `|V| ≤ 1000`, a pattern-checked `transaction_id`. `V1`–`V28` are optional and imputed when missing. A bad request gets **422** with the field location and reason. |
| **Scoring core** (`model_service.py`) | Framework-independent `FraudService`, shared by the API, batch CLI, benchmark and tests. The model is loaded and warmed up once at start-up and runs single-threaded per request. |
| **Batch path** (`predict_batch.py`) | Validates the file header, scores in 50,000-row chunks, rejects invalid rows individually (`status=rejected`) instead of failing the job, and writes `transaction_id, fraud_probability, is_fraud, status, degraded, model_version`. |

### Reliability ladder and fallback

```
request ─► LightGBM pipeline ──ok──► response (degraded=false)
               │ exception / non-finite output
               ▼
           pure-Python fallback ──► response (degraded=true, fallback threshold)
               │ also unavailable
               ▼
           HTTP 503 + Retry-After: 30
```

* The **fallback** is a 6-feature logistic regression (V14, V12, V10, V17, V4, log-amount) stored as JSON coefficients and evaluated with the Python standard library only. It keeps working if the LightGBM artifact is corrupt, a library upgrade breaks unpickling, or the model raises an error. On test it reaches PR-AUC 0.614 and catches 35 of 52 frauds: worse than the primary model, but far better than failing open (approving everything) or failing closed (blocking every card).
* A **circuit breaker** stops calling the primary model for 30 s after 3 consecutive failures, so a broken model does not add latency to every request. `/health` reports `ok`, `degraded` or `down` (`down` returns 503), so a load balancer can route traffic away.
* A recorded session showing every path, including the fallback, is in [`docs/demo/api_transcript.md`](demo/api_transcript.md).

---

## 5. Empirical performance profiling

`src/serving/benchmark.py` started a uvicorn server (1 worker) and sent **1,000 requests per concurrency level** drawn from the test set, after 20 warm-up requests. Hardware: Windows 11, 16 logical CPUs, Python 3.14.4. Raw output: `reports/benchmark.json`.

**`POST /predict`, one transaction per request (client-side latency)**

| Concurrency | p50 | p95 | p99 | max | Throughput | Errors |
|---|---|---|---|---|---|---|
| 1 | 11.6 ms | **15.8 ms** | 19.5 ms | 73.9 ms | 83 req/s | 0 % |
| 8 | 53.0 ms | 80.0 ms | 104.6 ms | 127.1 ms | 144 req/s | 0 % |
| 32 | 211.1 ms | 728.3 ms | 1,094.2 ms | 1,515.8 ms | 112 req/s | 0 % |

**Micro-batch and batch paths**

| Path | p50 | Throughput |
|---|---|---|
| In-process model call, no HTTP (n = 1,000) | 2.2 ms (p95 3.1, p99 3.9) | – |
| `/predict/batch`, 100 transactions | 26.0 ms | 3,842 records/s |
| `/predict/batch`, 1,000 transactions | 150.7 ms | 6,637 records/s |
| Batch CLI, 42,559-row test file | 3.22 s total | **13,206 records/s** |

![Latency distribution](../reports/figures/latency_hist.png)

**Interpretation**

* **The model is not the bottleneck.** It takes 2.2 ms of the 11.6 ms median; the rest is HTTP, JSON parsing and Pydantic validation.
* With **one worker, latency under concurrency is queueing.** Throughput levels off at about 110–145 req/s while p99 grows past 1 s at 32 simultaneous clients. The fix is horizontal: `uvicorn --workers N` (the Dockerfile uses 2) or more replicas behind a load balancer. Each worker holds its own model copy (about 2 MB).
* A realistic authorisation budget (for example p99 ≤ 50 ms) is met at low concurrency. At higher load, the number of workers should be sized so that each one stays at or below roughly 8 concurrent requests.
* Batching amortises the per-request overhead by roughly 80×. Back-office re-scoring should use the batch endpoint or CLI.
* An early version took 9 ms per single-record call. Profiling showed column-by-column pandas operations in the feature builder; rewriting it in NumPy brought this to about 2 ms.

### Robustness to edge cases

`src/serving/robustness.py` sends 22 crafted requests through the real app (`reports/robustness.md`). **All 22 behave as designed:**

| Input | Behaviour |
|---|---|
| All 28 components missing, or one explicitly `null` | **200**; imputed with train medians and listed in `imputed_fields` |
| Extreme but legal values (V14 = 999, Amount = 9,999,999) | **200**; winsorised to the training range, so the score stays sane |
| Numeric string `"149.6"` | **200**; coerced (Pydantic lax mode) |
| V14 = 10⁶, negative amount, `"abc"`, missing `Amount`, unknown field, NaN, ±Infinity, empty object, non-JSON body, bad ID characters | **422** with field and reason |
| Empty batch, batch of 1,001, batch with one bad record | **422** (whole batch rejected; the batch CLI instead rejects individual rows) |
| Primary model raises an error (fault injected) | **200**, `degraded=true`, fallback score |
| Model and fallback both unavailable | **503** + `Retry-After` |

Unobserved categories cannot occur, because the dataset has no categorical inputs. The equivalent risk, an unseen numeric range, is handled by winsorisation.

---

## 6. Drift monitoring and retraining

### What is tracked

| Layer | Signal | Source | Threshold → action |
|---|---|---|---|
| **System** | Request rate, error rate, `degraded` share, p50/p95/p99 latency | `/metrics`, request logs | 5xx > 1 % or degraded > 0 for 5 min → page on-call; p99 > 50 ms for 15 min → scale out |
| **Data (features)** | PSI per feature against the frozen train reference (10 quantile bins) | `src/monitoring/drift.py` on the prediction log | PSI ≥ 0.10 **warn**, ≥ 0.25 **alert** |
| | Two-sample KS test, with an effect-size guard (D ≥ 0.10) because with thousands of rows every p-value is tiny | same | p < 0.01 and D ≥ 0.10 warn, D ≥ 0.20 alert |
| | Missing-value rate per field | same | rise ≥ 5 percentage points → **alert**: an upstream feed is broken |
| **Prediction** | PSI of the score distribution; share of transactions flagged | same | score PSI ≥ 0.10 → investigate |
| **Concept (labels)** | PR-AUC, recall and precision on transactions whose charge-back outcome is known | Labels arrive 30–90 days late | PR-AUC below 0.65 on a rolling 30-day window → retrain |

Setting `PREDICTION_LOG=logs/predictions.jsonl` makes the API append features, score, latency and model version for every request. `drift.py` reads that file directly (tested in `test_prediction_log_feeds_drift_job`).

### Evidence 1: natural drift in the held-out period

The drift job was run on the test period in four consecutive windows:

| Window | Rows | Frauds | Max feature PSI | Score PSI | Warn / Alert | PR-AUC |
|---|---|---|---|---|---|---|
| 1 | 10,639 | 25 | 1.04 | 0.011 | 10 / 6 | 0.826 |
| 2 | 10,640 | 14 | 1.06 | 0.021 | 11 / 5 | 0.770 |
| 3 | 10,640 | 3 | 1.05 | 0.025 | 11 / 6 | 0.570 |
| 4 | 10,640 | 10 | 0.92 | 0.095 | 10 / 8 | 0.537 |

Several features alert (V1 PSI 1.01, V3 0.75, V28 0.53, V11 0.34). Investigating rather than retraining blindly shows why: **the whole test period lies between 18:00 and 24:00**. Within the *training* data, evening transactions already differ in the same direction (V1 mean −0.18 vs 0.02 for other hours, V3 0.67 vs 0.21, Amount 73.6 vs 94.0). Most of this "drift" is **daily seasonality, not a broken pipeline**. Two design consequences follow:

1. `hour` is tracked as **INFO** only, and the production reference should be **hour-matched** (compare tonight's 18:00–24:00 traffic against historical 18:00–24:00 traffic).
2. Score PSI climbs steadily (0.011 → 0.095) while PR-AUC falls. With only 3–25 frauds per window those PR-AUC values are noisy, but the trend is the reason to watch the label-based metric and not only feature PSI.

![Natural drift](../reports/figures/drift_test_period.png)

### Evidence 2: simulated incident

Three plausible production faults were injected into a copy of the test period (`--simulate-shift`):

| Injected fault | Detected as |
|---|---|
| Upstream encoder change: V14 + 1.5 | **ALERT**, PSI 2.23, KS D = 0.64 |
| Broken field: 20 % of V10 set to null | **ALERT** on missing-rate (0 % → 20 %), even though PSI on the non-null values is only 0.03 |
| Currency or pricing change: Amount × 2.5 | **WARN**, PSI 0.21. The test period's evening amounts are already lower than train, which partly offsets the shift. This is why the absolute mean (73 → 182) should also be charted. |

![Simulated incident](../reports/figures/drift_simulated.png)

The broken-field case shows why PSI alone is not enough: imputation hides the nulls from the distribution, so the dedicated missing-rate check is the one that fires.

### Retraining policy

| Trigger | Response |
|---|---|
| Missing-rate alert, or PSI alert on a **single** feature appearing abruptly | **Do not retrain.** Treat it as an upstream incident: fix the feed. Retraining on broken data would build the bug into the model and silence the alarm. |
| Several features drifting gradually, with score PSI ≥ 0.10 | Collect labels; retrain if label-based PR-AUC confirms decay |
| Rolling 30-day PR-AUC < 0.65, or Recall@P90 down more than 10 points | **Retrain** on the most recent 3 months with the same temporal split, re-tune the threshold on the latest month, and promote only if the new model beats the current one on the newest held-out window |
| Calendar | Re-tune the threshold monthly; retrain quarterly at minimum |

---

## 7. Limitations and next steps

* **Two days of data.** The validation and test sets hold only 55 and 52 frauds, so confidence intervals are wide and daily seasonality cannot be fully separated from drift. A production system would train on months of data.
* **Anonymised features.** PCA components block domain feature engineering (merchant risk, card velocity, geography). These usually matter more than model choice.
* **Probability calibration** is not adjusted. With `scale_pos_weight` > 1 the scores are rank-correct but inflated; isotonic calibration on validation would make `fraud_probability` interpretable as a real probability.
* **Single-region, single-instance service.** Model versioning is recorded in `metadata.json`, but a model registry with staged roll-out (shadow → canary → full) is the natural next step.

---

## 8. Reproducibility

```bash
pip install -r requirements.txt            # pinned versions; Python 3.12–3.14
# place creditcard.csv in data/
python run_pipeline.py                      # split → train → evaluate → drift → robustness → demo → benchmark → tests
```

* All randomness is seeded (`RANDOM_STATE = 42`).
* The training file hash (`292060831c0459f4`) and library versions are recorded in `artifacts/metadata.json`.
* 44 unit tests build their own small system on schema-identical synthetic data, so they run without the Kaggle file.
* GitHub Actions runs the tests and the full pipeline on Python 3.12 and 3.13, and checks that the Docker image serves the committed model.
