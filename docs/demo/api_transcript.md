# Recorded API session

Recorded 2026-12-05 17:52 by `scripts/capture_demo.py` against the committed model in `artifacts/`. Every response below is real service output.

Model version: `fraud-lgbm-20261205115519`, decision threshold: `0.23`

## 1. Health check: is the model loaded?

```bash
curl -s http://127.0.0.1:8000/health
```

HTTP **200** · server time 1.097 ms

```json
{
  "status": "ok",
  "model_loaded": true,
  "fallback_loaded": true,
  "model_version": "fraud-lgbm-20261205115519",
  "uptime_s": 0.1
}
```

## 2. Score an ordinary transaction

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' -d '{"transaction_id":"txn_demo_001","Time":40000.0,"Amount":49.99,"V1":0.0,"V2":0.0,"V3":0.0,"V4":0.0,"V5":0.0,"V6":0.0,"V7":0.0,"V8":0.0,"V9":0.0,"V10":...}'
```

HTTP **200** · server time 3.491 ms

```json
{
  "transaction_id": "txn_demo_001",
  "fraud_probability": 2e-06,
  "is_fraud": false,
  "threshold": 0.23,
  "model_version": "fraud-lgbm-20261205115519",
  "degraded": false,
  "imputed_fields": []
}
```

## 3. Score a transaction with a typical fraud signature

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' -d '{"transaction_id":"txn_demo_002","Time":40000.0,"Amount":1.0,"V1":0.0,"V2":0.0,"V3":-7.0,"V4":5.5,"V5":0.0,"V6":0.0,"V7":-5.0,"V8":0.0,"V9":0.0,"V10":...}'
```

HTTP **200** · server time 3.239 ms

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

## 4. Partial payload: 26 of 28 components missing (imputed with train medians)

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' -d '{"transaction_id":"txn_demo_003","Time":52000.0,"Amount":12.5,"V14":-0.4,"V12":0.3}'
```

HTTP **200** · server time 3.021 ms

```json
{
  "transaction_id": "txn_demo_003",
  "fraud_probability": 4e-06,
  "is_fraud": false,
  "threshold": 0.23,
  "model_version": "fraud-lgbm-20261205115519",
  "degraded": false,
  "imputed_fields": [
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
    "V7",
    "V8",
    "V9",
    "V10",
    "V11",
    "V13",
    "V15",
    "V16",
    "V17",
    "V18",
    "V19",
    "V20",
    "V21",
    "V22",
    "V23",
    "V24",
    "V25",
    "V26",
    "V27",
    "V28"
  ]
}
```

## 5. Batch endpoint: three transactions in one call

```bash
curl -s -X POST http://127.0.0.1:8000/predict/batch \
  -H 'Content-Type: application/json' -d '{"transactions":[{"transaction_id":"txn_demo_001","Time":40000.0,"Amount":49.99,"V1":0.0,"V2":0.0,"V3":0.0,"V4":0.0,"V5":0.0,"V6":0.0,"V7":0.0,"V8":0....}'
```

HTTP **200** · server time 2.819 ms

```json
{
  "predictions": [
    {
      "transaction_id": "txn_demo_001",
      "fraud_probability": 2e-06,
      "is_fraud": false,
      "threshold": 0.23,
      "model_version": "fraud-lgbm-20261205115519",
      "degraded": false,
      "imputed_fields": []
    },
    {
      "transaction_id": "txn_demo_002",
      "fraud_probability": 0.999997,
      "is_fraud": true,
      "threshold": 0.23,
      "model_version": "fraud-lgbm-20261205115519",
      "degraded": false,
      "imputed_fields": []
    },
    {
      "transaction_id": "txn_demo_003",
      "fraud_probability": 4e-06,
      "is_fraud": false,
      "threshold": 0.23,
      "model_version": "fraud-lgbm-20261205115519",
      "degraded": false,
      "imputed_fields": [
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
        "V7",
        "V8",
        "V9",
        "V10",
        "V11",
        "V13",
        "V15",
        "V16",
        "V17",
        "V18",
        "V19",
        "V20",
        "V21",
        "V22",
        "V23",
        "V24",
        "V25",
        "V26",
        "V27",
        "V28"
      ]
    }
  ],
  "n": 3,
  "latency_ms": 1.858
}
```

## 6. Malformed payload: negative amount and an unknown field -> 422

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' -d '{"transaction_id":"txn_demo_001","Time":40000.0,"Amount":-10,"V1":0.0,"V2":0.0,"V3":0.0,"V4":0.0,"V5":0.0,"V6":0.0,"V7":0.0,"V8":0.0,"V9":0.0,"V10":0....}'
```

HTTP **422** · server time 0.535 ms

```json
{
  "error": "invalid_payload",
  "detail": [
    {
      "loc": [
        "body",
        "Amount"
      ],
      "msg": "Input should be greater than or equal to 0",
      "type": "greater_than_equal"
    },
    {
      "loc": [
        "body",
        "card_number"
      ],
      "msg": "Extra inputs are not permitted",
      "type": "extra_forbidden"
    }
  ]
}
```

## 7. Primary model fails -> fallback heuristic answers

The LightGBM call is made to raise (fault injection). The service still answers, using the pure-Python fallback, and flags the response.

HTTP **200**

```json
{
  "transaction_id": "txn_demo_002",
  "fraud_probability": 1.0,
  "is_fraud": true,
  "threshold": 0.984287,
  "model_version": "fraud-lgbm-20261205115519+fallback",
  "degraded": true,
  "imputed_fields": []
}
```

## 8. Operational metrics after this session

```json
{
  "requests": 5,
  "records": 7,
  "degraded_records": 1,
  "model_errors": 1,
  "unavailable": 0,
  "status": "ok",
  "model_version": "fraud-lgbm-20261205115519",
  "uptime_s": 0.1,
  "inference_latency_ms": {
    "p50": 2.346,
    "p95": 2.772,
    "p99": 2.846,
    "window": 5
  }
}
```
