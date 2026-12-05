from src.config import PCA_COLS


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["fallback_loaded"]


def test_predict_contract(client, valid_payload):
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "t1"
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold"])
    assert body["degraded"] is False
    assert "x-process-time-ms" in r.headers and "x-request-id" in r.headers


def test_predict_missing_components_are_imputed(client, valid_payload):
    for c in PCA_COLS[:5]:
        valid_payload.pop(c)
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    assert r.json()["imputed_fields"] == PCA_COLS[:5]


def test_malformed_payload_returns_structured_422(client, valid_payload):
    valid_payload["Amount"] = "not-a-number"
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "invalid_payload"
    assert body["detail"][0]["loc"][-1] == "Amount"


def test_batch_endpoint_preserves_ids_and_order(client, valid_payload):
    txns = [dict(valid_payload, transaction_id=f"id{i}", Amount=float(i)) for i in range(5)]
    r = client.post("/predict/batch", json={"transactions": txns})
    assert r.status_code == 200
    assert [p["transaction_id"] for p in r.json()["predictions"]] == [f"id{i}" for i in range(5)]


def test_fallback_when_model_fails(client, valid_payload):
    svc = client.app.state.service
    svc.force_model_failure = True
    try:
        r = client.post("/predict", json=valid_payload)
        assert r.status_code == 200
        body = r.json()
        assert body["degraded"] is True and body["model_version"].endswith("+fallback")
    finally:
        svc.force_model_failure = False


def test_circuit_breaker_opens_after_repeated_failures(client, valid_payload):
    svc = client.app.state.service
    svc.force_model_failure = True
    try:
        for _ in range(svc.max_failures):
            client.post("/predict", json=valid_payload)
        assert client.get("/health").json()["status"] == "degraded"
    finally:
        svc.force_model_failure = False
        svc._open_until = 0.0
        svc._consecutive_failures = 0


def test_503_when_nothing_can_score(client, valid_payload):
    svc = client.app.state.service
    model, fb = svc.model, svc.fallback
    svc.model, svc.fallback = None, None
    try:
        r = client.post("/predict", json=valid_payload)
        assert r.status_code == 503 and r.headers.get("retry-after") == "30"
        assert client.get("/health").status_code == 503
    finally:
        svc.model, svc.fallback = model, fb


def test_metrics_endpoint(client, valid_payload):
    client.post("/predict", json=valid_payload)
    m = client.get("/metrics").json()
    assert m["requests"] >= 1 and "p95" in m["inference_latency_ms"]
