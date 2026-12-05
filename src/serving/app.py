"""FastAPI online scoring service.

Start:
    uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
    MODEL_DIR=artifacts uvicorn src.serving.app:app --workers 2

Endpoints:
    GET  /health          liveness + readiness (model / fallback loaded?)
    GET  /metrics         request counters + rolling inference-latency percentiles
    POST /predict         score one transaction
    POST /predict/batch   score up to 1000 transactions in one call
    GET  /docs            interactive OpenAPI docs
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.config import ARTIFACT_DIR
from src.serving.model_service import FraudService, ScoringUnavailable
from src.serving.schemas import (
    BatchRequest,
    BatchResponse,
    ErrorResponse,
    HealthResponse,
    Prediction,
    Transaction,
)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("fraud.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model is loaded ONCE at start-up - never per request.
    app.state.service = FraudService(Path(os.getenv("MODEL_DIR", ARTIFACT_DIR)))
    yield


app = FastAPI(title="Fraud Scoring Service", version="1.0.0", lifespan=lifespan)


def _service(request: Request) -> FraudService:
    return request.app.state.service


# ------------------------------------------------------------------ middleware
@app.middleware("http")
async def timing_and_request_id(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = rid
    response.headers["x-process-time-ms"] = f"{ms:.3f}"
    if request.url.path.startswith("/predict"):
        logger.info("rid=%s path=%s status=%s ms=%.2f",
                    rid, request.url.path, response.status_code, ms)
    return response


# ------------------------------------------------------------------ errors
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422,
                        content=ErrorResponse(error="invalid_payload",
                                              detail=errors).model_dump())


@app.exception_handler(ScoringUnavailable)
async def unavailable_handler(request: Request, exc: ScoringUnavailable):
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        headers={"Retry-After": "30"},
                        content=ErrorResponse(error="scoring_unavailable",
                                              detail=str(exc)).model_dump())


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error")
    return JSONResponse(status_code=500,
                        content=ErrorResponse(error="internal_error").model_dump())


# ------------------------------------------------------------------ routes
@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    svc = _service(request)
    body = HealthResponse(status=svc.status, model_loaded=svc.model is not None,
                          fallback_loaded=svc.fallback is not None,
                          model_version=svc.model_version,
                          uptime_s=round(time.time() - svc.started, 1))
    code = 200 if body.status != "down" else 503
    return JSONResponse(status_code=code, content=body.model_dump())


@app.get("/metrics")
def metrics(request: Request):
    return _service(request).metrics()


@app.post("/predict", response_model=Prediction,
          responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
def predict(txn: Transaction, request: Request):  # type: ignore[valid-type]
    return _service(request).score([txn.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchResponse,
          responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
def predict_batch(batch: BatchRequest, request: Request):
    t0 = time.perf_counter()
    preds = _service(request).score([t.model_dump() for t in batch.transactions])
    return {"predictions": preds, "n": len(preds),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}
