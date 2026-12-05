"""Pydantic v2 input/output contracts for the fraud-scoring API.

Design choices
* ``extra="forbid"``      unknown fields -> 422 (catches client typos / schema drift)
* ``allow_inf_nan=False`` NaN / +-inf in JSON -> 422
* Hard bounds reject physically impossible values (negative amounts, |V| > 1000).
  Values inside the bounds but outside the training range are still scored;
  the model pipeline winsorises them to train quantiles.
* V1..V28 are Optional: a missing component is imputed with the TRAIN median,
  so a partially degraded upstream feed still gets a score.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import PCA_COLS

MAX_BATCH = 1000
V_BOUND = 1000.0

_COMMON = ConfigDict(extra="forbid", allow_inf_nan=False, populate_by_name=True)

_pca_fields = {
    col: (Optional[float], Field(default=None, ge=-V_BOUND, le=V_BOUND,
                                 description=f"PCA component {col}"))
    for col in PCA_COLS
}

Transaction = create_model(  # type: ignore[call-overload]
    "Transaction",
    __config__=_COMMON,
    transaction_id=(str, Field(..., min_length=1, max_length=64,
                               pattern=r"^[A-Za-z0-9_\-:.]+$",
                               description="Caller-supplied unique id, echoed back")),
    Time=(float, Field(..., ge=0, le=1e9, description="Seconds since reference start")),
    Amount=(float, Field(..., ge=0, le=1e7, description="Transaction amount")),
    **_pca_fields,
)
Transaction.__doc__ = "One card transaction to score."
Transaction.model_config["json_schema_extra"] = {
    "example": {"transaction_id": "txn_0000001", "Time": 40000.0, "Amount": 149.62,
                **{c: 0.0 for c in PCA_COLS}}
}
Transaction.model_rebuild(force=True)


class BatchRequest(BaseModel):
    model_config = _COMMON
    transactions: list[Transaction] = Field(..., min_length=1, max_length=MAX_BATCH)  # type: ignore[valid-type]


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(..., ge=0, le=1)
    is_fraud: bool
    threshold: float
    model_version: str
    degraded: bool = Field(False, description="True if the fallback heuristic produced the score")
    imputed_fields: list[str] = Field(default_factory=list)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    n: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str                    # "ok" | "degraded" | "down"
    model_loaded: bool
    fallback_loaded: bool
    model_version: Optional[str]
    uptime_s: float


class ErrorResponse(BaseModel):
    error: str
    detail: object | None = None
