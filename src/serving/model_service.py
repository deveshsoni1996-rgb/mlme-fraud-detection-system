"""Model loading + scoring, decoupled from the web framework.

The same ``FraudService`` is used by the FastAPI app, the batch CLI, the
benchmark and the tests, so all of them share one inference code path.

Reliability ladder (graceful degradation):
  1. primary LightGBM pipeline
  2. pure-Python fallback heuristic   -> response flagged ``degraded=true``
  3. neither available                -> ScoringUnavailable -> HTTP 503
A simple circuit breaker skips the primary model for ``cooldown_s`` seconds
after ``max_failures`` consecutive errors, so a broken model does not add
latency to every request.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACT_DIR, PCA_COLS, RAW_FEATURES
from src.serving.fallback import FallbackScorer

logger = logging.getLogger("fraud.service")


class ScoringUnavailable(RuntimeError):
    """Raised when neither the model nor the fallback can produce a score."""


class FraudService:
    def __init__(self, artifact_dir: Path | str = ARTIFACT_DIR,
                 max_failures: int = 3, cooldown_s: float = 30.0):
        self.artifact_dir = Path(artifact_dir)
        self.model = None
        self.fallback: FallbackScorer | None = None
        self.metadata: dict = {}
        self.threshold = 0.5
        self.max_failures = max_failures
        self.cooldown_s = cooldown_s
        self._consecutive_failures = 0
        self._open_until = 0.0
        self.force_model_failure = os.getenv("FORCE_MODEL_FAILURE") == "1"  # chaos testing
        # Optional prediction log (JSON lines) - the input to the daily drift job.
        # Off by default so benchmarks measure pure scoring latency.
        self.log_path = Path(os.environ["PREDICTION_LOG"]) if os.getenv("PREDICTION_LOG") else None
        self.started = time.time()
        self.stats = {"requests": 0, "records": 0, "degraded_records": 0,
                      "model_errors": 0, "unavailable": 0}
        self.latencies_ms: deque[float] = deque(maxlen=5000)
        self.load()

    # -------------------------------------------------------------- loading
    def load(self) -> None:
        try:
            self.metadata = json.loads((self.artifact_dir / "metadata.json").read_text())
            self.threshold = float(self.metadata["decision_threshold"])
            self.model = joblib.load(self.artifact_dir / "model.joblib")
            # One thread per request: avoids thread-pool spin-up on tiny inputs
            # and oversubscription under concurrency. Scale out with workers.
            clf = getattr(self.model, "named_steps", {}).get("clf")
            if clf is not None and hasattr(clf, "n_jobs"):
                clf.set_params(n_jobs=1)
            # warm-up: first call pays lazy-init costs, not the first user
            self.model.predict_proba(pd.DataFrame([{c: 0.0 for c in RAW_FEATURES}]))
            logger.info("Loaded model %s (threshold=%.4f)",
                        self.metadata.get("model_version"), self.threshold)
        except Exception:  # noqa: BLE001 - we want to keep serving via fallback
            logger.exception("Primary model failed to load - serving in degraded mode")
            self.model = None
        try:
            self.fallback = FallbackScorer.load(self.artifact_dir / "fallback.json")
        except Exception:  # noqa: BLE001
            logger.exception("Fallback scorer failed to load")
            self.fallback = None

    @property
    def model_version(self) -> str | None:
        return self.metadata.get("model_version")

    @property
    def status(self) -> str:
        if self.model is not None and time.time() >= self._open_until:
            return "ok"
        return "degraded" if self.fallback is not None else "down"

    # -------------------------------------------------------------- scoring
    def _primary(self, X: pd.DataFrame) -> np.ndarray:
        if self.force_model_failure:
            raise RuntimeError("forced model failure (FORCE_MODEL_FAILURE=1)")
        proba = self.model.predict_proba(X)[:, 1]
        if not np.all(np.isfinite(proba)):
            raise ValueError("model returned non-finite probabilities")
        return proba

    def score_frame(self, X: pd.DataFrame) -> tuple[np.ndarray, float, bool]:
        """Vectorised scoring of a DataFrame with RAW_FEATURES columns.

        Returns (probabilities, threshold used, degraded flag)."""
        X = X.reindex(columns=RAW_FEATURES)
        use_primary = self.model is not None and time.time() >= self._open_until
        if use_primary:
            try:
                proba = self._primary(X)
                self._consecutive_failures = 0
                return proba, self.threshold, False
            except Exception:  # noqa: BLE001
                self.stats["model_errors"] += 1
                self._consecutive_failures += 1
                logger.exception("Primary model scoring failed")
                if self._consecutive_failures >= self.max_failures:
                    self._open_until = time.time() + self.cooldown_s
                    logger.error("Circuit opened for %.0fs", self.cooldown_s)

        if self.fallback is None:
            self.stats["unavailable"] += 1
            raise ScoringUnavailable("model and fallback both unavailable")
        records = X.astype(object).where(X.notna(), None).to_dict(orient="records")
        self.stats["degraded_records"] += len(records)
        return np.asarray(self.fallback.predict_proba(records)), self.fallback.threshold, True

    def score(self, records: list[dict]) -> list[dict]:
        """Score already-validated records. Returns one dict per record."""
        t0 = time.perf_counter()
        self.stats["requests"] += 1
        self.stats["records"] += len(records)
        X = pd.DataFrame.from_records(records, columns=RAW_FEATURES).astype("float64")
        proba, threshold, degraded = self.score_frame(X)

        version = self.model_version or "unknown"
        out = []
        for rec, p in zip(records, proba):
            imputed = [c for c in PCA_COLS if rec.get(c) is None
                       or (isinstance(rec.get(c), float) and math.isnan(rec[c]))]
            out.append({
                "transaction_id": str(rec.get("transaction_id", "")),
                "fraud_probability": round(float(p), 6),
                "is_fraud": bool(p >= threshold),
                "threshold": round(float(threshold), 6),
                "model_version": version if not degraded else f"{version}+fallback",
                "degraded": degraded,
                "imputed_fields": imputed,
            })
        ms = (time.perf_counter() - t0) * 1000
        self.latencies_ms.append(ms)
        if self.log_path is not None:
            self._log(records, out, ms)
        return out

    def _log(self, records: list[dict], preds: list[dict], ms: float) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            ts = time.time()
            with open(self.log_path, "a", encoding="utf-8") as f:
                for rec, pred in zip(records, preds):
                    row = {k: rec.get(k) for k in RAW_FEATURES}
                    row.update(transaction_id=pred["transaction_id"], ts=ts,
                               score=pred["fraud_probability"], degraded=pred["degraded"],
                               latency_ms=round(ms, 3), model_version=pred["model_version"])
                    f.write(json.dumps(row) + "\n")
        except OSError:  # logging must never break scoring
            logger.exception("Prediction log write failed")

    # -------------------------------------------------------------- metrics
    def metrics(self) -> dict:
        lat = np.array(self.latencies_ms) if self.latencies_ms else np.array([0.0])
        return {
            **self.stats,
            "status": self.status,
            "model_version": self.model_version,
            "uptime_s": round(time.time() - self.started, 1),
            "inference_latency_ms": {
                "p50": round(float(np.percentile(lat, 50)), 3),
                "p95": round(float(np.percentile(lat, 95)), 3),
                "p99": round(float(np.percentile(lat, 99)), 3),
                "window": int(len(self.latencies_ms)),
            },
        }
