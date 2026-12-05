"""Empirical latency / throughput profiling.

Three experiments:
  api       fire N requests at a running FastAPI server at several concurrency
            levels -> client-side p50/p95/p99 latency, req/s, error rate;
            plus /predict/batch at several payload sizes -> records/sec
  inprocess model-only latency (no HTTP) to separate model cost from web overhead
  batch     the batch CLI over a CSV -> records/sec

    python -m src.serving.benchmark --spawn                 # starts its own server
    python -m src.serving.benchmark --url http://127.0.0.1:8000 --n 2000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.config import ARTIFACT_DIR, FIGURE_DIR, ID_COL, PROCESSED_DIR, RAW_FEATURES, REPORT_DIR

logger = logging.getLogger("fraud.bench")


def _pct(arr) -> dict:
    a = np.asarray(arr, float)
    return {"n": int(len(a)), "mean_ms": round(float(a.mean()), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def load_payloads(n: int, path: Path = PROCESSED_DIR / "test.csv", seed: int = 0) -> list[dict]:
    df = pd.read_csv(path)
    df = df.sample(n=n, replace=n > len(df), random_state=seed)
    cols = [ID_COL, *RAW_FEATURES]
    return [{k: (float(v) if k != ID_COL else str(v)) for k, v in r.items()}
            for r in df[cols].to_dict(orient="records")]


# ------------------------------------------------------------------ API
async def _fire(url: str, payloads: list[dict], concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    lat, codes = [], []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, timeout=10.0, limits=limits) as client:
        for p in payloads[:20]:                                   # warm-up (not recorded)
            await client.post("/predict", json=p)

        async def one(p):
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post("/predict", json=p)
                    codes.append(r.status_code)
                except httpx.HTTPError:
                    codes.append(-1)
                lat.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        await asyncio.gather(*(one(p) for p in payloads))
        wall = time.perf_counter() - t0
    codes = np.array(codes)
    return {"concurrency": concurrency, **_pct(lat),
            "throughput_rps": round(len(payloads) / wall, 1),
            "error_rate": round(float((codes != 200).mean()), 4),
            "_raw": lat}


def bench_api(url: str, n: int, concurrencies: list[int], batch_sizes: list[int]) -> dict:
    payloads = load_payloads(n)
    single = [asyncio.run(_fire(url, payloads, c)) for c in concurrencies]
    for s in single:
        logger.info("c=%-3d p50=%.2f p95=%.2f p99=%.2f ms  %.0f req/s  err=%.2f%%",
                    s["concurrency"], s["p50_ms"], s["p95_ms"], s["p99_ms"],
                    s["throughput_rps"], 100 * s["error_rate"])
    batch = []
    with httpx.Client(base_url=url, timeout=60.0) as client:
        for size in batch_sizes:
            body = {"transactions": load_payloads(size, seed=size)}
            client.post("/predict/batch", json=body)              # warm-up
            lat = []
            for _ in range(20):
                t0 = time.perf_counter()
                r = client.post("/predict/batch", json=body)
                r.raise_for_status()
                lat.append((time.perf_counter() - t0) * 1000)
            st = _pct(lat)
            batch.append({"batch_size": size, **st,
                          "records_per_sec": round(size / (st["p50_ms"] / 1000), 1)})
            logger.info("batch=%-5d p50=%.2f ms -> %.0f records/s",
                        size, st["p50_ms"], batch[-1]["records_per_sec"])
    return {"single": single, "batch_endpoint": batch}


# ------------------------------------------------------------------ in-process
def bench_inprocess(n: int) -> dict:
    from src.serving.model_service import FraudService

    svc = FraudService(ARTIFACT_DIR)
    payloads = load_payloads(n)
    for p in payloads[:20]:
        svc.score([p])
    lat = []
    for p in payloads:
        t0 = time.perf_counter()
        svc.score([p])
        lat.append((time.perf_counter() - t0) * 1000)
    res = {"single_record": _pct(lat)}
    logger.info("in-process single record p50=%.3f p95=%.3f p99=%.3f ms",
                res["single_record"]["p50_ms"], res["single_record"]["p95_ms"],
                res["single_record"]["p99_ms"])
    return res


def bench_batch_cli(path: Path) -> dict:
    from src.serving.predict_batch import score_file

    out = REPORT_DIR / "bench_batch_scores.csv"
    s = score_file(path, out)
    out.unlink(missing_ok=True)
    return s


# ------------------------------------------------------------------ server mgmt
def spawn_server(port: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.serving.app:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        env={**os.environ, "LOG_LEVEL": "WARNING"})
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    proc.terminate()
    raise RuntimeError("server did not become healthy")


def plot_latency(single: list[dict], path: Path) -> None:
    from src.plotting import INK_2, plt, save, style_axes

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colors = ["#257de0", "#f47230", "#00b894"]
    for s, c in zip(single, colors):
        raw = np.asarray(s["_raw"])
        ax.hist(raw, bins=np.linspace(0, np.percentile(raw, 99.5), 60), color=c,
                alpha=0.6, label=f"concurrency {s['concurrency']} (p95 {s['p95_ms']:.1f} ms)")
    ax.set_xlabel("Client-side latency per /predict request (ms)", color=INK_2)
    ax.set_ylabel("Requests", color=INK_2)
    style_axes(ax, "API latency distribution")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, path)


def to_markdown(res: dict) -> str:
    lines = ["## /predict (single transaction)", "",
             "| concurrency | n | p50 ms | p95 ms | p99 ms | max ms | req/s | error rate |",
             "|---|---|---|---|---|---|---|---|"]
    for s in res["api"]["single"]:
        lines.append(f"| {s['concurrency']} | {s['n']} | {s['p50_ms']} | {s['p95_ms']} | "
                     f"{s['p99_ms']} | {s['max_ms']} | {s['throughput_rps']} | {s['error_rate']} |")
    lines += ["", "## /predict/batch", "",
              "| batch size | p50 ms | p95 ms | p99 ms | records/s (at p50) |",
              "|---|---|---|---|---|"]
    for b in res["api"]["batch_endpoint"]:
        lines.append(f"| {b['batch_size']} | {b['p50_ms']} | {b['p95_ms']} | "
                     f"{b['p99_ms']} | {b['records_per_sec']} |")
    ip = res["inprocess"]["single_record"]
    lines += ["", "## In-process model call (no HTTP)", "",
              f"p50 {ip['p50_ms']} ms, p95 {ip['p95_ms']} ms, p99 {ip['p99_ms']} ms (n={ip['n']})"]
    if res.get("batch_cli"):
        b = res["batch_cli"]
        lines += ["", "## Batch CLI", "",
                  f"{b['rows']} rows in {b['seconds']} s -> {b['records_per_sec']} records/s"]
    lines += ["", f"Machine: {res['machine']}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--spawn", action="store_true", help="start a uvicorn server for the run")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--n", type=int, default=1000, help="requests per concurrency level")
    p.add_argument("--concurrency", default="1,8,32")
    p.add_argument("--batch-sizes", default="1,100,1000")
    p.add_argument("--batch-file", type=Path, default=PROCESSED_DIR / "test.csv")
    a = p.parse_args()

    proc = None
    url = a.url
    if a.spawn:
        proc = spawn_server(a.port)
        url = f"http://127.0.0.1:{a.port}"
    try:
        api = bench_api(url, a.n, [int(c) for c in a.concurrency.split(",")],
                        [int(b) for b in a.batch_sizes.split(",")])
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)

    res = {
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs, "
                   f"Python {platform.python_version()}",
        "api": api,
        "inprocess": bench_inprocess(a.n),
        "batch_cli": bench_batch_cli(a.batch_file) if a.batch_file.exists() else None,
    }
    plot_latency(api["single"], FIGURE_DIR / "latency_hist.png")
    for s in api["single"]:
        s.pop("_raw")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(res, indent=2))
    (REPORT_DIR / "benchmark.md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
