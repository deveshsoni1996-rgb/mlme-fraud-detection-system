"""One command to reproduce every number and figure in the report.

    python run_pipeline.py            # full run (~5 min on a laptop)
    python run_pipeline.py --fast     # quick smoke run (small model search)

Steps: split -> train -> evaluate -> drift -> robustness -> demo -> benchmark -> tests
Works the same on Windows, macOS and Linux (no make/bash needed).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time


def step(name: str, args: list[str]) -> None:
    print(f"\n=== {name} ===", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, *args], check=True)
    print(f"--- {name} done in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true")
    p.add_argument("--input", default="data/creditcard.csv")
    a = p.parse_args()

    step("1. ingest + temporal split + leakage audit",
         ["-m", "src.data_pipeline", "--input", a.input])
    step("2. train baselines + LightGBM", ["-m", "src.train", *(["--fast"] if a.fast else [])])
    step("3. one-time test evaluation + figures", ["-m", "src.evaluate"])
    step("4. drift monitoring (test windows + simulated incident)",
         ["-m", "src.monitoring.drift", "--current", "data/processed/test.csv",
          "--simulate-shift"])
    step("5. robustness / edge cases", ["-m", "src.serving.robustness"])
    step("6. record a live API session", ["scripts/capture_demo.py"])
    step("7. latency + throughput benchmark",
         ["-m", "src.serving.benchmark", "--spawn", "--n", "300" if a.fast else "1000"])
    step("8. unit tests", ["-m", "pytest", "-q"])
    print("\nAll done. Results in reports/ and reports/figures/")


if __name__ == "__main__":
    main()
