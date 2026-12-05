"""Drift monitoring: PSI + Kolmogorov-Smirnov per feature and on model scores.

Reference distributions are frozen at training time (artifacts/
reference_profile.json + reference_sample.csv). In production this job runs
daily on the logged inference traffic; here we run it on

  1. the held-out TEST period, cut into time windows (natural drift), and
  2. a SIMULATED shift scenario, to prove alerts fire.

    python -m src.monitoring.drift --current data/processed/test.csv --windows 4
    python -m src.monitoring.drift --current data/processed/test.csv --simulate-shift
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import (
    AMOUNT_COL,
    ARTIFACT_DIR,
    KS_PVALUE_ALERT,
    PCA_COLS,
    PSI_ALERT,
    PSI_WARN,
    RAW_FEATURES,
    REPORT_DIR,
    TARGET,
    TIME_COL,
)

logger = logging.getLogger(__name__)

MONITORED = [AMOUNT_COL, "hour", *PCA_COLS]
SCORE = "score"
EPS = 1e-4
KS_MIN_EFFECT = 0.10   # with large n every p-value is tiny -> also require effect size
MISSING_ALERT = 0.05   # absolute rise in missing-value rate that signals a broken feed
# Time-of-day is seasonal by construction: any window shorter than 24 h "drifts".
# It is tracked for information only; production compares like-for-like hours.
SEASONAL = {"hour"}


def to_monitoring_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out[AMOUNT_COL] = pd.to_numeric(df[AMOUNT_COL], errors="coerce")
    out["hour"] = (pd.to_numeric(df[TIME_COL], errors="coerce") % 86_400) / 3600.0
    for c in PCA_COLS:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    return out


# ------------------------------------------------------------------ PSI
def _bin_props(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    values = values[~np.isnan(values)]
    idx = np.searchsorted(edges[1:-1], values, side="right")
    counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    props = counts / max(counts.sum(), 1.0)
    return np.clip(props, EPS, None)


def psi(ref_props: np.ndarray, cur_props: np.ndarray) -> float:
    """Population Stability Index = sum((cur - ref) * ln(cur / ref))."""
    ref_props = np.clip(np.asarray(ref_props, float), EPS, None)
    cur_props = np.clip(np.asarray(cur_props, float), EPS, None)
    return float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))


def _feature_profile(values: np.ndarray, n_bins: int) -> dict:
    clean = values[~np.isnan(values)]
    edges = np.unique(np.quantile(clean, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return {
        "edges": [float(e) if np.isfinite(e) else str(e) for e in edges],
        "props": _bin_props(values, edges).tolist(),
        "mean": float(clean.mean()),
        "std": float(clean.std()),
        "missing_rate": float(np.isnan(values).mean()),
    }


def _edges(profile: dict) -> np.ndarray:
    return np.array([float(e) for e in profile["edges"]])


def build_reference_profile(train_df: pd.DataFrame, ref_scores: np.ndarray,
                            n_bins: int = 10) -> dict:
    mon = to_monitoring_frame(train_df)
    prof = {c: _feature_profile(mon[c].to_numpy(float), n_bins) for c in MONITORED}
    prof[SCORE] = _feature_profile(np.asarray(ref_scores, float), n_bins)
    return {"n_bins": n_bins, "features": prof,
            "thresholds": {"psi_warn": PSI_WARN, "psi_alert": PSI_ALERT,
                           "missing_rate_alert": MISSING_ALERT,
                           "ks_pvalue": KS_PVALUE_ALERT, "ks_min_effect": KS_MIN_EFFECT}}


def build_reference_sample(train_df: pd.DataFrame, ref_scores: np.ndarray,
                           n: int = 5000, seed: int = 0) -> pd.DataFrame:
    mon = to_monitoring_frame(train_df)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(mon), size=min(n, len(mon)), replace=False)
    sample = mon.iloc[idx].reset_index(drop=True)
    score_idx = rng.choice(len(ref_scores), size=min(n, len(ref_scores)), replace=False)
    sample[SCORE] = pd.Series(np.asarray(ref_scores)[score_idx])
    return sample


# ------------------------------------------------------------------ report
def _status(psi_val: float, ks_p: float, ks_d: float, missing_delta: float = 0.0) -> str:
    if missing_delta >= MISSING_ALERT:
        return "ALERT"
    if psi_val >= PSI_ALERT or (ks_p < KS_PVALUE_ALERT and ks_d >= 2 * KS_MIN_EFFECT):
        return "ALERT"
    if psi_val >= PSI_WARN or (ks_p < KS_PVALUE_ALERT and ks_d >= KS_MIN_EFFECT):
        return "WARN"
    return "OK"


def drift_report(profile: dict, ref_sample: pd.DataFrame,
                 current: pd.DataFrame, current_scores: np.ndarray | None) -> pd.DataFrame:
    mon = to_monitoring_frame(current)
    if current_scores is not None:
        mon[SCORE] = np.asarray(current_scores, float)
    rows = []
    for col, p in profile["features"].items():
        if col not in mon:
            continue
        cur = mon[col].to_numpy(float)
        cur_props = _bin_props(cur, _edges(p))
        psi_val = psi(p["props"], cur_props)
        ref_vals = ref_sample[col].dropna().to_numpy()
        cur_vals = cur[~np.isnan(cur)]
        ks = ks_2samp(ref_vals, cur_vals) if len(cur_vals) else None
        ks_d = float(ks.statistic) if ks else float("nan")
        ks_p = float(ks.pvalue) if ks else float("nan")
        rows.append({
            "feature": col,
            "psi": round(psi_val, 4),
            "ks_stat": round(ks_d, 4),
            "ks_pvalue": ks_p,
            "ref_mean": round(p["mean"], 4),
            "cur_mean": round(float(np.nanmean(cur)), 4) if len(cur_vals) else None,
            "ref_missing": round(p["missing_rate"], 4),
            "cur_missing": round(float(np.isnan(cur).mean()), 4),
            "status": ("INFO" if col in SEASONAL else
                       _status(psi_val, ks_p, ks_d,
                               float(np.isnan(cur).mean()) - p["missing_rate"])),
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def simulate_shift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Plausible production incidents injected into a copy of the data."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out[AMOUNT_COL] = out[AMOUNT_COL] * 2.5                 # pricing / currency change
    out["V14"] = out["V14"] + 1.5                           # upstream encoder change
    mask = rng.random(len(out)) < 0.20                      # broken upstream field
    out.loc[mask, "V10"] = np.nan
    return out


# ------------------------------------------------------------------ CLI
def _load(artifact_dir: Path):
    profile = json.loads((artifact_dir / "reference_profile.json").read_text())
    ref_sample = pd.read_csv(artifact_dir / "reference_sample.csv")
    model = joblib.load(artifact_dir / "model.joblib")
    return profile, ref_sample, model


def _plot(table: pd.DataFrame, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rank = table["status"].map({"ALERT": 0, "WARN": 1, "OK": 2, "INFO": 3})
    top = (table.assign(_r=rank).sort_values(["_r", "psi"], ascending=[True, False])
           .loc[lambda d: ~d.feature.isin(SEASONAL)].head(12).iloc[::-1].copy())
    jump = (top["cur_missing"] - top["ref_missing"]).fillna(0)
    top["feature"] = [f"{f} (missing +{j:.0%})" if j >= MISSING_ALERT else f
                      for f, j in zip(top["feature"], jump)]
    colors = top["status"].map({"OK": "#2a7f62", "WARN": "#d39b1f", "ALERT": "#c0392b",
                                "INFO": "#9a9a9a"})
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top["feature"], top["psi"], color=colors)
    ax.axvline(PSI_WARN, ls="--", c="#d39b1f", lw=1, label=f"warn {PSI_WARN}")
    ax.axvline(PSI_ALERT, ls="--", c="#c0392b", lw=1, label=f"alert {PSI_ALERT}")
    ax.set_xlabel("PSI vs training reference")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(current_path: Path, artifact_dir: Path = ARTIFACT_DIR,
        report_dir: Path = REPORT_DIR, windows: int = 4,
        simulate: bool = False) -> dict:
    profile, ref_sample, model = _load(artifact_dir)
    current = (pd.read_json(current_path, lines=True) if str(current_path).endswith(".jsonl")
               else pd.read_csv(current_path))
    results: dict = {}

    # 1) natural drift: windows over the (chronological) current file
    if windows > 1:
        current = current.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
        win_rows = []
        bounds = np.linspace(0, len(current), windows + 1).astype(int)
        for i in range(windows):
            chunk = current.iloc[bounds[i]:bounds[i + 1]]
            scores = model.predict_proba(chunk[RAW_FEATURES])[:, 1]
            t = drift_report(profile, ref_sample, chunk, scores)
            row = {"window": i + 1, "rows": len(chunk),
                   "max_feature_psi": float(t[~t.feature.isin([SCORE, *SEASONAL])]["psi"].max()),
                   "score_psi": float(t.loc[t.feature == SCORE, "psi"].iloc[0]),
                   "n_warn": int((t.status == "WARN").sum()),
                   "n_alert": int((t.status == "ALERT").sum())}
            if TARGET in chunk and chunk[TARGET].nunique() == 2:
                from sklearn.metrics import average_precision_score
                row["pr_auc"] = round(float(average_precision_score(chunk[TARGET], scores)), 4)
                row["frauds"] = int(chunk[TARGET].sum())
            win_rows.append(row)
        results["windows"] = win_rows

    # 2) full-period report
    scores = model.predict_proba(current[RAW_FEATURES])[:, 1]
    table = drift_report(profile, ref_sample, current, scores)
    results["current_period"] = table.to_dict(orient="records")
    _plot(table, "Feature drift: test period vs train", report_dir / "figures" / "drift_test_period.png")

    # 3) simulated incident
    if simulate:
        shifted = simulate_shift(current)
        s_scores = model.predict_proba(shifted[RAW_FEATURES])[:, 1]
        s_table = drift_report(profile, ref_sample, shifted, s_scores)
        results["simulated_shift"] = s_table.to_dict(orient="records")
        _plot(s_table, "Feature drift: simulated incident", report_dir / "figures" / "drift_simulated.png")

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "drift_report.json").write_text(json.dumps(results, indent=2, default=float))
    logger.info("Top drift (current period):\n%s", table.head(8).to_string(index=False))
    if simulate:
        logger.info("Top drift (simulated):\n%s",
                    pd.DataFrame(results["simulated_shift"]).head(8).to_string(index=False))
    if "windows" in results:
        logger.info("Windows:\n%s", pd.DataFrame(results["windows"]).to_string(index=False))
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current", type=Path, required=True,
                   help="CSV of recent traffic, or the API prediction log (.jsonl)")
    p.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--simulate-shift", action="store_true")
    a = p.parse_args()
    run(a.current, a.artifact_dir, windows=a.windows, simulate=a.simulate_shift)


if __name__ == "__main__":
    main()
