#!/usr/bin/env python3
"""M3 — Single-period forecast-to-decision (newsvendor) evaluation.

Retrospective decision-quality experiment using frozen M1 / M1.1 predictions.
Not a dynamic inventory simulation and not an evaluation of the M2 LP.

Economic assumptions (synthetic, fixed before evaluation):
  co = 1, cu = 9  →  tau = cu/(cu+co) = 0.9
  C(Q,D) = co*max(Q-D,0) + cu*max(D-Q,0)
         = (co+cu) * pinball_tau(D, Q)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "m3_newsvendor_backtest"
M1_DIR = ROOT / "reports" / "m1_embargo_v1"
M11_DIR = ROOT / "reports" / "m1_1_sensitivity"
WEEKLY_PATH = ROOT / "data" / "processed" / "m5_weekly.parquet"

CO = 1.0
CU = 9.0
TAU = CU / (CO + CU)  # 0.9
LOOKBACK = 52
KEY = ["store_id", "item_id", "week_start_date"]
EVAL_KEY = ["store_id", "item_id", "week_start_date", "target_date"]

POLICIES = [
    "P1_persistence",
    "P2_seasonal_naive",
    "P3_empirical_p90",
    "P4_lgbm_q50_C",
    "P5_lgbm_q90_A",
    "P6_lgbm_q90_C",
]


def pinball_loss(y: np.ndarray, q: np.ndarray, tau: float = TAU) -> np.ndarray:
    """Pinball loss at level tau: tau*(y-q)_+ + (1-tau)*(q-y)_+."""
    err = y - q
    return np.where(err >= 0, tau * err, (tau - 1.0) * err)


def newsvendor_cost(q: np.ndarray, d: np.ndarray, co: float = CO, cu: float = CU) -> Dict[str, np.ndarray]:
    excess = np.maximum(q - d, 0.0)
    lost = np.maximum(d - q, 0.0)
    fulfilled = np.minimum(q, d)
    overage = co * excess
    underage = cu * lost
    total = overage + underage
    return {
        "Q": q,
        "D": d,
        "fulfilled": fulfilled,
        "excess": excess,
        "lost_sales": lost,
        "overage_cost": overage,
        "underage_cost": underage,
        "total_cost": total,
    }


def inverted_cdf_quantile(x: np.ndarray, q: float = 0.9) -> float:
    """Inverse empirical CDF quantile (NumPy 'inverted_cdf')."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    return float(np.quantile(x, q, method="inverted_cdf"))


def load_manifest() -> pd.DataFrame:
    return pd.read_parquet(M1_DIR / "series_manifest.parquet")


def load_weekly_for_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Load weekly sales for the frozen 1,200 series only."""
    pairs = manifest[["store_id", "item_id"]].drop_duplicates()
    # Read needed columns; filter in pandas (parquet predicate pushdown optional)
    cols = ["store_id", "item_id", "week_start_date", "weekly_sales", "wm_yr_wk"]
    weekly = pd.read_parquet(WEEKLY_PATH, columns=cols)
    weekly["week_start_date"] = pd.to_datetime(weekly["week_start_date"])
    weekly = weekly.merge(pairs, on=["store_id", "item_id"], how="inner")
    weekly["weekly_sales"] = pd.to_numeric(weekly["weekly_sales"], errors="coerce").fillna(0.0)
    return weekly.sort_values(["store_id", "item_id", "week_start_date"]).reset_index(drop=True)


def compute_empirical_p90(
    weekly: pd.DataFrame,
    origins: pd.DataFrame,
    lookback: int = LOOKBACK,
) -> pd.Series:
    """Empirical P90 of last `lookback` weeks ending at/including origin week.

    Uses only observations with week_start_date <= origin week_start_date.
    """
    # Precompute rolling inverted-CDF P90 on the full history panel
    records = []
    for (store, item), g in weekly.groupby(["store_id", "item_id"], sort=False, observed=True):
        sales = g["weekly_sales"].to_numpy(dtype=float)
        dates = g["week_start_date"].to_numpy()
        n = len(sales)
        p90 = np.empty(n, dtype=float)
        for i in range(n):
            start = max(0, i + 1 - lookback)
            p90[i] = inverted_cdf_quantile(sales[start : i + 1], 0.9)
        records.append(
            pd.DataFrame(
                {
                    "store_id": store,
                    "item_id": item,
                    "week_start_date": dates,
                    "emp_p90": p90,
                    "emp_n": np.arange(1, n + 1).clip(max=lookback),
                }
            )
        )
    hist_p90 = pd.concat(records, ignore_index=True)
    hist_p90["week_start_date"] = pd.to_datetime(hist_p90["week_start_date"])

    origins = origins.copy()
    origins["week_start_date"] = pd.to_datetime(origins["week_start_date"])
    merged = origins.merge(
        hist_p90,
        on=["store_id", "item_id", "week_start_date"],
        how="left",
        validate="one_to_one",
    )
    return merged["emp_p90"], merged["emp_n"]


def load_window_frame(window: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build common-support evaluation frame for one window."""
    meta: Dict[str, Any] = {"window": window, "missing": {}}

    if window == "m1_test":
        base = pd.read_parquet(M11_DIR / "C_predictions_m1_test.parquet")
        a_src = pd.read_parquet(M1_DIR / "predictions.parquet")
        a_src = a_src[a_src["split"] == "test"].copy()
    elif window == "holdout":
        base = pd.read_parquet(M11_DIR / "C_predictions_holdout.parquet")
        a_src = pd.read_parquet(M11_DIR / "A_predictions_holdout.parquet")
    else:
        raise ValueError(window)

    base = base.copy()
    base["week_start_date"] = pd.to_datetime(base["week_start_date"])
    base["target_date"] = pd.to_datetime(base["target_date"])
    a_src = a_src.copy()
    a_src["week_start_date"] = pd.to_datetime(a_src["week_start_date"])
    if "target_date" in a_src.columns:
        a_src["target_date"] = pd.to_datetime(a_src["target_date"])

    a_join = a_src[KEY + ["target_h4", "pred_q90_clip"]].rename(
        columns={"target_h4": "target_h4_A", "pred_q90_clip": "pred_q90_clip_A"}
    )
    merged = base.merge(a_join, on=KEY, how="left", validate="one_to_one")
    n0 = len(base)
    missing_a = int(merged["pred_q90_clip_A"].isna().sum())
    meta["missing"]["P5_lgbm_q90_A"] = missing_a

    both = merged["target_h4_A"].notna()
    tgt_mismatch = int((merged.loc[both, "target_h4"] != merged.loc[both, "target_h4_A"]).sum())
    meta["target_mismatch_A"] = tgt_mismatch
    if tgt_mismatch:
        raise RuntimeError(f"{window}: target_h4 mismatch vs A predictions: {tgt_mismatch}")
    merged = merged.drop(columns=["target_h4_A"])

    # Required columns for policies
    for col, policy in [
        ("pred_naive", "P1_persistence"),
        ("pred_seasonal_naive", "P2_seasonal_naive"),
        ("pred_q50_clip", "P4_lgbm_q50_C"),
        ("pred_q90_clip", "P6_lgbm_q90_C"),
        ("pred_q90_clip_A", "P5_lgbm_q90_A"),
        ("target_h4", "demand"),
    ]:
        miss = int(merged[col].isna().sum())
        meta["missing"][policy] = miss

    meta["n_rows_loaded"] = n0
    return merged, meta


def attach_empirical_p90(frame: pd.DataFrame, weekly: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    p90, n_obs = compute_empirical_p90(weekly, frame[KEY])
    out = frame.copy()
    out["emp_p90"] = p90.to_numpy()
    out["emp_p90_n"] = n_obs.to_numpy()
    missing = int(out["emp_p90"].isna().sum())
    return out, missing


def build_policy_panel(frame: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """Long panel: one row per observation × policy on common support."""
    d = frame["target_h4"].to_numpy(dtype=float)
    policy_q = {
        "P1_persistence": frame["pred_naive"].to_numpy(dtype=float),
        "P2_seasonal_naive": frame["pred_seasonal_naive"].to_numpy(dtype=float),
        "P3_empirical_p90": frame["emp_p90"].to_numpy(dtype=float),
        "P4_lgbm_q50_C": frame["pred_q50_clip"].to_numpy(dtype=float),
        "P5_lgbm_q90_A": frame["pred_q90_clip_A"].to_numpy(dtype=float),
        "P6_lgbm_q90_C": frame["pred_q90_clip"].to_numpy(dtype=float),
    }

    # Common support: all policies finite
    mask = np.ones(len(frame), dtype=bool)
    for q in policy_q.values():
        mask &= np.isfinite(q)
    mask &= np.isfinite(d)

    rows = []
    idx = np.where(mask)[0]
    base_cols = frame.iloc[idx][
        [
            "store_id",
            "item_id",
            "week_start_date",
            "target_date",
            "vol_bin",
            "zero_bin",
            "train_volume",
            "train_zero_share",
            "target_h4",
        ]
    ].reset_index(drop=True)

    for name, q_all in policy_q.items():
        q = np.maximum(q_all[idx], 0.0)  # operational nonnegativity
        costs = newsvendor_cost(q, d[idx])
        part = base_cols.copy()
        part["policy"] = name
        for k, v in costs.items():
            if k == "D":
                continue
            part[k] = v
        part["pinball_90"] = pinball_loss(d[idx], q, TAU)
        part["cost_from_pinball"] = (CO + CU) * part["pinball_90"]
        rows.append(part)

    panel = pd.concat(rows, ignore_index=True)
    return panel, int(mask.sum()), int((~mask).sum())


def aggregate_metrics(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy, g in panel.groupby("policy", sort=False):
        demand = float(g["target_h4"].sum())
        fulfilled = float(g["fulfilled"].sum())
        n = len(g)
        stockout = g["lost_sales"] > 1e-12
        mean_cost = float(g["total_cost"].mean())
        rows.append(
            {
                "policy": policy,
                "n": n,
                "mean_total_cost": mean_cost,
                "total_cost": float(g["total_cost"].sum()),
                "total_overage_cost": float(g["overage_cost"].sum()),
                "total_underage_cost": float(g["underage_cost"].sum()),
                "mean_excess": float(g["excess"].mean()),
                "mean_lost_sales": float(g["lost_sales"].mean()),
                "fill_rate": (fulfilled / demand) if demand > 0 else None,
                "stockout_frequency": float(stockout.mean()),
                "stockout_free_observation_rate": float((~stockout).mean()),
                "mean_Q": float(g["Q"].mean()),
                "mean_pinball_90": float(g["pinball_90"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    # Relative costs
    p1 = float(out.loc[out.policy == "P1_persistence", "total_cost"].iloc[0])
    p3 = float(out.loc[out.policy == "P3_empirical_p90", "total_cost"].iloc[0])
    out["rel_cost_vs_persistence"] = out["total_cost"] / p1 if p1 > 0 else None
    out["rel_cost_vs_empirical_p90"] = out["total_cost"] / p3 if p3 > 0 else None
    return out


def segment_metrics(panel: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    rows = []
    for (policy, seg), g in panel.groupby(["policy", segment_col], sort=False, observed=True):
        demand = float(g["target_h4"].sum())
        fulfilled = float(g["fulfilled"].sum())
        stockout = g["lost_sales"] > 1e-12
        rows.append(
            {
                "policy": policy,
                "segment_type": segment_col,
                "segment": seg,
                "n": len(g),
                "mean_total_cost": float(g["total_cost"].mean()),
                "total_cost": float(g["total_cost"].sum()),
                "fill_rate": (fulfilled / demand) if demand > 0 else None,
                "stockout_frequency": float(stockout.mean()),
                "mean_lost_sales": float(g["lost_sales"].mean()),
                "mean_excess": float(g["excess"].mean()),
            }
        )
    return pd.DataFrame(rows)


def consistency_checks(panel: pd.DataFrame, agg: pd.DataFrame, pinball_refs: Dict[str, float]) -> Dict[str, Any]:
    tol = 1e-6
    checks: Dict[str, Any] = {"ok": True, "errors": [], "pinball_identity": {}}

    # Nonnegative Q
    if (panel["Q"] < -tol).any():
        checks["ok"] = False
        checks["errors"].append("negative stock quantities found")

    # Accounting identities
    if not np.allclose(panel["fulfilled"] + panel["lost_sales"], panel["target_h4"], atol=tol):
        checks["ok"] = False
        checks["errors"].append("fulfilled + lost_sales != demand")
    if not np.allclose(panel["fulfilled"] + panel["excess"], panel["Q"], atol=tol):
        checks["ok"] = False
        checks["errors"].append("fulfilled + excess != Q")
    if not np.allclose(
        panel["total_cost"], panel["overage_cost"] + panel["underage_cost"], atol=tol
    ):
        checks["ok"] = False
        checks["errors"].append("total_cost != overage + underage")
    if not np.allclose(panel["total_cost"], panel["cost_from_pinball"], atol=1e-5):
        checks["ok"] = False
        checks["errors"].append("total_cost != (co+cu)*pinball_90")

    # Identical keys across policies
    n_by = panel.groupby("policy").size()
    if n_by.nunique() != 1:
        checks["ok"] = False
        checks["errors"].append(f"unequal support across policies: {n_by.to_dict()}")

    # Pinball identity vs prior M1.1 metrics for A/C Q90
    for policy, ref in pinball_refs.items():
        mean_pb = float(agg.loc[agg.policy == policy, "mean_pinball_90"].iloc[0])
        mean_cost = float(agg.loc[agg.policy == policy, "mean_total_cost"].iloc[0])
        expected_cost = 10.0 * mean_pb
        entry = {
            "mean_pinball_90": mean_pb,
            "mean_total_cost": mean_cost,
            "ten_x_pinball": expected_cost,
            "abs_diff_cost_vs_10x_pinball": abs(mean_cost - expected_cost),
            "prior_reported_pinball": ref,
            "abs_diff_vs_prior_pinball": abs(mean_pb - ref) if ref is not None else None,
        }
        checks["pinball_identity"][policy] = entry
        if abs(mean_cost - expected_cost) > 1e-6:
            checks["ok"] = False
            checks["errors"].append(f"{policy}: mean cost != 10 * pinball")
        if ref is not None and abs(mean_pb - ref) > 1e-4:
            # Investigate — may indicate support/clipping mismatch
            checks["errors"].append(
                f"{policy}: recomputed pinball {mean_pb:.6f} != prior {ref:.6f}"
            )
            checks["ok"] = False

    return checks


def plot_mean_cost(agg: pd.DataFrame, out_png: Path, title: str) -> None:
    order = POLICIES
    g = agg.set_index("policy").loc[order]
    plt.figure(figsize=(9, 4.5))
    plt.bar(range(len(order)), g["mean_total_cost"].values, color="#3d5a5b")
    plt.xticks(range(len(order)), [p.replace("_", "\n") for p in order], fontsize=8)
    plt.ylabel("Mean newsvendor cost (co=1, cu=9)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def plot_segment_high_volume(seg: pd.DataFrame, out_png: Path, title: str) -> None:
    hv = seg[(seg.segment_type == "vol_bin") & (seg.segment == "high")].copy()
    if hv.empty:
        # try alternate label
        hv = seg[(seg.segment_type == "vol_bin") & (seg.segment.astype(str).str.contains("high", case=False))]
    if hv.empty:
        return
    hv = hv.set_index("policy").reindex(POLICIES)
    plt.figure(figsize=(9, 4.5))
    plt.bar(range(len(POLICIES)), hv["mean_total_cost"].values, color="#6b4226")
    plt.xticks(range(len(POLICIES)), [p.replace("_", "\n") for p in POLICIES], fontsize=8)
    plt.ylabel("Mean cost (high-volume segment)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def prior_pinball_refs(window: str) -> Dict[str, Optional[float]]:
    """Published M1.1 Q90 clip pinball for identity checks."""
    m = json.loads((M11_DIR / "metrics.json").read_text())
    if window == "m1_test":
        a = m["variants"]["A_original_m1"]["m1_window_recomputed"]["test"]["quantile"]["q90_clip"][
            "pinball"
        ]
        c = m["variants"]["C_sales_at_origin_quantile_es"]["m1_window_exploratory"]["test"][
            "quantile"
        ]["q90_clip"]["pinball"]
    else:
        a = m["variants"]["A_original_m1"]["holdout"]["quantile"]["q90_clip"]["pinball"]
        c = m["variants"]["C_sales_at_origin_quantile_es"]["holdout"]["quantile"]["q90_clip"][
            "pinball"
        ]
    return {"P5_lgbm_q90_A": float(a), "P6_lgbm_q90_C": float(c)}


def run_window(
    window: str,
    weekly: pd.DataFrame,
    out_dir: Path,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    frame, load_meta = load_window_frame(window)
    frame, emp_missing = attach_empirical_p90(frame, weekly)
    load_meta["missing"]["P3_empirical_p90"] = emp_missing

    # Temporal correctness sample for empirical P90: emp_n <= 52
    if (frame["emp_p90_n"] > LOOKBACK).any():
        raise RuntimeError("empirical lookback exceeded 52")

    panel, n_common, n_dropped = build_policy_panel(frame)
    load_meta["n_common_support"] = n_common
    load_meta["n_dropped_common_support"] = n_dropped

    agg = aggregate_metrics(panel)
    seg_vol = segment_metrics(panel, "vol_bin")
    seg_zero = segment_metrics(panel, "zero_bin")
    seg = pd.concat([seg_vol, seg_zero], ignore_index=True)

    refs = prior_pinball_refs(window)
    checks = consistency_checks(panel, agg, refs)

    # Save artifacts
    wdir = out_dir / window
    wdir.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(wdir / "decisions.parquet", index=False)
    agg.to_csv(wdir / "aggregate_metrics.csv", index=False)
    seg.to_csv(wdir / "segment_metrics.csv", index=False)
    (wdir / "consistency_checks.json").write_text(json.dumps(checks, indent=2))
    (wdir / "load_meta.json").write_text(json.dumps(load_meta, indent=2))

    plot_mean_cost(
        agg,
        wdir / "mean_cost_by_policy.png",
        f"Mean newsvendor cost — {window} (synthetic co=1, cu=9)",
    )
    plot_segment_high_volume(
        seg,
        wdir / "mean_cost_high_volume.png",
        f"High-volume segment mean cost — {window}",
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "window": window,
        "runtime_sec": elapsed,
        "n_common_support": n_common,
        "aggregate": agg.to_dict(orient="records"),
        "consistency_ok": checks["ok"],
        "consistency_errors": checks["errors"],
        "pinball_identity": checks["pinball_identity"],
        "load_meta": load_meta,
    }
    (wdir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    config = {
        "label": "m3_single_period_newsvendor_backtest",
        "co": CO,
        "cu": CU,
        "tau": TAU,
        "identity": "C(Q,D) = (co+cu) * pinball_tau(D,Q)",
        "lookback_empirical_p90": LOOKBACK,
        "empirical_quantile_method": "numpy.quantile method=inverted_cdf",
        "policies": {
            "P1_persistence": "Q = y[t] (pred_naive / sales_at_origin)",
            "P2_seasonal_naive": "Q = y[t+4-52] (pred_seasonal_naive)",
            "P3_empirical_p90": "Q = empirical P90 of last 52 weekly sales at origin",
            "P4_lgbm_q50_C": "LightGBM Q50 clip, M1.1 variant C",
            "P5_lgbm_q90_A": "LightGBM Q90 clip, M1 variant A (original benchmark)",
            "P6_lgbm_q90_C": "LightGBM Q90 clip, M1.1 variant C",
        },
        "windows": ["m1_test", "holdout"],
        "decision_framing": (
            "Isolated stocking Q for demand in week t+4; no inventory carryover; "
            "not a dynamic / lead-time replenishment policy; not an M2 LP evaluation."
        ),
        "manifest": str(M1_DIR / "series_manifest.parquet"),
        "prediction_sources": {
            "m1_test_C": str(M11_DIR / "C_predictions_m1_test.parquet"),
            "holdout_C": str(M11_DIR / "C_predictions_holdout.parquet"),
            "m1_test_A": str(M1_DIR / "predictions.parquet") + " [split=test]",
            "holdout_A": str(M11_DIR / "A_predictions_holdout.parquet"),
        },
    }
    (OUT_DIR / "experiment_config.json").write_text(json.dumps(config, indent=2))

    print("Loading weekly panel for empirical P90...")
    manifest = load_manifest()
    weekly = load_weekly_for_manifest(manifest)
    print(f"  weekly rows for manifest series: {len(weekly):,}")

    summaries = {}
    for window in ("m1_test", "holdout"):
        print(f"Running window: {window}")
        summaries[window] = run_window(window, weekly, OUT_DIR)
        print(
            f"  n={summaries[window]['n_common_support']} "
            f"ok={summaries[window]['consistency_ok']} "
            f"runtime={summaries[window]['runtime_sec']:.2f}s"
        )

    total_runtime = time.perf_counter() - t_all
    overview = {
        "config": config,
        "total_runtime_sec": total_runtime,
        "windows": summaries,
        "reproduction": {
            "command": "uv run --locked python src/optimization/run_m3_newsvendor_backtest.py",
            "m2_tests": "uv run --locked --extra dev pytest tests/test_lp_lost_sales.py -q",
        },
    }
    (OUT_DIR / "overview.json").write_text(json.dumps(overview, indent=2))
    (OUT_DIR / "reproduction_commands.txt").write_text(
        "uv run --locked --extra dev pytest tests/test_lp_lost_sales.py -q\n"
        "uv run --locked python src/optimization/run_m3_newsvendor_backtest.py\n"
    )

    # Compact console table
    for window, s in summaries.items():
        print(f"\n=== {window} ===")
        for row in s["aggregate"]:
            print(
                f"  {row['policy']:22s} mean_cost={row['mean_total_cost']:.4f} "
                f"fill={row['fill_rate']:.4f} stockout_freq={row['stockout_frequency']:.4f} "
                f"rel_P1={row['rel_cost_vs_persistence']:.4f} rel_P3={row['rel_cost_vs_empirical_p90']:.4f}"
            )
    print(f"\nTotal runtime: {total_runtime:.2f}s")
    if not all(s["consistency_ok"] for s in summaries.values()):
        raise SystemExit("Consistency checks failed — see window consistency_checks.json")


if __name__ == "__main__":
    main()
