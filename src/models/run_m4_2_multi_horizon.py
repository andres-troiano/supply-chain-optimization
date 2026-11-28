"""M4.2 direct multi-horizon Tweedie forecasting (h=1,2,3,4).

Reuses the corrected M1.1 Tweedie configuration (sales_at_origin, no cat_month_avg,
frozen 1,200-series manifest, same hyperparameters / ES protocol). Trains new
models for h=1,2,3 and reuses the frozen M1.1 variant-C h=4 Tweedie model when
prediction parity holds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.run_m1_1_sensitivity import HOLDOUT_ORIGINS, train_lgbm
from src.models.run_m1_benchmark import (
    LGBM_PARAMS,
    SEED,
    TRAIN_END,
    add_baselines,
    assign_splits,
    load_series_frame,
    point_metrics,
    select_feature_matrix,
)

PROTOCOL = "m4_2_forecast_planning"
HORIZONS = (1, 2, 3, 4)
M1_REPORTS = Path("reports/m1_embargo_v1")
M1_1_MODELS = Path("models/m1_1_sensitivity")
M1_1_REPORTS = Path("reports/m1_1_sensitivity")
OUT_REPORTS = Path("reports") / PROTOCOL
OUT_MODELS = Path("models") / PROTOCOL

TARGET_EXTRAS = [
    "target_h1",
    "target_h2",
    "target_h3",
    "target_h4",
    "target_date_h1",
    "target_date_h2",
    "target_date_h3",
    "target_date_h4",
]

TWEEDIE_PARAMS = {**LGBM_PARAMS, "objective": "tweedie", "tweedie_variance_power": 1.2}


def build_multi_horizon_targets(
    df: pd.DataFrame,
    horizons: Sequence[int] = HORIZONS,
) -> pd.DataFrame:
    """Attach target_h{h} via calendar origin + 7*h days (never wm_yr_wk arithmetic)."""
    out = df.sort_values(["store_id", "item_id", "week_start_date"]).copy()
    sales = out[["store_id", "item_id", "week_start_date", "weekly_sales"]].rename(
        columns={"week_start_date": "_td", "weekly_sales": "_sales"}
    )
    for h in horizons:
        td_col = f"target_date_h{h}"
        y_col = f"target_h{h}"
        out[td_col] = out["week_start_date"] + pd.Timedelta(days=7 * int(h))
        merged = out[["store_id", "item_id", td_col]].merge(
            sales,
            left_on=["store_id", "item_id", td_col],
            right_on=["store_id", "item_id", "_td"],
            how="left",
        )
        out[y_col] = merged["_sales"].to_numpy()
        ok = out[y_col].notna()
        deltas = (out.loc[ok, td_col] - out.loc[ok, "week_start_date"]).dt.days
        if not (deltas == 7 * int(h)).all():
            raise AssertionError(f"horizon h={h}: origin→target calendar delta mismatch")
    # Aliases for M1 assign_splits / baselines compatibility
    out["target_date"] = out["target_date_h4"]
    out["target_h4"] = out["target_h4"]
    return out


def assert_temporal_protocol(df: pd.DataFrame, bounds) -> List[str]:
    """Explicit temporal availability checks shared across horizons."""
    msgs: List[str] = []
    first_val = pd.Timestamp(bounds.first_val_origin)
    first_test = pd.Timestamp(bounds.first_test_origin)

    for h in HORIZONS:
        ycol = f"target_h{h}"
        tcol = f"target_date_h{h}"
        ok = df[ycol].notna()
        deltas = (df.loc[ok, tcol] - df.loc[ok, "week_start_date"]).dt.days
        assert (deltas == 7 * h).all()
        msgs.append(f"OK h={h} origin→target = {7 * h} calendar days")

    train = df[df["split"] == "train"]
    for h in HORIZONS:
        ycol = f"target_h{h}"
        tcol = f"target_date_h{h}"
        assert train[ycol].notna().all(), f"train missing target_h{h}"
        assert (train[tcol] <= first_val).all(), f"train h={h} labels after first val origin"
    msgs.append("OK train labels available by first val origin for all horizons")

    val_es = df[df["split"] == "val_es"]
    for h in HORIZONS:
        ycol = f"target_h{h}"
        tcol = f"target_date_h{h}"
        assert val_es[ycol].notna().all(), f"val_es missing target_h{h}"
        assert (val_es[tcol] <= first_test).all(), f"val_es h={h} labels after first test origin"
    msgs.append("OK val_es labels available by first test origin for all horizons")

    # Same origin sets for all horizons (canonical h=4 splits)
    for split_name in ("train", "val_es", "test"):
        part = df[df["split"] == split_name]
        for h in HORIZONS:
            assert part[f"target_h{h}"].notna().all()
    msgs.append("OK shared split origin sets with complete labels for h=1..4")

    # Feature leakage guards
    sample = train.head(5).copy()
    sample["sales_at_origin"] = sample["weekly_sales"].astype("float64")
    _, cols = select_feature_matrix(sample, extra_exclude=TARGET_EXTRAS)
    assert "sales_at_origin" in cols
    leak = [c for c in cols if c.startswith("target_") or c.startswith("pred_")]
    assert not leak, leak
    assert "cat_month_avg" not in cols
    assert "weekly_sales" not in cols
    msgs.append("OK feature matrix excludes targets/preds/cat_month_avg/weekly_sales")
    return msgs


def _feature_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    d = df.copy()
    d["sales_at_origin"] = d["weekly_sales"].astype("float64")
    X, cols = select_feature_matrix(d, extra_exclude=TARGET_EXTRAS)
    assert "sales_at_origin" in cols
    assert "weekly_sales" not in cols
    assert "cat_month_avg" not in cols
    for h in HORIZONS:
        assert f"target_h{h}" not in cols
    return X, cols


def predict_horizon(
    df: pd.DataFrame,
    model: lgb.LGBMRegressor,
    feature_cols: Sequence[str],
) -> pd.Series:
    X, _ = _feature_frame(df)
    X = X[list(feature_cols)]
    raw = model.predict(X, num_iteration=model.best_iteration_)
    return pd.Series(raw, index=df.index, dtype="float64")


def evaluate_horizon_window(
    df: pd.DataFrame,
    horizon: int,
    pred_raw: np.ndarray,
    split_label: str,
) -> Dict[str, Any]:
    """Point metrics vs horizon-matched persistence y(t)."""
    y = df[f"target_h{horizon}"].to_numpy(dtype=float)
    naive = df["weekly_sales"].to_numpy(dtype=float)  # persistence: forecast(t+h|t)=y(t)
    pred = np.asarray(pred_raw, dtype=float)
    pred_clip = np.maximum(pred, 0.0)
    # seasonal placeholder unused — pass naive again for API compatibility
    pm_raw = point_metrics(y, pred, naive, naive)
    pm_clip = point_metrics(y, pred_clip, naive, naive)
    return {
        "split": split_label,
        "horizon": horizon,
        "n": int(len(y)),
        "n_series": int(df.groupby(["store_id", "item_id"], observed=True).ngroups),
        "n_origins": int(df["week_start_date"].nunique()),
        "origin_min": str(pd.to_datetime(df["week_start_date"]).min().date()),
        "origin_max": str(pd.to_datetime(df["week_start_date"]).max().date()),
        "target_min": str(pd.to_datetime(df[f"target_date_h{horizon}"]).min().date()),
        "target_max": str(pd.to_datetime(df[f"target_date_h{horizon}"]).max().date()),
        "raw": {
            "mae": pm_raw["mae"],
            "rmse": pm_raw["rmse"],
            "wape": pm_raw["wape"],
            "bias": pm_raw["bias_mean_pred_minus_y"],
            "rel_mae_vs_persistence": pm_raw["rel_mae_vs_naive"],
        },
        "clip": {
            "mae": pm_clip["mae"],
            "rmse": pm_clip["rmse"],
            "wape": pm_clip["wape"],
            "bias": pm_clip["bias_mean_pred_minus_y"],
            "rel_mae_vs_persistence": pm_clip["rel_mae_vs_naive"],
        },
    }


def verify_h4_parity(
    df_eval: pd.DataFrame,
    model_h4: lgb.LGBMRegressor,
    feature_cols: Sequence[str],
    reference_path: Path,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> Dict[str, Any]:
    """Compare reused h=4 predictions against frozen M1.1 C artifacts on matching keys."""
    ref = pd.read_parquet(reference_path)
    keys = ["store_id", "item_id", "week_start_date"]
    cur = df_eval[keys].copy()
    cur["week_start_date"] = pd.to_datetime(cur["week_start_date"])
    ref = ref.copy()
    ref["week_start_date"] = pd.to_datetime(ref["week_start_date"])
    pred = predict_horizon(df_eval, model_h4, feature_cols)
    cur["pred_tweedie_m42"] = pred.to_numpy()
    merged = cur.merge(
        ref[keys + ["pred_tweedie"]],
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    if len(merged) == 0:
        return {"ok": False, "reason": "no overlapping keys", "n_matched": 0}
    a = merged["pred_tweedie_m42"].to_numpy(dtype=float)
    b = merged["pred_tweedie"].to_numpy(dtype=float)
    max_abs = float(np.max(np.abs(a - b)))
    ok = bool(np.allclose(a, b, atol=atol, rtol=rtol))
    return {
        "ok": ok,
        "n_matched": int(len(merged)),
        "max_abs_diff": max_abs,
        "atol": atol,
        "rtol": rtol,
        "reference": str(reference_path),
        "reused_model": str(M1_1_MODELS / "C_tweedie.pkl"),
    }


def select_planning_series(
    manifest: pd.DataFrame,
    n_per_stratum: int = 3,
    seed: int = 42042,
) -> pd.DataFrame:
    """Deterministic 24-series subset: 3 from each populated stratum.

    Selection depends only on manifest identifiers and strata — not on model
    errors, future demand, optimization results, or solver runtime.
    """
    m = manifest.copy()
    m["vol_bin"] = m["vol_bin"].astype(str)
    m["zero_bin"] = m["zero_bin"].astype(str)
    rng = np.random.default_rng(seed)
    picked = []
    strata_meta = []
    for (vb, zb), g in m.groupby(["vol_bin", "zero_bin"], observed=True):
        g = g.sort_values(["store_id", "item_id"]).reset_index(drop=True)
        if len(g) == 0:
            continue
        n_take = min(n_per_stratum, len(g))
        idx = rng.choice(len(g), size=n_take, replace=False)
        idx = np.sort(idx)
        sel = g.iloc[idx]
        picked.append(sel)
        strata_meta.append(
            {
                "vol_bin": vb,
                "zero_bin": zb,
                "n_available": int(len(g)),
                "n_selected": int(n_take),
                "series": [
                    {"store_id": r.store_id, "item_id": r.item_id}
                    for r in sel.itertuples(index=False)
                ],
            }
        )
    out = pd.concat(picked, ignore_index=True)
    assert len(out) == 24, f"expected 24 series, got {len(out)}"
    out.attrs["selection"] = {
        "seed": seed,
        "n_per_stratum": n_per_stratum,
        "rule": "3 series per populated vol_bin×zero_bin stratum; RNG choice on sorted keys",
        "strata": strata_meta,
    }
    return out


def build_forecast_artifact(
    origin_rows: pd.DataFrame,
    predictions: Dict[int, np.ndarray],
    origin: pd.Timestamp,
    model_ids: Dict[int, str],
) -> pd.DataFrame:
    """Long-form forecast table: one row per series × horizon."""
    rows = []
    origin = pd.Timestamp(origin)
    for i, r in origin_rows.reset_index(drop=True).iterrows():
        for h in HORIZONS:
            raw = float(predictions[h][i])
            clip = max(raw, 0.0)
            rows.append(
                {
                    "series_id": f"{r['store_id']}__{r['item_id']}",
                    "store_id": r["store_id"],
                    "item_id": r["item_id"],
                    "forecast_origin": origin,
                    "target_date": origin + pd.Timedelta(days=7 * h),
                    "horizon": int(h),
                    "forecast_raw": raw,
                    "forecast_clip": clip,
                    "model_id": model_ids[h],
                    "vol_bin": str(r.get("vol_bin", "")),
                    "zero_bin": str(r.get("zero_bin", "")),
                }
            )
    return pd.DataFrame(rows)


def validate_forecast_artifact(fcst: pd.DataFrame, n_series: int = 24) -> None:
    assert set(fcst["horizon"].unique()) == {1, 2, 3, 4}
    assert fcst["forecast_origin"].nunique() == 1
    origins = fcst["forecast_origin"].unique()
    for _, g in fcst.groupby("series_id"):
        assert set(g["horizon"]) == {1, 2, 3, 4}
        assert len(g) == 4
    assert fcst.duplicated(["series_id", "horizon"]).sum() == 0
    assert len(fcst) == n_series * 4
    assert np.isfinite(fcst["forecast_raw"]).all()
    assert np.isfinite(fcst["forecast_clip"]).all()
    assert (fcst["forecast_clip"] >= 0).all()
    for _, row in fcst.iterrows():
        expected = pd.Timestamp(row["forecast_origin"]) + pd.Timedelta(days=7 * int(row["horizon"]))
        assert pd.Timestamp(row["target_date"]) == expected


def main() -> None:
    t0 = time.time()
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)
    OUT_MODELS.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(M1_REPORTS / "series_manifest.parquet")
    df = load_series_frame("data/processed/m5_weekly.parquet", manifest)
    df = build_multi_horizon_targets(df, HORIZONS)
    df, bounds = assign_splits(df)  # canonical h=4 origin sets
    df = add_baselines(df)

    temporal_msgs = assert_temporal_protocol(df, bounds)

    train_df = df[df["split"] == "train"].copy()
    val_es_df = df[df["split"] == "val_es"].copy()
    test_df = df[df["split"] == "test"].copy()
    holdout_df = df[df["week_start_date"].isin(HOLDOUT_ORIGINS)].copy()
    # Require complete targets for all horizons on evaluation windows
    for part_name, part in [("test", test_df), ("holdout", holdout_df)]:
        for h in HORIZONS:
            miss = part[f"target_h{h}"].isna().sum()
            assert miss == 0, f"{part_name} missing {miss} targets for h={h}"

    X_train, feature_cols = _feature_frame(train_df)
    X_val, _ = _feature_frame(val_es_df)
    X_val = X_val[feature_cols]

    models: Dict[int, lgb.LGBMRegressor] = {}
    train_meta: Dict[str, Any] = {}
    model_ids: Dict[int, str] = {}

    # Train h=1,2,3
    for h in (1, 2, 3):
        print(f"Training Tweedie h={h}...")
        y_tr = train_df[f"target_h{h}"]
        y_va = val_es_df[f"target_h{h}"]
        t1 = time.time()
        model, meta = train_lgbm(
            X_train,
            y_tr,
            X_val,
            y_va,
            TWEEDIE_PARAMS,
            eval_metric="rmse",
            first_metric_only=True,
        )
        train_sec = time.time() - t1
        path = OUT_MODELS / f"tweedie_h{h}.pkl"
        joblib.dump(model, path)
        models[h] = model
        model_ids[h] = f"m4_2_tweedie_h{h}"
        train_meta[f"h{h}"] = {
            **meta,
            "train_sec": train_sec,
            "n_train": int(len(y_tr)),
            "n_val_es": int(len(y_va)),
            "model_path": str(path),
            "target_col": f"target_h{h}",
        }
        print(f"  best_iteration={meta['best_iteration']} train_sec={train_sec:.1f}")

    # Reuse frozen h=4
    print("Loading frozen M1.1 C_tweedie for h=4...")
    h4_path = M1_1_MODELS / "C_tweedie.pkl"
    models[4] = joblib.load(h4_path)
    model_ids[4] = "m1_1_C_tweedie_h4_reused"
    train_meta["h4"] = {
        "reused": True,
        "model_path": str(h4_path),
        "best_iteration": int(models[4].best_iteration_ or 0),
        "train_sec": 0.0,
        "note": "Frozen M1.1 variant-C Tweedie; not retrained",
    }

    # Feature list parity with M1.1 B/C
    m11_feats = json.loads((M1_1_REPORTS / "metrics.json").read_text())["feature_cols_B_C"]
    feat_parity = {
        "m4_2_n_features": len(feature_cols),
        "m1_1_n_features": len(m11_feats),
        "same_features": set(feature_cols) == set(m11_feats),
        "only_m42": sorted(set(feature_cols) - set(m11_feats)),
        "only_m11": sorted(set(m11_feats) - set(feature_cols)),
    }
    assert feat_parity["same_features"], feat_parity

    # h=4 parity on M1 test + holdout
    parity = {
        "m1_test": verify_h4_parity(
            test_df, models[4], feature_cols, M1_1_REPORTS / "C_predictions_m1_test.parquet"
        ),
        "holdout": verify_h4_parity(
            holdout_df, models[4], feature_cols, M1_1_REPORTS / "C_predictions_holdout.parquet"
        ),
    }
    assert parity["m1_test"]["ok"], parity["m1_test"]
    assert parity["holdout"]["ok"], parity["holdout"]
    print("h=4 parity OK:", parity)

    # Evaluate all horizons on test + holdout
    eval_results: Dict[str, Any] = {}
    pred_frames = []
    for window_name, window_df in [("m1_test", test_df), ("holdout", holdout_df)]:
        eval_results[window_name] = {}
        t_inf0 = time.time()
        for h in HORIZONS:
            t_h0 = time.time()
            pred = predict_horizon(window_df, models[h], feature_cols)
            inf_sec = time.time() - t_h0
            ev = evaluate_horizon_window(window_df, h, pred.to_numpy(), window_name)
            ev["inference_sec"] = inf_sec
            eval_results[window_name][f"h{h}"] = ev
            tmp = window_df[
                ["store_id", "item_id", "week_start_date", f"target_h{h}", f"target_date_h{h}"]
            ].copy()
            tmp["horizon"] = h
            tmp["forecast_raw"] = pred.to_numpy()
            tmp["forecast_clip"] = np.maximum(pred.to_numpy(), 0.0)
            tmp["persistence"] = window_df["weekly_sales"].to_numpy()
            tmp["window"] = window_name
            tmp["target"] = tmp[f"target_h{h}"]
            tmp["target_date"] = tmp[f"target_date_h{h}"]
            pred_frames.append(
                tmp[
                    [
                        "store_id",
                        "item_id",
                        "week_start_date",
                        "horizon",
                        "target_date",
                        "target",
                        "forecast_raw",
                        "forecast_clip",
                        "persistence",
                        "window",
                    ]
                ]
            )
        eval_results[window_name]["inference_sec_total"] = time.time() - t_inf0

    pred_all = pd.concat(pred_frames, ignore_index=True)
    pred_all.to_parquet(OUT_REPORTS / "multi_horizon_predictions.parquet", index=False)

    # Planning subset + single-origin forecast artifact
    PLAN_ORIGIN = pd.Timestamp("2014-09-20")
    planning_manifest = select_planning_series(manifest)
    planning_manifest.to_parquet(OUT_REPORTS / "planning_series_manifest.parquet", index=False)
    (OUT_REPORTS / "planning_series_selection.json").write_text(
        json.dumps(planning_manifest.attrs["selection"], indent=2), encoding="utf-8"
    )

    origin_all = df[df["week_start_date"] == PLAN_ORIGIN].copy()
    origin_keys = set(zip(planning_manifest["store_id"], planning_manifest["item_id"]))
    origin_rows = origin_all[
        origin_all.apply(lambda r: (r["store_id"], r["item_id"]) in origin_keys, axis=1)
    ].copy()
    origin_rows = origin_rows.merge(
        planning_manifest[["store_id", "item_id", "vol_bin", "zero_bin"]],
        on=["store_id", "item_id"],
        how="left",
        suffixes=("", "_m"),
    )
    origin_rows = origin_rows.sort_values(["store_id", "item_id"]).reset_index(drop=True)
    assert len(origin_rows) == 24

    preds_origin: Dict[int, np.ndarray] = {}
    for h in HORIZONS:
        preds_origin[h] = predict_horizon(origin_rows, models[h], feature_cols).to_numpy()

    fcst = build_forecast_artifact(origin_rows, preds_origin, PLAN_ORIGIN, model_ids)
    validate_forecast_artifact(fcst, n_series=24)
    fcst.to_parquet(OUT_REPORTS / "planning_forecasts.parquet", index=False)
    fcst.to_csv(OUT_REPORTS / "planning_forecasts.csv", index=False)

    # Compact metrics table
    rows = []
    for window, block in eval_results.items():
        for h in HORIZONS:
            ev = block[f"h{h}"]
            rows.append(
                {
                    "window": window,
                    "horizon": h,
                    "mae": ev["clip"]["mae"],
                    "rmse": ev["clip"]["rmse"],
                    "wape": ev["clip"]["wape"],
                    "bias": ev["clip"]["bias"],
                    "rel_mae_vs_persistence": ev["clip"]["rel_mae_vs_persistence"],
                    "n": ev["n"],
                    "inference_sec": ev["inference_sec"],
                    "train_sec": train_meta[f"h{h}"].get("train_sec"),
                    "best_iteration": train_meta[f"h{h}"].get("best_iteration"),
                }
            )
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT_REPORTS / "horizon_metrics.csv", index=False)

    summary = {
        "protocol_id": PROTOCOL,
        "label": (
            "Multi-horizon direct Tweedie forecasts for certainty-equivalent planning. "
            "Evaluation windows were previously inspected in M1/M1.1 — not new independent holdouts."
        ),
        "horizons": list(HORIZONS),
        "seed": SEED,
        "feature_cols": feature_cols,
        "feature_parity_with_m1_1": feat_parity,
        "split_bounds": bounds.__dict__ if hasattr(bounds, "__dict__") else dict(bounds),
        "temporal_assertions": temporal_msgs,
        "train_meta": train_meta,
        "h4_parity": parity,
        "eval": eval_results,
        "planning_origin": str(PLAN_ORIGIN.date()),
        "n_planning_series": 24,
        "timings_sec": {"total": time.time() - t0},
    }
    # dataclasses may need asdict
    from dataclasses import asdict, is_dataclass

    if is_dataclass(bounds):
        summary["split_bounds"] = asdict(bounds)

    (OUT_REPORTS / "multi_horizon_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    (OUT_MODELS / "feature_cols.json").write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")
    (OUT_MODELS / "train_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")

    print(json.dumps({
        "total_sec": summary["timings_sec"]["total"],
        "best_iterations": {k: train_meta[k].get("best_iteration") for k in train_meta},
        "h4_parity_ok": parity["m1_test"]["ok"] and parity["holdout"]["ok"],
        "planning_forecasts": str(OUT_REPORTS / "planning_forecasts.parquet"),
    }, indent=2))


if __name__ == "__main__":
    main()
