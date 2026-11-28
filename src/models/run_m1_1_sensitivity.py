"""M1.1 sensitivity: sales_at_origin feature + quantile pinball early stopping."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.run_m1_benchmark import (
    CATEGORICAL_CODE_COLS,
    HORIZON_WEEKS,
    LGBM_PARAMS,
    SEED,
    TRAIN_END,
    add_baselines,
    assign_splits,
    build_supervised,
    common_support_mask,
    evaluate_split,
    load_series_frame,
    point_metrics,
    quantile_metrics,
    pinball,
    segment_eval,
    select_feature_matrix,
)

PROTOCOL = "m1_1_sensitivity"
M1_REPORTS = Path("reports/m1_embargo_v1")
M1_MODELS = Path("models/m1_embargo_v1")
OUT_REPORTS = Path("reports") / PROTOCOL
OUT_MODELS = Path("models") / PROTOCOL

# Frozen later holdout: earliest 8 origins strictly after last M1 test target (2014-09-13)
HOLDOUT_ORIGINS = [
    pd.Timestamp("2014-09-20"),
    pd.Timestamp("2014-09-27"),
    pd.Timestamp("2014-10-04"),
    pd.Timestamp("2014-10-11"),
    pd.Timestamp("2014-10-18"),
    pd.Timestamp("2014-10-25"),
    pd.Timestamp("2014-11-01"),
    pd.Timestamp("2014-11-08"),
]


def train_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: Dict[str, Any],
    eval_metric: str,
    first_metric_only: bool,
) -> Tuple[lgb.LGBMRegressor, Dict[str, Any]]:
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric=eval_metric,
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=50,
                first_metric_only=first_metric_only,
                verbose=False,
            )
        ],
    )
    meta = {
        "eval_metric_arg": eval_metric,
        "first_metric_only": first_metric_only,
        "evals_result_metrics": list(model.evals_result_.get("valid_0", {}).keys())
        if getattr(model, "evals_result_", None)
        else [],
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
    }
    return model, meta


def features_for(
    df: pd.DataFrame,
    include_sales_at_origin: bool,
) -> Tuple[pd.DataFrame, List[str]]:
    d = df.copy()
    if include_sales_at_origin:
        d["sales_at_origin"] = d["weekly_sales"].astype("float64")
    # Always exclude raw weekly_sales column name; sales_at_origin is the explicit feature
    X, cols = select_feature_matrix(d)
    if include_sales_at_origin:
        assert "sales_at_origin" in cols
        assert "weekly_sales" not in cols
    else:
        assert "sales_at_origin" not in cols
        assert "weekly_sales" not in cols
    return X, cols


def predict_frame(
    df: pd.DataFrame,
    models: Dict[str, lgb.LGBMRegressor],
    feature_cols: Sequence[str],
    include_sales_at_origin: bool,
) -> pd.DataFrame:
    out = df.copy()
    if include_sales_at_origin:
        out["sales_at_origin"] = out["weekly_sales"].astype("float64")
    X, cols = features_for(out, include_sales_at_origin)
    X = X[list(feature_cols)]
    out["pred_tweedie"] = models["tweedie"].predict(X, num_iteration=models["tweedie"].best_iteration_)
    out["pred_q50"] = models["q50"].predict(X, num_iteration=models["q50"].best_iteration_)
    out["pred_q90"] = models["q90"].predict(X, num_iteration=models["q90"].best_iteration_)
    for c in ["pred_tweedie", "pred_q50", "pred_q90"]:
        out[f"{c}_clip"] = np.maximum(out[c], 0.0)
    return out


def eval_window(df: pd.DataFrame, split_label: str) -> Dict[str, Any]:
    d = df.copy()
    d["_eval_split"] = split_label
    res = evaluate_split(d, split_label)
    # compact high-volume / sparse segments
    d["_eval_split"] = split_label
    seg_vol = segment_eval(d, split_label, "vol_bin")
    seg_zero = segment_eval(d, split_label, "zero_bin")
    res["segments_volume"] = seg_vol
    res["segments_zero"] = seg_zero
    high = next((s for s in seg_vol if s["segment"] == "high"), None)
    sparse = next((s for s in seg_zero if s["segment"] == "sparse"), None)
    res["focus"] = {"high_volume": high, "sparse": sparse}
    return res


def build_holdout(df_all: pd.DataFrame) -> pd.DataFrame:
    origins = HOLDOUT_ORIGINS
    # Freeze check: all strictly after last M1 test target
    last_test_target = pd.Timestamp("2014-09-13")
    assert all(o > last_test_target for o in origins), "holdout origins must start after last M1 test target"
    part = df_all[df_all["week_start_date"].isin(origins)].copy()
    assert part["week_start_date"].nunique() == 8
    assert part["target_h4"].notna().all(), "all holdout targets must be observable"
    # seasonal naive support
    miss = part["pred_seasonal_naive"].isna().sum()
    part = part.copy()
    part["split"] = "holdout"
    part.attrs["seasonal_missing"] = int(miss)
    return part


def main() -> None:
    t0 = time.time()
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)
    OUT_MODELS.mkdir(parents=True, exist_ok=True)

    findings = {
        "weekly_sales_excluded_from_X": True,
        "indirect_availability": (
            "lag_1 is y(t-1); rolling_mean_*/rolling_std_* windows include y(t) by construction; "
            "dept/store rolls include same-week aggregates. Exact identity y(t) was not a named feature."
        ),
        "early_stopping_m1": {
            "eval_metric_passed": "rmse",
            "first_metric_only": False,
            "observed_behavior": (
                "With quantile objective + eval_metric='rmse', LightGBM logs both 'rmse' and 'quantile'. "
                "Default first_metric_only=False means early stopping monitors all eval metrics, "
                "so RMSE participates in iteration selection for Q50/Q90."
            ),
            "quantile_es_inappropriate": True,
        },
        "train_volume_train_zero_share": (
            "Computed only on week_start_date<=2014-04-01 in stratified_sample; attached as frozen "
            "per-series constants; not recomputed on val/test/holdout."
        ),
    }

    # Load frozen M1 series + rebuild frame identically
    manifest = pd.read_parquet(M1_REPORTS / "series_manifest.parquet")
    df = load_series_frame("data/processed/m5_weekly.parquet", manifest)
    df = build_supervised(df, HORIZON_WEEKS)
    df, bounds = assign_splits(df)
    df = add_baselines(df)

    train_df = df[df["split"] == "train"].copy()
    val_es_df = df[df["split"] == "val_es"].copy()
    m1_eval = df[df["split"].isin(["val_es", "val_eval_hold", "test"])].copy()
    holdout_base = build_holdout(df)

    holdout_def = {
        "n_origins": 8,
        "origins": [str(o.date()) for o in HOLDOUT_ORIGINS],
        "first_origin": str(HOLDOUT_ORIGINS[0].date()),
        "last_origin": str(HOLDOUT_ORIGINS[-1].date()),
        "first_target": str((HOLDOUT_ORIGINS[0] + pd.Timedelta(days=28)).date()),
        "last_target": str((HOLDOUT_ORIGINS[-1] + pd.Timedelta(days=28)).date()),
        "rule": "Earliest 8 consecutive week_start_date origins strictly after last M1 test target 2014-09-13",
        "n_rows": int(len(holdout_base)),
        "seasonal_missing_before_common_support": int(holdout_base["pred_seasonal_naive"].isna().sum()),
    }
    (OUT_REPORTS / "holdout_definition.json").write_text(json.dumps(holdout_def, indent=2), encoding="utf-8")

    results: Dict[str, Any] = {
        "protocol_id": PROTOCOL,
        "findings": findings,
        "holdout_definition": holdout_def,
        "variants": {},
        "label": (
            "Original M1 val/test comparisons for B/C are exploratory sensitivity analyses, "
            "not a new independent selection benchmark. Holdout is a later frozen window."
        ),
    }

    # ---------- Variant A: reuse M1 models ----------
    print("Variant A: load M1 models...")
    models_a = {
        "tweedie": joblib.load(M1_MODELS / "lightgbm_tweedie.pkl"),
        "q50": joblib.load(M1_MODELS / "lightgbm_q50.pkl"),
        "q90": joblib.load(M1_MODELS / "lightgbm_q90.pkl"),
    }
    cfg_a = json.loads((M1_REPORTS / "experiment_config.json").read_text())
    feats_a = cfg_a["feature_cols"]
    # M1 metrics already on disk — reload for side-by-side
    m1_metrics = json.loads((M1_REPORTS / "metrics.json").read_text())
    pred_a_m1 = predict_frame(m1_eval, models_a, feats_a, include_sales_at_origin=False)
    pred_a_hold = predict_frame(holdout_base, models_a, feats_a, include_sales_at_origin=False)
    pred_a_m1_val = pred_a_m1[pred_a_m1["split"].isin(["val_es", "val_eval_hold"])].copy()
    pred_a_m1_val["_eval_split"] = "val"
    pred_a_m1_test = pred_a_m1[pred_a_m1["split"] == "test"].copy()
    pred_a_m1_test["_eval_split"] = "test"
    pred_a_hold["_eval_split"] = "holdout"

    results["variants"]["A_original_m1"] = {
        "description": "Reuse m1_embargo_v1 models (no sales_at_origin; ES via rmse on all models)",
        "best_iterations": {
            "tweedie": int(models_a["tweedie"].best_iteration_ or 0),
            "q50": int(models_a["q50"].best_iteration_ or 0),
            "q90": int(models_a["q90"].best_iteration_ or 0),
        },
        "es_meta": {
            "tweedie": "rmse (+ objective defaults as applicable)",
            "q50": "rmse and quantile both monitored (first_metric_only=False)",
            "q90": "rmse and quantile both monitored (first_metric_only=False)",
        },
        "m1_window_from_saved_metrics": {
            "val": m1_metrics["val"],
            "test": m1_metrics["test"],
        },
        "m1_window_recomputed": {
            "val": eval_window(pred_a_m1_val, "val"),
            "test": eval_window(pred_a_m1_test, "test"),
        },
        "holdout": eval_window(pred_a_hold, "holdout"),
    }

    # ---------- Variant B: sales_at_origin ----------
    print("Variant B: train with sales_at_origin...")
    X_train_b, feats_b = features_for(train_df, True)
    X_val_b, _ = features_for(val_es_df, True)
    X_val_b = X_val_b[feats_b]
    y_train = train_df["target_h4"]
    y_val = val_es_df["target_h4"]

    t1 = time.time()
    tw_b, meta_tw_b = train_lgbm(
        X_train_b, y_train, X_val_b, y_val,
        {**LGBM_PARAMS, "objective": "tweedie", "tweedie_variance_power": 1.2},
        eval_metric="rmse",
        first_metric_only=True,
    )
    q50_b, meta_q50_b = train_lgbm(
        X_train_b, y_train, X_val_b, y_val,
        {**LGBM_PARAMS, "objective": "quantile", "alpha": 0.5},
        eval_metric="rmse",
        first_metric_only=False,  # preserve M1 quantile ES protocol for B
    )
    q90_b, meta_q90_b = train_lgbm(
        X_train_b, y_train, X_val_b, y_val,
        {**LGBM_PARAMS, "objective": "quantile", "alpha": 0.9},
        eval_metric="rmse",
        first_metric_only=False,
    )
    t_b = time.time() - t1
    models_b = {"tweedie": tw_b, "q50": q50_b, "q90": q90_b}
    for name, m in models_b.items():
        joblib.dump(m, OUT_MODELS / f"B_{name}.pkl")

    pred_b_m1 = predict_frame(m1_eval, models_b, feats_b, True)
    pred_b_hold = predict_frame(holdout_base, models_b, feats_b, True)
    pred_b_val = pred_b_m1[pred_b_m1["split"].isin(["val_es", "val_eval_hold"])].assign(_eval_split="val")
    pred_b_test = pred_b_m1[pred_b_m1["split"] == "test"].assign(_eval_split="test")
    pred_b_hold = pred_b_hold.assign(_eval_split="holdout")

    results["variants"]["B_sales_at_origin"] = {
        "description": "Add sales_at_origin=y(t); keep M1 ES protocol (rmse; quantiles monitor rmse+quantile)",
        "feature_delta": ["sales_at_origin"],
        "n_features": len(feats_b),
        "train_sec": t_b,
        "best_iterations": {k: int(v.best_iteration_ or 0) for k, v in models_b.items()},
        "es_meta": {"tweedie": meta_tw_b, "q50": meta_q50_b, "q90": meta_q90_b},
        "m1_window_exploratory": {
            "val": eval_window(pred_b_val, "val"),
            "test": eval_window(pred_b_test, "test"),
        },
        "holdout": eval_window(pred_b_hold, "holdout"),
    }

    # ---------- Variant C: from B + pinball ES for quantiles ----------
    print("Variant C: sales_at_origin + quantile pinball early stopping...")
    t1 = time.time()
    # Tweedie unchanged protocol vs B (same data) — retrain for clean artifact pairing
    tw_c, meta_tw_c = train_lgbm(
        X_train_b, y_train, X_val_b, y_val,
        {**LGBM_PARAMS, "objective": "tweedie", "tweedie_variance_power": 1.2},
        eval_metric="rmse",
        first_metric_only=True,
    )
    q50_c, meta_q50_c = train_lgbm(
        X_train_b, y_train, X_val_b, y_val,
        {**LGBM_PARAMS, "objective": "quantile", "alpha": 0.5},
        eval_metric="quantile",
        first_metric_only=True,
    )
    q90_c, meta_q90_c = train_lgbm(
        X_train_b, y_train, X_val_b, y_val,
        {**LGBM_PARAMS, "objective": "quantile", "alpha": 0.9},
        eval_metric="quantile",
        first_metric_only=True,
    )
    t_c = time.time() - t1
    models_c = {"tweedie": tw_c, "q50": q50_c, "q90": q90_c}
    for name, m in models_c.items():
        joblib.dump(m, OUT_MODELS / f"C_{name}.pkl")

    pred_c_m1 = predict_frame(m1_eval, models_c, feats_b, True)
    pred_c_hold = predict_frame(holdout_base, models_c, feats_b, True)
    pred_c_val = pred_c_m1[pred_c_m1["split"].isin(["val_es", "val_eval_hold"])].assign(_eval_split="val")
    pred_c_test = pred_c_m1[pred_c_m1["split"] == "test"].assign(_eval_split="test")
    pred_c_hold = pred_c_hold.assign(_eval_split="holdout")

    results["variants"]["C_sales_at_origin_quantile_es"] = {
        "description": (
            "From B: Q50/Q90 early stopping uses eval_metric='quantile' with first_metric_only=True "
            "(pinball/quantile loss governs selection). Tweedie remains RMSE-selected."
        ),
        "feature_delta": ["sales_at_origin"],
        "n_features": len(feats_b),
        "train_sec": t_c,
        "best_iterations": {k: int(v.best_iteration_ or 0) for k, v in models_c.items()},
        "es_meta": {"tweedie": meta_tw_c, "q50": meta_q50_c, "q90": meta_q90_c},
        "m1_window_exploratory": {
            "val": eval_window(pred_c_val, "val"),
            "test": eval_window(pred_c_test, "test"),
        },
        "holdout": eval_window(pred_c_hold, "holdout"),
    }

    # Save predictions for B/C holdout + test
    pred_b_test.to_parquet(OUT_REPORTS / "B_predictions_m1_test.parquet", index=False)
    pred_c_test.to_parquet(OUT_REPORTS / "C_predictions_m1_test.parquet", index=False)
    pred_b_hold.to_parquet(OUT_REPORTS / "B_predictions_holdout.parquet", index=False)
    pred_c_hold.to_parquet(OUT_REPORTS / "C_predictions_holdout.parquet", index=False)
    pred_a_hold.to_parquet(OUT_REPORTS / "A_predictions_holdout.parquet", index=False)

    results["timings_sec"] = {"total": time.time() - t0, "B_train": t_b, "C_train": t_c}
    results["feature_cols_B_C"] = feats_b
    (OUT_REPORTS / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT_REPORTS / "implementation_findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")

    # Compact CSV comparison
    rows = []
    for var, key_window, window_name in [
        ("A_original_m1", "m1_window_recomputed", "m1_test"),
        ("A_original_m1", "holdout", "holdout"),
        ("B_sales_at_origin", "m1_window_exploratory", "m1_test"),
        ("B_sales_at_origin", "holdout", "holdout"),
        ("C_sales_at_origin_quantile_es", "m1_window_exploratory", "m1_test"),
        ("C_sales_at_origin_quantile_es", "holdout", "holdout"),
    ]:
        block = results["variants"][var]
        if key_window == "holdout":
            ev = block["holdout"]
        else:
            ev = block[key_window]["test"]
        for model in ["naive", "seasonal_naive", "tweedie_clip", "q50_clip"]:
            pm = ev["point"][model]
            rows.append(
                {
                    "variant": var,
                    "window": window_name,
                    "model": model,
                    "mae": pm["mae"],
                    "rmse": pm["rmse"],
                    "wape": pm["wape"],
                    "rel_mae_vs_naive": pm["rel_mae_vs_naive"],
                    "bias": pm["bias_mean_pred_minus_y"],
                }
            )
        rows.append(
            {
                "variant": var,
                "window": window_name,
                "model": "q90_clip_pinball",
                "mae": None,
                "rmse": None,
                "wape": None,
                "rel_mae_vs_naive": None,
                "bias": None,
                "pinball_q50": ev["quantile"]["q50_clip"]["pinball"],
                "pinball_q90": ev["quantile"]["q90_clip"]["pinball"],
                "cov_q50_le": ev["quantile"]["q50_clip"]["coverage_le"],
                "cov_q90_le": ev["quantile"]["q90_clip"]["coverage_le"],
                "crossing": ev["crossing_rate_clip"],
            }
        )
    pd.DataFrame(rows).to_csv(OUT_REPORTS / "comparison_summary.csv", index=False)
    print(json.dumps({"holdout": holdout_def, "best_iters": {
        "A": results["variants"]["A_original_m1"]["best_iterations"],
        "B": results["variants"]["B_sales_at_origin"]["best_iterations"],
        "C": results["variants"]["C_sales_at_origin_quantile_es"]["best_iterations"],
    }, "total_sec": results["timings_sec"]["total"]}, indent=2))


if __name__ == "__main__":
    main()
