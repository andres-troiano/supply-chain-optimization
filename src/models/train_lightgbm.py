from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

import yaml
from pandas.api.types import is_numeric_dtype


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def time_splits(df: pd.DataFrame, date_col: str, train_end: str, val_weeks: int, test_weeks: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_end_dt = pd.to_datetime(train_end)
    val_end_dt = train_end_dt + pd.to_timedelta(val_weeks * 7, unit="D")
    test_end_dt = val_end_dt + pd.to_timedelta(test_weeks * 7, unit="D")
    train = df[df[date_col] <= train_end_dt]
    valid = df[(df[date_col] > train_end_dt) & (df[date_col] <= val_end_dt)]
    test = df[(df[date_col] > val_end_dt) & (df[date_col] <= test_end_dt)]
    return train, valid, test


def make_supervised(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str,
    horizon_weeks: int,
) -> pd.DataFrame:
    # Predict y_{t+h} using features at time t
    df = df.sort_values(group_cols + ["wm_yr_wk"])  # ensure order
    df[f"target_h{horizon_weeks}"] = (
        df.groupby(group_cols, as_index=False, observed=True)[target_col].shift(-horizon_weeks)
    )
    return df


def select_features(df: pd.DataFrame, exclude_cols: List[str], categorical_code_cols: List[str], target_col: str, horizon_weeks: int) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    # Start from all columns minus explicit excludes and targets
    cols = [c for c in df.columns if c not in set(exclude_cols + [target_col, f"target_h{horizon_weeks}"])]
    # Keep strictly numeric columns; drop datetime/object/categorical
    kept = [c for c in cols if is_numeric_dtype(df[c])]
    X = df[kept].copy()
    y = df[f"target_h{horizon_weeks}"]
    # Cast categorical code cols to category dtype for LightGBM if present
    for c in categorical_code_cols:
        if c in X.columns:
            X[c] = X[c].astype("category")
    return X, y, kept


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom[denom == 0] = 1.0
    return float(np.mean(200.0 * np.abs(y_true - y_pred) / denom))


def smape_weighted(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    w = np.abs(y_true)
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom[denom == 0] = 1.0
    return float(200.0 * np.sum(w * np.abs(y_true - y_pred) / denom) / (np.sum(w) + 1e-12))


def compute_mase_scale(train_df: pd.DataFrame, group_cols: List[str], target_col: str) -> pd.DataFrame:
    # Mean absolute naive error (lag-1) per series on training data
    g = train_df.sort_values(group_cols + ["wm_yr_wk"]).groupby(group_cols, as_index=False, observed=True)
    diffs = g[target_col].diff().abs()
    scale = (
        pd.concat([train_df[group_cols], diffs.rename("diff")], axis=1)
        .groupby(group_cols, as_index=False, observed=True)["diff"].mean()
        .rename(columns={"diff": "mase_scale"})
    )
    scale["mase_scale"] = scale["mase_scale"].replace(0, np.nan)
    return scale


def mase(y_true: np.ndarray, y_pred: np.ndarray, scale: np.ndarray) -> float:
    # Guard against NaN/inf or non-positive scale
    bad = ~np.isfinite(scale) | (scale <= 0)
    scale_safe = np.where(bad, 1.0, scale)
    return float(np.mean(np.abs(y_true - y_pred) / scale_safe))


def plot_feature_importance(model: lgb.LGBMRegressor, feature_names: List[str], out_path: Path) -> None:
    importances = model.booster_.feature_importance(importance_type="gain")
    order = np.argsort(importances)[::-1][:30]
    plt.figure(figsize=(8, 10))
    plt.barh(np.array(feature_names)[order][::-1], importances[order][::-1])
    plt.title("LightGBM Feature Importance (gain)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def plot_forecast_sample(df: pd.DataFrame, date_col: str, actual_col: str, pred_col: str, out_path: Path, group_cols: List[str]) -> None:
    # Pick a frequent series
    keys = df.groupby(group_cols, observed=True).size().sort_values(ascending=False).index[0]
    mask = np.logical_and.reduce([df[c] == v for c, v in zip(group_cols, keys)])
    sample = df[mask].sort_values(date_col)
    plt.figure(figsize=(10, 4))
    plt.plot(sample[date_col], sample[actual_col], label="actual")
    plt.plot(sample[date_col], sample[pred_col], label="pred")
    plt.legend(); plt.title("Baseline forecast (sample series)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def train_and_evaluate(config_path: str) -> Dict:
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    split_cfg = cfg["split"]
    model_cfg = cfg["model"]

    df = pd.read_parquet(data_cfg["processed_parquet"])  # expects Stage 1

    # Supervised target for horizon
    df = make_supervised(df, group_cols=data_cfg["id_cols"], target_col=data_cfg["target_col"], horizon_weeks=model_cfg["horizon_weeks"])
    # Drop rows without target
    df = df.dropna(subset=[f"target_h{model_cfg['horizon_weeks']}"]).reset_index(drop=True)

    # Temporal split
    train, valid, test = time_splits(df, date_col=data_cfg["date_col"], **split_cfg)

    # Build matrices
    X_train, y_train, feat_cols = select_features(train, model_cfg["features_exclude"], model_cfg["categorical_code_cols"], data_cfg["target_col"], model_cfg["horizon_weeks"])
    X_valid, y_valid, _ = select_features(valid, model_cfg["features_exclude"], model_cfg["categorical_code_cols"], data_cfg["target_col"], model_cfg["horizon_weeks"])
    X_test, y_test, _ = select_features(test, model_cfg["features_exclude"], model_cfg["categorical_code_cols"], data_cfg["target_col"], model_cfg["horizon_weeks"])

    # Baseline P50 regression
    base_params = model_cfg["params"].copy()
    reg = lgb.LGBMRegressor(**base_params)
    reg.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    # Predictions
    valid_pred = reg.predict(X_valid, num_iteration=reg.best_iteration_)
    test_pred = reg.predict(X_test, num_iteration=reg.best_iteration_)

    # Metrics (overall)
    rmse_valid = float(np.sqrt(mean_squared_error(y_valid, valid_pred)))
    rmse_test = float(np.sqrt(mean_squared_error(y_test, test_pred)))
    smape_v = smape(y_valid.to_numpy(), valid_pred)
    smape_t = smape(y_test.to_numpy(), test_pred)

    # Active-period metrics (target > 0)
    v_mask = y_valid.to_numpy() > 0
    t_mask = y_test.to_numpy() > 0
    rmse_valid_active = float(np.sqrt(mean_squared_error(y_valid.to_numpy()[v_mask], valid_pred[v_mask]))) if v_mask.any() else float("nan")
    rmse_test_active = float(np.sqrt(mean_squared_error(y_test.to_numpy()[t_mask], test_pred[t_mask]))) if t_mask.any() else float("nan")
    smape_valid_active = smape(y_valid.to_numpy()[v_mask], valid_pred[v_mask]) if v_mask.any() else float("nan")
    smape_test_active = smape(y_test.to_numpy()[t_mask], test_pred[t_mask]) if t_mask.any() else float("nan")

    # Weighted sMAPE
    smape_w_valid = smape_weighted(y_valid.to_numpy(), valid_pred)
    smape_w_test = smape_weighted(y_test.to_numpy(), test_pred)

    # MASE: compute scale from training original target
    scale_df = compute_mase_scale(train, data_cfg["id_cols"], data_cfg["target_col"])
    # Attach scale to valid/test by group
    v_join = valid.merge(scale_df, on=data_cfg["id_cols"], how="left")
    t_join = test.merge(scale_df, on=data_cfg["id_cols"], how="left")
    mase_valid = mase(y_valid.to_numpy(), valid_pred, v_join["mase_scale"].to_numpy())
    mase_test = mase(y_test.to_numpy(), test_pred, t_join["mase_scale"].to_numpy())
    mase_valid_active = mase(y_valid.to_numpy()[v_mask], valid_pred[v_mask], v_join.loc[v_mask, "mase_scale"].to_numpy()) if v_mask.any() else float("nan")
    mase_test_active = mase(y_test.to_numpy()[t_mask], test_pred[t_mask], t_join.loc[t_mask, "mase_scale"].to_numpy()) if t_mask.any() else float("nan")

    metrics = {
        "rmse_valid": rmse_valid,
        "rmse_test": rmse_test,
        "smape_valid": smape_v,
        "smape_test": smape_t,
        "rmse_valid_active": rmse_valid_active,
        "rmse_test_active": rmse_test_active,
        "smape_valid_active": smape_valid_active,
        "smape_test_active": smape_test_active,
        "smape_weighted_valid": smape_w_valid,
        "smape_weighted_test": smape_w_test,
        "mase_valid": mase_valid,
        "mase_test": mase_test,
        "mase_valid_active": mase_valid_active,
        "mase_test_active": mase_test_active,
    }

    # Save artifacts
    models_dir = Path("models"); reports_dir = Path("reports")
    models_dir.mkdir(exist_ok=True); reports_dir.mkdir(exist_ok=True)

    import joblib
    joblib.dump(reg, models_dir / "lightgbm_baseline.pkl")
    plot_feature_importance(reg, feat_cols, reports_dir / "feature_importance.png")

    # Forecast plot (validation) and export validation predictions
    valid_out = valid.copy()
    valid_out["pred_p50"] = valid_pred
    plot_forecast_sample(valid_out, date_col=data_cfg["date_col"], actual_col=f"target_h{model_cfg['horizon_weeks']}", pred_col="pred_p50", out_path=reports_dir / "forecast_baseline.png", group_cols=data_cfg["id_cols"])

    # Quantile models
    q_models = {}
    if cfg.get("quantiles", {}).get("enabled", False):
        for alpha in cfg["quantiles"]["alphas"]:
            q_params = base_params.copy()
            q_params.update({"objective": "quantile", "alpha": alpha})
            q_reg = lgb.LGBMRegressor(**q_params)
            q_reg.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
            joblib.dump(q_reg, models_dir / ("lightgbm_p%02d.pkl" % int(alpha * 100)))
            q_models[str(alpha)] = {
                "best_iteration": int(q_reg.best_iteration_ if q_reg.best_iteration_ is not None else q_reg.n_estimators),
            }
            # Add quantile validation predictions to export
            q_valid_pred = q_reg.predict(X_valid, num_iteration=q_reg.best_iteration_)
            col = f"pred_p{int(alpha*100)}"
            valid_out[col] = q_valid_pred

    # Persist validation predictions for interactive analysis
    valid_out.to_parquet(reports_dir / "valid_predictions.parquet")

    # Write metrics JSON
    with open(reports_dir / "metrics_baseline.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    import argparse
    import logging

    parser = argparse.ArgumentParser(description="Train LightGBM baseline model (Stage 2)")
    parser.add_argument("--config", default="config/model_config.yaml")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    m = train_and_evaluate(args.config)
    print(json.dumps(m, indent=2))
