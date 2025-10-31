from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from src.data.aggregate_weekly import build_base_weekly_dataset
from src.data.load_m5 import load_config


def add_lag_features(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str,
    lags: Iterable[int],
) -> pd.DataFrame:
    df = df.sort_values(group_cols + ["wm_yr_wk"]).copy()
    for lag in lags:
        df[f"lag_{lag}"] = (
            df.groupby(group_cols, as_index=False)[target_col]
            .shift(lag)
            .astype("float32")
        )
    return df


def add_rolling_features(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str,
    windows: Iterable[int],
) -> pd.DataFrame:
    df = df.sort_values(group_cols + ["wm_yr_wk"]).copy()
    for w in windows:
        roll = (
            df.groupby(group_cols, as_index=False)[target_col]
            .rolling(window=w, min_periods=max(1, w // 2))
            .agg(["mean", "std"])
            .reset_index(level=0, drop=True)
        )
        df[f"rolling_mean_{w}"] = roll["mean"].astype("float32")
        df[f"rolling_std_{w}"] = roll["std"].astype("float32")
    return df


def add_calendar_features(df: pd.DataFrame, date_col: str = "week_start_date") -> pd.DataFrame:
    dt = pd.to_datetime(df[date_col])
    # weekofyear via isocalendar; returns a dataframe in recent pandas
    iso = dt.dt.isocalendar()
    df["weekofyear"] = iso.week.astype("int16")
    df["year"] = iso.year.astype("int16")
    df["month"] = dt.dt.month.astype("int8")
    df["quarter"] = dt.dt.quarter.astype("int8")
    # Cyclical encoding for week of year
    df["week_sin"] = np.sin(2 * np.pi * df["weekofyear"] / 52.0).astype("float32")
    df["week_cos"] = np.cos(2 * np.pi * df["weekofyear"] / 52.0).astype("float32")
    # A coarse weekend flag at week level (set to 1 for all, weeks include weekends)
    df["is_weekend"] = 1
    return df


def add_price_features(
    df: pd.DataFrame,
    group_cols: List[str],
    price_col: str = "avg_price",
    lookback_weeks: int = 8,
) -> pd.DataFrame:
    df = df.sort_values(group_cols + ["wm_yr_wk"]).copy()
    df["price_change_rate"] = (
        df.groupby(group_cols, as_index=False)[price_col]
        .pct_change()
        .fillna(0.0)
        .clip(-2.0, 2.0)
        .astype("float32")
    )
    median_price = (
        df.groupby(group_cols, as_index=False)[price_col]
        .rolling(window=lookback_weeks, min_periods=max(1, lookback_weeks // 2))
        .median()
        .reset_index(level=0, drop=True)
    )
    df["is_discounted"] = (df[price_col] < median_price * 0.98).astype("int8")
    return df


def encode_categoricals(
    df: pd.DataFrame,
    columns: List[str],
    encodings_output_path: str,
) -> pd.DataFrame:
    encodings: Dict[str, Dict[str, int]] = {}
    for col in columns:
        df[col] = df[col].astype("category")
        df[f"{col}_id"] = df[col].cat.codes.astype("int32")
        encodings[col] = {str(cat): int(code) for cat, code in zip(df[col].cat.categories, range(len(df[col].cat.categories)))}

    with open(encodings_output_path, "w", encoding="utf-8") as f:
        json.dump(encodings, f, indent=2)
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    # Prices: forward fill within series
    df["avg_price"] = df.groupby(["store_id", "item_id"], as_index=False)["avg_price"].ffill()
    # Sales: missing -> 0
    df["weekly_sales"] = df["weekly_sales"].fillna(0).astype("int16")
    # Events: fill with neutral values
    for col in ("event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        if col in df:
            df[col] = df[col].cat.add_categories(["none"]).fillna("none") if str(df[col].dtype) == "category" else df[col].fillna("none")
    # Numeric NA
    num_cols = df.select_dtypes(include=["float32", "float64", "int16", "int32"]).columns
    df[num_cols] = df[num_cols].fillna(0)
    return df


def generate_schema(df: pd.DataFrame) -> Dict[str, Dict[str, int | str]]:
    return {
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
    }


def build_features_and_export(config: Dict) -> pd.DataFrame:
    # Build base weekly dataset
    weekly = build_base_weekly_dataset(config)

    # Handle missing early to stabilize further features
    weekly = handle_missing(weekly)

    # Core group key for time-series features
    group_cols = ["store_id", "item_id"]

    # Lags and rolling stats on target
    lags = config["features"]["lags"]
    windows = config["features"]["rolling_windows"]
    weekly = add_lag_features(weekly, group_cols, target_col="weekly_sales", lags=lags)
    weekly = add_rolling_features(weekly, group_cols, target_col="weekly_sales", windows=windows)

    # Calendar & cyclical features
    weekly = add_calendar_features(weekly, date_col=config["aggregation"]["week_start_date_col"]) 

    # Price-based features
    weekly = add_price_features(
        weekly,
        group_cols,
        price_col="avg_price",
        lookback_weeks=config["features"].get("price_lookback_weeks", 8),
    )

    # Categorical encodings and persistence
    enc_path = config["encodings_output"]
    Path(enc_path).parent.mkdir(parents=True, exist_ok=True)
    weekly = encode_categoricals(weekly, ["store_id", "dept_id", "cat_id", "item_id"], encodings_output_path=enc_path)

    # Export parquet and schema
    out_parquet = config["output_parquet"]
    out_dir = Path(out_parquet).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(out_parquet)

    schema_path = config["schema_output"]
    schema = generate_schema(weekly)
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)

    return weekly


def maybe_generate_profile(config: Dict, df: pd.DataFrame) -> None:
    if not config.get("runtime", {}).get("generate_profile_report", False):
        return
    try:
        from ydata_profiling import ProfileReport  # type: ignore
    except Exception:
        print("ydata-profiling not installed; skipping profile report.")
        return
    report_path = config["runtime"].get("profile_report_output", "reports/eda_overview.html")
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    profile = ProfileReport(df.sample(min(50000, len(df))), title="Stage 1 EDA Overview", minimal=True)
    profile.to_file(report_path)
    print(f"Saved EDA profile to {report_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build features and export final Stage 1 parquet")
    parser.add_argument("--config", default="config/data_config.yaml", help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = build_features_and_export(cfg)
    maybe_generate_profile(cfg, df)
    print(f"Wrote final dataset to {cfg['output_parquet']}")
