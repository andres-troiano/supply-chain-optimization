from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List
import logging

import numpy as np
import pandas as pd

from src.data.aggregate_weekly import build_base_weekly_dataset
from src.data.load_m5 import load_config, load_calendar_csv

logger = logging.getLogger(__name__)


def add_lag_features(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str,
    lags: Iterable[int],
) -> pd.DataFrame:
    logger.info("Adding lag features: %s", list(lags))
    df = df.sort_values(group_cols + ["wm_yr_wk"]).reset_index(drop=True).copy()
    for lag in lags:
        df[f"lag_{lag}"] = (
            df.groupby(group_cols, as_index=False, observed=True)[target_col]
            .shift(lag)
            .astype("float32")
        )
    logger.info("Lag features added")
    return df


def add_rolling_features(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str,
    windows: Iterable[int],
) -> pd.DataFrame:
    logger.info("Adding rolling features: windows=%s", list(windows))
    df = df.sort_values(group_cols + ["wm_yr_wk"]).reset_index(drop=True).copy()
    for w in windows:
        roll = (
            df.groupby(group_cols, as_index=False, observed=True)[target_col]
            .rolling(window=w, min_periods=max(1, w // 2))
            .agg(["mean", "std"])
            .reset_index(level=0, drop=True)
        )
        df[f"rolling_mean_{w}"] = roll["mean"].astype("float32").to_numpy()
        df[f"rolling_std_{w}"] = roll["std"].astype("float32").to_numpy()
    logger.info("Rolling features added")
    return df


def add_additional_lags_and_windows(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str,
    base_lags: Iterable[int],
    base_windows: Iterable[int],
) -> pd.DataFrame:
    # Ensure 26 and 52 are present
    lags = sorted({*base_lags, 26, 52})
    windows = sorted({*base_windows, 26, 52})
    df = add_lag_features(df, group_cols, target_col, lags)
    df = add_rolling_features(df, group_cols, target_col, windows)
    return df


def add_calendar_features(df: pd.DataFrame, date_col: str = "week_start_date") -> pd.DataFrame:
    logger.info("Adding calendar features from %s", date_col)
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
    logger.info("Calendar features added")
    return df


def add_price_features(
    df: pd.DataFrame,
    group_cols: List[str],
    price_col: str = "avg_price",
    lookback_weeks: int = 8,
) -> pd.DataFrame:
    logger.info("Adding price features (lookback=%d)", lookback_weeks)
    df = df.sort_values(group_cols + ["wm_yr_wk"]).reset_index(drop=True).copy()
    # Ensure numeric dtype for price
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce").astype("float32")

    # Price change rate per series
    df["price_change_rate"] = (
        df.groupby(group_cols, as_index=False, observed=True)[price_col]
        .pct_change()
        .fillna(0.0)
        .clip(-2.0, 2.0)
        .astype("float32")
    )

    # Rolling median price per series, aligned to df index
    half = max(1, lookback_weeks // 2)
    rolling_median = (
        df.groupby(group_cols, as_index=False, observed=True)[price_col]
        .transform(lambda s: s.rolling(window=lookback_weeks, min_periods=half).median())
        .astype("float32")
    )
    df["is_discounted"] = (df[price_col] < (rolling_median * 0.98)).astype("int8")
    logger.info("Price features added")
    return df


def add_demand_activity_features(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    logger.info("Adding demand activity indicators")
    df = df.sort_values(group_cols + ["wm_yr_wk"]).reset_index(drop=True)
    # is_active: 1 after first non-zero sale occurs
    active_flag = df["weekly_sales"].gt(0).astype("int8")
    df["is_active"] = (
        active_flag.groupby([df[c] for c in group_cols], observed=True).cummax().astype("int8")
    )
    # zero_run_length: consecutive zeros up to t
    def zero_run_length(series: pd.Series) -> pd.Series:
        z = (series == 0).astype("int8")
        seg = (~z.astype(bool)).cumsum()
        run = z.groupby(seg).cumsum() * z
        return run.astype("int16")
    df["zero_run_length"] = (
        df.groupby(group_cols, observed=True)["weekly_sales"].transform(zero_run_length)
    )
    # active_ratio_12: fraction of non-zero in last 12 weeks (use transform to preserve index)
    df["active_ratio_12"] = (
        df.groupby(group_cols, observed=True)["weekly_sales"]
        .transform(lambda s: s.gt(0).rolling(window=12, min_periods=6).mean())
        .astype("float32")
    )
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Adding price-sales interaction features")
    if "lag_1" in df.columns:
        df["lag_1_x_price"] = (df["lag_1"].astype("float32") * df["avg_price"].astype("float32")).astype("float32")
        if "is_discounted" in df.columns:
            df["is_discounted_x_lag1"] = (df["is_discounted"].astype("int8") * df["lag_1"].fillna(0).astype("float32")).astype("float32")
    return df


def add_group_rolling_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Adding dept/store rolling aggregates")
    # Department-level rolling mean of weekly_sales
    dept_week = (
        df.groupby(["dept_id", "wm_yr_wk"], as_index=False, observed=True)["weekly_sales"].sum()
        .rename(columns={"weekly_sales": "dept_week_sales"})
        .sort_values(["dept_id", "wm_yr_wk"]) 
    )
    for w in (4, 12, 26, 52):
        dept_week[f"dept_roll_mean_{w}"] = (
            dept_week.groupby("dept_id", observed=True)["dept_week_sales"].rolling(window=w, min_periods=max(2, w//2)).mean().reset_index(level=0, drop=True).astype("float32")
        )
    df = df.merge(
        dept_week[["dept_id", "wm_yr_wk", "dept_roll_mean_4", "dept_roll_mean_12", "dept_roll_mean_26", "dept_roll_mean_52"]],
        on=["dept_id", "wm_yr_wk"], how="left"
    )

    # Store-level rolling mean
    store_week = (
        df.groupby(["store_id", "wm_yr_wk"], as_index=False, observed=True)["weekly_sales"].sum()
        .rename(columns={"weekly_sales": "store_week_sales"})
        .sort_values(["store_id", "wm_yr_wk"]) 
    )
    for w in (4, 12, 26, 52):
        store_week[f"store_roll_mean_{w}"] = (
            store_week.groupby("store_id", observed=True)["store_week_sales"].rolling(window=w, min_periods=max(2, w//2)).mean().reset_index(level=0, drop=True).astype("float32")
        )
    df = df.merge(
        store_week[["store_id", "wm_yr_wk", "store_roll_mean_4", "store_roll_mean_12", "store_roll_mean_26", "store_roll_mean_52"]],
        on=["store_id", "wm_yr_wk"], how="left"
    )
    return df


def add_snap_event_features(df: pd.DataFrame, config: Dict) -> pd.DataFrame:
    logger.info("Adding SNAP and event proximity features")
    # SNAP rolling
    df = df.sort_values(["store_id", "wm_yr_wk"]).reset_index(drop=True)
    if "snap_flag" in df.columns:
        df["snap_flag_lag1"] = df.groupby(["store_id"], observed=True)["snap_flag"].shift(1).fillna(0).astype("int8")
        df["snap_rolling_4"] = (
            df.groupby(["store_id"], observed=True)["snap_flag"]
            .transform(lambda s: s.rolling(window=4, min_periods=1).sum())
            .astype("int16")
        )

    # Event proximity from calendar
    cal = load_calendar_csv(config["files"]["calendar"]) 
    wk_event = (
        cal.groupby("wm_yr_wk", as_index=False)
        .agg(
            is_event_week=("event_name_1", lambda s: int(s.notna().any()))
        )
    )
    # Compute weeks since/until event
    wk_event = wk_event.sort_values("wm_yr_wk").reset_index(drop=True)
    weeks = wk_event["wm_yr_wk"].to_numpy()
    is_event = wk_event["is_event_week"].to_numpy().astype(bool)
    idx = np.arange(len(weeks))
    # Since last event
    last_event_idx = np.where(is_event, idx, -np.inf)
    last_fwd = np.maximum.accumulate(last_event_idx)
    weeks_since = idx - np.where(np.isfinite(last_fwd), last_fwd, idx)
    # Until next event
    next_event_idx = np.where(is_event, idx, np.inf)
    next_back = np.minimum.accumulate(next_event_idx[::-1])[::-1]
    weeks_until = np.where(np.isfinite(next_back), next_back, idx) - idx
    wk_event["weeks_since_event"] = weeks_since.astype("int16")
    wk_event["weeks_until_event"] = weeks_until.astype("int16")

    df = df.merge(wk_event[["wm_yr_wk", "is_event_week", "weeks_since_event", "weeks_until_event"]], on="wm_yr_wk", how="left")
    df["is_event_week"] = df["is_event_week"].fillna(0).astype("int8")
    df[["weeks_since_event", "weeks_until_event"]] = df[["weeks_since_event", "weeks_until_event"]].fillna(0).astype("int16")
    return df


def add_normalized_lags(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Adding normalized lags by rolling means")
    candidates_lag = [k for k in (1, 4, 12, 26, 52) if f"lag_{k}" in df.columns]
    for w in (12, 26, 52):
        mean_col = f"rolling_mean_{w}"
        if mean_col in df.columns:
            for k in candidates_lag:
                df[f"lag_{k}_norm_{w}"] = (df[f"lag_{k}"] / (df[mean_col].replace(0, np.nan))).astype("float32").fillna(0.0)
    return df


def add_category_month_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Adding cross-category month seasonality features")
    if "month" not in df.columns:
        return df
    cat_month = (
        df.groupby(["cat_id", "month"], as_index=False, observed=True)["weekly_sales"].mean()
        .rename(columns={"weekly_sales": "cat_month_avg"})
    )
    df = df.merge(cat_month, on=["cat_id", "month"], how="left")
    df["cat_month_avg"] = df["cat_month_avg"].astype("float32")
    return df


def encode_categoricals(
    df: pd.DataFrame,
    columns: List[str],
    encodings_output_path: str,
) -> pd.DataFrame:
    logger.info("Encoding categoricals: %s", columns)
    encodings: Dict[str, Dict[str, int]] = {}
    for col in columns:
        df[col] = df[col].astype("category")
        df[f"{col}_id"] = df[col].cat.codes.astype("int32")
        encodings[col] = {str(cat): int(code) for cat, code in zip(df[col].cat.categories, range(len(df[col].cat.categories)))}

    with open(encodings_output_path, "w", encoding="utf-8") as f:
        json.dump(encodings, f, indent=2)
    logger.info("Saved encodings to %s", encodings_output_path)
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Handling missing values and type normalization")
    # Prices: forward fill within series
    df["avg_price"] = df.groupby(["store_id", "item_id"], as_index=False, observed=True)["avg_price"].ffill()
    # Sales: missing -> 0
    df["weekly_sales"] = df["weekly_sales"].fillna(0).astype("int16")
    # Events: fill with neutral values
    for col in ("event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        if col in df:
            df[col] = df[col].cat.add_categories(["none"]).fillna("none") if str(df[col].dtype) == "category" else df[col].fillna("none")
    # Numeric NA
    num_cols = df.select_dtypes(include=["float32", "float64", "int16", "int32"]).columns
    df[num_cols] = df[num_cols].fillna(0)
    logger.info("Missing values handled")
    return df


def generate_schema(df: pd.DataFrame) -> Dict[str, Dict[str, int | str]]:
    return {
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
    }


def build_features_and_export(config: Dict) -> pd.DataFrame:
    logger.info("Building features and exporting final dataset")
    # Build base weekly dataset
    weekly = build_base_weekly_dataset(config)

    # Handle missing early to stabilize further features
    weekly = handle_missing(weekly)

    # Core group key for time-series features
    group_cols = ["store_id", "item_id"]

    # Lags and rolling stats on target (+ include 26, 52)
    lags = config["features"]["lags"]
    windows = config["features"]["rolling_windows"]
    weekly = add_additional_lags_and_windows(weekly, group_cols, target_col="weekly_sales", base_lags=lags, base_windows=windows)

    # Calendar & cyclical features
    weekly = add_calendar_features(weekly, date_col=config["aggregation"]["week_start_date_col"]) 

    # Price-based features
    weekly = add_price_features(
        weekly,
        group_cols,
        price_col="avg_price",
        lookback_weeks=config["features"].get("price_lookback_weeks", 8),
    )

    # Demand activity features
    weekly = add_demand_activity_features(weekly, group_cols)

    # Interactions
    weekly = add_interaction_features(weekly)

    # Group rolling aggregates (dept/store)
    weekly = add_group_rolling_aggregates(weekly)

    # SNAP + Event proximity features
    weekly = add_snap_event_features(weekly, config)

    # Normalized lags
    weekly = add_normalized_lags(weekly)

    # Cross-category monthly averages
    weekly = add_category_month_seasonality(weekly)

    # Categorical encodings and persistence
    enc_path = config["encodings_output"]
    Path(enc_path).parent.mkdir(parents=True, exist_ok=True)
    weekly = encode_categoricals(weekly, ["store_id", "dept_id", "cat_id", "item_id"], encodings_output_path=enc_path)

    # Export parquet and schema
    out_parquet = config["output_parquet"]
    out_dir = Path(out_parquet).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(out_parquet)
    logger.info("Wrote final parquet to %s", out_parquet)

    schema_path = config["schema_output"]
    schema = generate_schema(weekly)
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    logger.info("Wrote schema to %s", schema_path)

    return weekly


def maybe_generate_profile(config: Dict, df: pd.DataFrame) -> None:
    if not config.get("runtime", {}).get("generate_profile_report", False):
        return
    try:
        from ydata_profiling import ProfileReport  # type: ignore
    except Exception:
        logger.warning("ydata-profiling not installed; skipping profile report.")
        return
    report_path = config["runtime"].get("profile_report_output", "reports/eda_overview.html")
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    profile = ProfileReport(df.sample(min(50000, len(df))), title="Stage 1 EDA Overview", minimal=True)
    profile.to_file(report_path)
    logger.info("Saved EDA profile to %s", report_path)


if __name__ == "__main__":
    import argparse
    import logging

    parser = argparse.ArgumentParser(description="Build features and export final Stage 1 parquet")
    parser.add_argument("--config", default="config/data_config.yaml", help="Path to YAML config")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], help="Logging level")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("Starting feature build")
    cfg = load_config(args.config)
    df = build_features_and_export(cfg)
    maybe_generate_profile(cfg, df)
    logger.info("Completed Stage 1. Final dataset: %s", cfg['output_parquet'])
