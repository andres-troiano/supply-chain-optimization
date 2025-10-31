from typing import Dict

import pandas as pd

from .load_m5 import load_all, load_config, check_keys


def melt_sales_to_long(sales_wide: pd.DataFrame) -> pd.DataFrame:
    id_vars = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    ]
    value_vars = [c for c in sales_wide.columns if c.startswith("d_")]
    sales_long = sales_wide.melt(id_vars=id_vars, value_vars=value_vars, var_name="d", value_name="sales")
    # Ensure integer type for sales
    sales_long["sales"] = sales_long["sales"].astype("int16")
    return sales_long


def attach_calendar(sales_long: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    keep_cols = [
        "d",
        "date",
        "wm_yr_wk",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    ]
    cal = calendar[keep_cols].copy()
    df = sales_long.merge(cal, on="d", how="left")

    # Derive a store-specific SNAP flag using the store's state
    state_to_snap_col = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}
    def compute_snap_flag(row: pd.Series) -> int:
        snap_col = state_to_snap_col.get(str(row["state_id"]))
        return int(row[snap_col]) if snap_col in row else 0

    df["snap_flag"] = df.apply(compute_snap_flag, axis=1).astype("int8")
    return df


def aggregate_weekly(df: pd.DataFrame, week_key: str, week_start_date_col: str, calendar: pd.DataFrame) -> pd.DataFrame:
    # Compute canonical start date per week from calendar
    wk_to_start = calendar.groupby(week_key, as_index=True)["date"].min().rename(week_start_date_col)
    # Aggregate daily -> weekly
    group_cols = ["store_id", "item_id", "dept_id", "cat_id", "state_id", week_key]
    weekly = (
        df.groupby(group_cols, as_index=False)["sales"].sum()
        .rename(columns={"sales": "weekly_sales"})
    )
    weekly = weekly.merge(wk_to_start.reset_index(), on=week_key, how="left")
    return weekly


def merge_prices(weekly: pd.DataFrame, prices: pd.DataFrame, week_key: str) -> pd.DataFrame:
    price_grp = (
        prices.groupby(["store_id", "item_id", week_key], as_index=False)["sell_price"].mean()
        .rename(columns={"sell_price": "avg_price"})
    )
    out = weekly.merge(price_grp, on=["store_id", "item_id", week_key], how="left")
    return out


def build_base_weekly_dataset(config: Dict) -> pd.DataFrame:
    sales, calendar, prices = load_all(config)
    check_keys(sales, calendar, prices)

    sales_long = melt_sales_to_long(sales)
    with_cal = attach_calendar(sales_long, calendar)
    weekly = aggregate_weekly(
        with_cal,
        week_key=config["aggregation"]["week_key"],
        week_start_date_col=config["aggregation"]["week_start_date_col"],
        calendar=calendar,
    )
    weekly_with_price = merge_prices(weekly, prices, week_key=config["aggregation"]["week_key"])
    return weekly_with_price


__all__ = [
    "melt_sales_to_long",
    "attach_calendar",
    "aggregate_weekly",
    "merge_prices",
    "build_base_weekly_dataset",
]


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Build weekly dataset; optionally run full feature pipeline")
    parser.add_argument("--config", default="config/data_config.yaml", help="Path to YAML config")
    parser.add_argument("--with-features", action="store_true", help="If set, build features and export final parquet")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df_weekly = build_base_weekly_dataset(cfg)

    out_dir = Path(cfg["processed_data_dir"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_out = out_dir / "m5_weekly_base.parquet"
    df_weekly.to_parquet(base_out)
    print(f"Wrote base weekly dataset to {base_out}")

    if args.with_features:
        # Lazy import to avoid circular dependencies
        from src.features.build_features import build_features_and_export, maybe_generate_profile
        final_df = build_features_and_export(cfg)
        maybe_generate_profile(cfg, final_df)
        print(f"Wrote final dataset with features to {cfg['output_parquet']}")
