from typing import Dict

import logging
import pandas as pd

from .load_m5 import load_all, load_config, check_keys

logger = logging.getLogger(__name__)


def melt_sales_to_long(sales_wide: pd.DataFrame) -> pd.DataFrame:
    logger.info("Melting sales wide to long format...")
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
    logger.info("Melt complete: shape=%s", sales_long.shape)
    return sales_long


def compute_week_groups(calendar: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Build mapping of wm_yr_wk -> list of day columns (e.g., ['d_1', 'd_2', ...])
    and a week-level metadata frame with week_start_date and weekly SNAP flags.
    """
    logger.info("Computing week groups from calendar...")
    # Ensure correct types
    cal = calendar[["d", "wm_yr_wk", "date", "snap_CA", "snap_TX", "snap_WI"]].copy()
    # Group day identifiers by week
    week_to_days = cal.groupby("wm_yr_wk")["d"].apply(list).to_dict()
    # Week-level metadata
    week_meta = cal.groupby("wm_yr_wk").agg(
        week_start_date=("date", "min"),
        snap_CA=("snap_CA", "max"),
        snap_TX=("snap_TX", "max"),
        snap_WI=("snap_WI", "max"),
    ).reset_index()
    logger.info("Computed %d week groups", len(week_to_days))
    return week_to_days, week_meta


def sum_daily_to_weekly_wide(sales_wide: pd.DataFrame, week_to_days: dict) -> pd.DataFrame:
    """Create a wide weekly DataFrame: id columns + one column per wm_yr_wk with row-wise sums.
    Avoids materializing daily long (~58M rows).
    """
    logger.info("Summing daily columns into weekly totals (wide)...")
    id_vars = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    # Compute all weekly sums first to avoid fragmented frame inserts
    week_keys = sorted(week_to_days.keys())
    week_sums: dict = {}
    for wk in week_keys:
        day_cols = week_to_days[wk]
        present = [c for c in day_cols if c in sales_wide.columns]
        if not present:
            continue
        week_sums[wk] = sales_wide[present].sum(axis=1).astype("int32")

    sums_df = pd.DataFrame(week_sums)
    weekly_wide = pd.concat([sales_wide[id_vars].reset_index(drop=True), sums_df.reset_index(drop=True)], axis=1)
    logger.info("Weekly wide shape: %s", weekly_wide.shape)
    return weekly_wide


def aggregate_weekly_from_wide(
    sales_wide: pd.DataFrame,
    calendar: pd.DataFrame,
    week_key: str,
    week_start_date_col: str,
) -> pd.DataFrame:
    # Build week groups and meta
    week_to_days, week_meta = compute_week_groups(calendar)
    weekly_wide = sum_daily_to_weekly_wide(sales_wide, week_to_days)

    id_vars = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    week_cols = [c for c in weekly_wide.columns if c not in id_vars]
    # Melt weekly wide to long
    logger.info("Melting weekly wide to long...")
    weekly_long = weekly_wide.melt(id_vars=id_vars, value_vars=week_cols, var_name=week_key, value_name="weekly_sales")
    # Join week meta (start date, SNAP flags)
    weekly = weekly_long.merge(week_meta.rename(columns={"week_start_date": week_start_date_col}), on=week_key, how="left")
    # Compute state-specific snap_flag without row-wise apply
    state_map = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}
    weekly["snap_flag"] = 0
    for state, col in state_map.items():
        mask = weekly["state_id"] == state
        if col in weekly:
            weekly.loc[mask, "snap_flag"] = weekly.loc[mask, col].astype("int8")
    weekly["snap_flag"] = weekly["snap_flag"].astype("int8")
    logger.info("Weekly aggregation complete: shape=%s", weekly.shape)
    return weekly


def merge_prices(weekly: pd.DataFrame, prices: pd.DataFrame, week_key: str) -> pd.DataFrame:
    logger.info("Merging average weekly prices...")
    price_grp = (
        prices.groupby(["store_id", "item_id", week_key], as_index=False, observed=True)["sell_price"].mean()
        .rename(columns={"sell_price": "avg_price"})
    )
    out = weekly.merge(price_grp, on=["store_id", "item_id", week_key], how="left")
    logger.info("Price merge complete: shape=%s", out.shape)
    return out


def build_base_weekly_dataset(config: Dict) -> pd.DataFrame:
    logger.info("Building base weekly dataset (memory-optimized)...")
    sales, calendar, prices = load_all(config)
    check_keys(sales, calendar, prices)

    weekly = aggregate_weekly_from_wide(
        sales,
        calendar,
        week_key=config["aggregation"]["week_key"],
        week_start_date_col=config["aggregation"]["week_start_date_col"],
    )
    weekly_with_price = merge_prices(weekly, prices, week_key=config["aggregation"]["week_key"])
    logger.info("Base weekly dataset built: shape=%s", weekly_with_price.shape)
    return weekly_with_price


__all__ = [
    "melt_sales_to_long",
    "compute_week_groups",
    "sum_daily_to_weekly_wide",
    "aggregate_weekly_from_wide",
    "merge_prices",
    "build_base_weekly_dataset",
]


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Build weekly dataset; optionally run full feature pipeline")
    parser.add_argument("--config", default="config/data_config.yaml", help="Path to YAML config")
    parser.add_argument("--with-features", action="store_true", help="If set, build features and export final parquet")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], help="Logging level")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("Starting weekly dataset build (with_features=%s)", args.with_features)

    cfg = load_config(args.config)
    df_weekly = build_base_weekly_dataset(cfg)

    out_dir = Path(cfg["processed_data_dir"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_out = out_dir / "m5_weekly_base.parquet"
    df_weekly.to_parquet(base_out)
    logger.info("Wrote base weekly dataset to %s", base_out)

    if args.with_features:
        # Lazy import to avoid circular dependencies
        from src.features.build_features import build_features_and_export, maybe_generate_profile
        final_df = build_features_and_export(cfg)
        maybe_generate_profile(cfg, final_df)
        logger.info("Wrote final dataset with features to %s", cfg['output_parquet'])
