import os
import logging
from typing import Dict, Tuple

import pandas as pd
import yaml


logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    logger.info("Loaded config from %s", config_path)
    return cfg


def _sales_dtypes() -> Dict[str, str]:
    # Core id columns as category to reduce memory
    return {
        "id": "category",
        "item_id": "category",
        "dept_id": "category",
        "cat_id": "category",
        "store_id": "category",
        "state_id": "category",
    }


def _calendar_dtypes() -> Dict[str, str]:
    return {
        "wm_yr_wk": "int32",
        "event_name_1": "category",
        "event_type_1": "category",
        "event_name_2": "category",
        "event_type_2": "category",
        "weekday": "category",
        "d": "category",
        "snap_CA": "int8",
        "snap_TX": "int8",
        "snap_WI": "int8",
    }


def _prices_dtypes() -> Dict[str, str]:
    return {
        "store_id": "category",
        "item_id": "category",
        "wm_yr_wk": "int32",
        "sell_price": "float32",
    }


def load_sales_csv(sales_path: str) -> pd.DataFrame:
    if not os.path.exists(sales_path):
        raise FileNotFoundError(f"Missing file: {sales_path}. Place M5 CSVs under data/raw.")
    logger.info("Reading sales CSV: %s", sales_path)
    # Read in a memory-efficient way; let pandas infer d_ columns lazily
    df = pd.read_csv(sales_path, dtype=_sales_dtypes())
    # Downcast daily columns to int16 to reduce memory
    day_cols = [c for c in df.columns if c.startswith("d_")]
    for c in day_cols:
        df[c] = pd.to_numeric(df[c], downcast="integer").astype("int16")
    logger.info("Sales loaded: shape=%s (downcasted %d day columns to int16)", df.shape, len(day_cols))
    return df


def load_calendar_csv(calendar_path: str) -> pd.DataFrame:
    if not os.path.exists(calendar_path):
        raise FileNotFoundError(f"Missing file: {calendar_path}. Place M5 CSVs under data/raw.")
    logger.info("Reading calendar CSV: %s", calendar_path)
    df = pd.read_csv(calendar_path, dtype=_calendar_dtypes(), parse_dates=["date"])
    logger.info("Calendar loaded: shape=%s", df.shape)
    return df


def load_prices_csv(prices_path: str) -> pd.DataFrame:
    if not os.path.exists(prices_path):
        raise FileNotFoundError(f"Missing file: {prices_path}. Place M5 CSVs under data/raw.")
    logger.info("Reading prices CSV: %s", prices_path)
    df = pd.read_csv(prices_path, dtype=_prices_dtypes())
    logger.info("Prices loaded: shape=%s", df.shape)
    return df


def load_all(config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    files = config["files"]
    logger.info("Loading all M5 files from config")
    sales = load_sales_csv(files["sales"])  # wide format
    calendar = load_calendar_csv(files["calendar"])  # daily mapping
    prices = load_prices_csv(files["prices"])  # weekly prices
    logger.info("Loaded: sales=%s calendar=%s prices=%s", sales.shape, calendar.shape, prices.shape)
    return sales, calendar, prices


def check_keys(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame) -> None:
    # Basic consistency checks
    required_sales_cols = {"item_id", "store_id"}
    if not required_sales_cols.issubset(sales.columns):
        missing = required_sales_cols - set(sales.columns)
        raise ValueError(f"Sales CSV missing required columns: {missing}")

    for col in ("wm_yr_wk", "d"):
        if col not in calendar.columns:
            raise ValueError(f"Calendar CSV missing '{col}' column")

    for col in ("item_id", "store_id", "wm_yr_wk", "sell_price"):
        if col not in prices.columns:
            raise ValueError(f"Sell prices CSV missing '{col}' column")
    logger.info("Key checks passed for sales/calendar/prices")


__all__ = [
    "load_config",
    "load_sales_csv",
    "load_calendar_csv",
    "load_prices_csv",
    "load_all",
    "check_keys",
]
