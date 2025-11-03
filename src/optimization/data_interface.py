from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd


def load_quantile_forecasts(path: Optional[str]) -> Optional[pd.DataFrame]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_parquet(p) if p.suffix.endswith("parquet") else pd.read_csv(p)
    expected_cols = {"item_id", "store_id", "week", "p50", "p90"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(f"Quantiles file missing columns: {expected_cols - set(df.columns)}")
    return df


def build_simple_quantiles_from_history(df_weekly: pd.DataFrame, horizon_weeks: int) -> pd.DataFrame:
    # Fallback: naive forecast using recent mean and mean+std as p50/p90 proxy
    recent = (
        df_weekly.sort_values("week_start_date")
        .groupby(["store_id", "item_id"], as_index=False, observed=True)
        .tail(26)
    )
    # Ensure numeric type for aggregation
    recent["weekly_sales"] = pd.to_numeric(recent["weekly_sales"], errors="coerce")
    stats = (
        recent.groupby(["store_id", "item_id"], as_index=False, observed=True)["weekly_sales"]
        .agg(mean="mean", std="std")
    )
    stats[["mean", "std"]] = stats[["mean", "std"]].fillna(0.0)
    # Create future weeks placeholders using last known wm_yr_wk + t
    last_idx = (
        df_weekly.groupby(["store_id", "item_id"], as_index=False, observed=True)["wm_yr_wk"]
        .max()
        .rename(columns={"wm_yr_wk": "last_w"})
    )
    base = stats.merge(last_idx, on=["store_id", "item_id"], how="left")
    frames = []
    for t in range(1, horizon_weeks + 1):
        fr = base.copy()
        fr["week"] = fr["last_w"] + t
        fr["p50"] = fr["mean"].astype("float32")
        fr["p90"] = (fr["mean"] + fr["std"].clip(lower=0)).astype("float32")
        frames.append(fr[["store_id", "item_id", "week", "p50", "p90"]])
    return pd.concat(frames, ignore_index=True)


def load_or_build_quantiles(cfg: Dict) -> pd.DataFrame:
    # Try explicit quantiles path
    qpath = cfg.get("forecasts", {}).get("path_quantiles")
    dfq = load_quantile_forecasts(qpath)
    if dfq is not None:
        return dfq
    # Fallback: build from Stage 1 weekly parquet
    dfw = pd.read_parquet(cfg["data"]["processed_parquet"]) if "data" in cfg and "processed_parquet" in cfg["data"] else pd.read_parquet("data/processed/m5_weekly.parquet")
    return build_simple_quantiles_from_history(dfw, cfg.get("horizon_weeks", 8))


def load_economics_defaults(cfg: Dict) -> Dict:
    eco = cfg.get("economics", {})
    return {
        "h": float(eco.get("holding_cost_per_unit", 0.15)),
        "p": float(eco.get("shortage_penalty_per_unit", 2.0)),
        "c": float(eco.get("unit_cost_per_unit", 1.0)),
        "lost_sales": bool(eco.get("lost_sales", True)),
    }
