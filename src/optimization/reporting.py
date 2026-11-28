from __future__ import annotations

from pathlib import Path
import json
from typing import Optional

import pandas as pd
import matplotlib.pyplot as plt


def compute_kpis(decisions_csv: str, out_csv: str) -> pd.DataFrame:
    """Compute descriptive deterministic KPIs from a decision table.

    Prefer an explicit ``demand`` column. Fall back to ``p50`` only for legacy
    decision files, labeled as certainty-equivalent planning demand.
    """
    df = pd.read_csv(decisions_csv)
    if "demand" in df.columns:
        demand_col = "demand"
    elif "p50" in df.columns:
        demand_col = "p50"
    else:
        raise ValueError("decisions CSV must contain 'demand' or legacy 'p50'")

    df = df.copy()
    df["_demand"] = df[demand_col].clip(lower=0)
    df["_L"] = df["L"].clip(lower=0) if "L" in df.columns else 0.0
    df["met"] = (df["_demand"] - df["_L"]).clip(lower=0)

    group_keys = [c for c in ("store_id", "item_id", "sku_id") if c in df.columns]
    if not group_keys:
        group_keys = ["_all"]
        df["_all"] = "all"

    kpi = df.groupby(group_keys, as_index=False).agg(
        demand=("_demand", "sum"),
        stockouts=("_L", "sum"),
        end_inv=("I", "sum") if "I" in df.columns else ("_demand", "sum"),
        met=("met", "sum"),
        orders=("q", "sum") if "q" in df.columns else ("_demand", "sum"),
    )
    # Zero-demand denominators → fill_rate is NA (not 0 or 1)
    kpi["fill_rate"] = kpi.apply(
        lambda r: (r["met"] / r["demand"]) if r["demand"] > 0 else float("nan"),
        axis=1,
    )
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    kpi.to_csv(out_csv, index=False)
    return kpi


def plot_cost_vs_service(summary_json: str, kpi_csv: str, out_png: str) -> None:
    summary = {}
    p = Path(summary_json)
    if p.exists():
        try:
            summary = json.loads(p.read_text())
        except Exception:
            summary = {}
    if not summary.get("success", True):
        # Do not produce a service plot for failed solves
        return

    kpi = pd.read_csv(kpi_csv)
    plt.figure(figsize=(6, 4))
    vals = kpi["fill_rate"].dropna()
    plt.hist(vals, bins=20)
    plt.xlabel("Fill rate (deterministic)")
    plt.ylabel("#SKUs")
    plt.title("Fill rate distribution (synthetic / planning demand)")
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close()


def plot_inventory_timeline(
    decisions: pd.DataFrame,
    out_png: str,
    sku_id: Optional[str] = None,
    title: str = "Inventory plan (synthetic deterministic)",
) -> None:
    df = decisions.copy()
    if sku_id is not None:
        df = df[df["sku_id"] == sku_id]
    elif "sku_id" in df.columns:
        sku_id = str(df["sku_id"].iloc[0])
        df = df[df["sku_id"] == sku_id]

    df = df.sort_values("period")
    plt.figure(figsize=(9, 4.5))
    plt.step(df["period"], df["q"], where="mid", label="order q")
    if "arrivals" in df.columns:
        plt.step(df["period"], df["arrivals"], where="mid", label="arrivals A")
    plt.plot(df["period"], df["I"], marker="o", label="ending inventory I")
    plt.plot(df["period"], df["L"], marker="x", label="lost sales L")
    if "demand" in df.columns:
        plt.plot(df["period"], df["demand"], linestyle="--", label="demand D")
    plt.xlabel("period (dense index)")
    plt.ylabel("units")
    plt.title(title if sku_id is None else f"{title}: {sku_id}")
    plt.legend()
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close()


def plot_budget_utilization(
    decisions: pd.DataFrame,
    budgets,
    out_png: str,
    title: str = "Budget utilization (synthetic deterministic)",
) -> None:
    tmp = decisions.copy()
    tmp["spend"] = tmp["unit_cost"] * tmp["q"]
    spend = tmp.groupby("period", as_index=False)["spend"].sum()
    plt.figure(figsize=(8, 4))
    plt.bar(spend["period"], spend["spend"], label="order spend")
    if budgets is not None:
        if isinstance(budgets, (int, float)):
            bvals = [float(budgets)] * len(spend)
        else:
            bvals = [float(budgets[int(p)]) for p in spend["period"]]
        plt.plot(spend["period"], bvals, color="red", linestyle="--", marker="o", label="budget")
    plt.xlabel("period")
    plt.ylabel("expenditure")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close()
