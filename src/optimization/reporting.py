from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt


def compute_kpis(decisions_csv: str, out_csv: str) -> pd.DataFrame:
    df = pd.read_csv(decisions_csv)
    df["met"] = (df["p50"].clip(lower=0) - df["L"].clip(lower=0)).clip(lower=0)
    kpi = df.groupby(["store_id", "item_id"], as_index=False).agg(
        demand=("p50", "sum"),
        stockouts=("L", "sum"),
        end_inv=("I", "sum"),
        met=("met", "sum"),
        orders=("q", "sum"),
    )
    kpi["fill_rate"] = (kpi["met"] / kpi["demand"]).fillna(0.0)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    kpi.to_csv(out_csv, index=False)
    return kpi


def plot_cost_vs_service(summary_json: str, kpi_csv: str, out_png: str) -> None:
    # Placeholder: with one run, just plot fill_rate histogram
    kpi = pd.read_csv(kpi_csv)
    plt.figure(figsize=(6, 4))
    plt.hist(kpi["fill_rate"], bins=20)
    plt.xlabel("Fill rate"); plt.ylabel("#SKUs"); plt.title("Fill rate distribution")
    plt.tight_layout(); plt.savefig(out_png); plt.close()
