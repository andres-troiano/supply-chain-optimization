from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

from .reporting import compute_kpis


def load_cfg(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_reports_dir(cfg: Dict) -> Path:
    return Path(cfg.get("runtime", {}).get("logs_dir", "reports"))


def load_summary(reports_dir: Path) -> Dict:
    p = reports_dir / "optimization_summary.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def plot_fill_rate_hist(kpi_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(kpi_csv)
    plt.figure(figsize=(6, 4))
    sns.histplot(df["fill_rate"], bins=20)
    plt.xlabel("Fill rate"); plt.ylabel("#SKUs")
    plt.title("Fill rate distribution")
    plt.tight_layout(); plt.savefig(out_png); plt.close()


def plot_top_stockouts(kpi_csv: Path, out_png: Path, top_n: int = 20) -> None:
    df = pd.read_csv(kpi_csv)
    top = df.sort_values("stockouts", ascending=False).head(top_n)
    plt.figure(figsize=(8, 6))
    sns.barplot(data=top, x="stockouts", y="item_id", hue="store_id", dodge=False)
    plt.title(f"Top {top_n} stockouts")
    plt.tight_layout(); plt.savefig(out_png); plt.close()


def plot_budget_usage(decisions_csv: Path, cfg: Dict, out_png: Path) -> None:
    df = pd.read_csv(decisions_csv)
    budget = cfg.get("capacity", {}).get("budget_per_week", None)
    c = cfg.get("economics", {}).get("unit_cost_per_unit", 1.0)
    if budget is None or "q" not in df.columns or "week" not in df.columns:
        return
    spend = df.groupby("week", as_index=False)["q"].sum()
    spend["spend"] = spend["q"] * float(c)
    plt.figure(figsize=(8, 4))
    plt.plot(spend["week"], spend["spend"], label="spend")
    plt.axhline(float(budget), color="r", linestyle="--", label="budget")
    plt.xlabel("week"); plt.ylabel("Spend"); plt.title("Weekly budget usage")
    plt.legend(); plt.tight_layout(); plt.savefig(out_png); plt.close()


def plot_decision_heatmap(decisions_csv: Path, out_png: Path, top_n: int = 30) -> None:
    df = pd.read_csv(decisions_csv)
    if not {"store_id", "item_id", "week", "q"}.issubset(df.columns):
        return
    # Rank by total ordered quantity
    rank = df.groupby(["store_id", "item_id"], as_index=False)["q"].sum().sort_values("q", ascending=False).head(top_n)
    top_df = df.merge(rank[["store_id", "item_id"]], on=["store_id", "item_id"], how="inner")
    pivot = top_df.pivot_table(index=["store_id", "item_id"], columns="week", values="q", aggfunc="sum", fill_value=0)
    plt.figure(figsize=(12, max(6, top_n * 0.2)))
    sns.heatmap(pivot, cmap="Blues")
    plt.title("Order quantities heatmap (top items)")
    plt.tight_layout(); plt.savefig(out_png); plt.close()


def plot_sample_series(decisions_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(decisions_csv)
    # pick one frequent series
    key = df.groupby(["store_id", "item_id"]).size().sort_values(ascending=False).index[0]
    s = df[(df["store_id"] == key[0]) & (df["item_id"] == key[1])].sort_values("week")
    plt.figure(figsize=(10, 4))
    if "p50" in s and "p90" in s:
        plt.fill_between(s["week"], s["p50"], s["p90"], color="orange", alpha=0.2, label="P50–P90")
        plt.plot(s["week"], s["p50"], color="orange", label="P50")
    if "q" in s:
        plt.step(s["week"], s["q"], where="post", label="order q")
    if "I" in s:
        plt.plot(s["week"], s["I"], label="inventory I")
    if "L" in s:
        plt.plot(s["week"], s["L"], label="lost sales L")
    plt.xlabel("week"); plt.ylabel("units"); plt.title(f"Series {key}")
    plt.legend(); plt.tight_layout(); plt.savefig(out_png); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize optimization results")
    parser.add_argument("--config", default="config/optimization_config.yaml")
    parser.add_argument("--decisions", default=None, help="Path to decisions CSV (lp_decisions.csv or newsvendor_decisions.csv)")
    parser.add_argument("--mode", default=None, choices=["newsvendor", "lp"], help="Override mode from summary")
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    reports_dir = find_reports_dir(cfg)
    summary = load_summary(reports_dir)
    mode = args.mode or summary.get("mode", "lp")

    # Decide decisions path
    decisions_path: Optional[Path] = None
    if args.decisions:
        decisions_path = Path(args.decisions)
    else:
        candidates = [reports_dir / "lp_decisions.csv", reports_dir / "newsvendor_decisions.csv"]
        for c in candidates:
            if c.exists():
                decisions_path = c; break
    if decisions_path is None or not decisions_path.exists():
        raise FileNotFoundError("Decisions CSV not found. Run optimization first.")

    # Compute KPIs for LP mode
    if mode == "lp":
        kpi_csv = reports_dir / "optimization_kpis.csv"
        compute_kpis(str(decisions_path), str(kpi_csv))
        plot_fill_rate_hist(kpi_csv, reports_dir / "cost_vs_service.png")
        plot_top_stockouts(kpi_csv, reports_dir / "top_stockouts.png")
        plot_budget_usage(decisions_path, cfg, reports_dir / "budget_usage.png")
        plot_decision_heatmap(decisions_path, reports_dir / "orders_heatmap.png")
        plot_sample_series(decisions_path, reports_dir / "series_sample.png")
    elif mode == "newsvendor":
        # Newsvendor visualization: histogram of order_up_to by SKU
        df = pd.read_csv(decisions_path)
        plt.figure(figsize=(8, 4))
        sns.histplot(df["order_up_to"], bins=30)
        plt.xlabel("order_up_to"); plt.ylabel("count"); plt.title("Newsvendor order-up-to distribution")
        plt.tight_layout(); plt.savefig(reports_dir / "newsvendor_order_hist.png"); plt.close()

    print(f"Saved plots to {reports_dir}")


if __name__ == "__main__":
    main()


