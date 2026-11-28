#!/usr/bin/env python3
"""M4.2 integrated forecast-to-planning experiment.

Consumes multi-horizon LightGBM Tweedie forecasts at origin 2014-09-20 for a
frozen 24-series subset and solves:
  A. Original M2 continuous LP
  B. M4.1 MILP continuous relaxation
  C. Full M4.1 MILP

Planning KPIs are conditional on predicted demand and synthetic operational
parameters — not realized costs or business savings.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.optimization.forecast_planning_interface import (
    SyntheticParamRules,
    build_synthetic_operations,
    forecasts_to_demand_matrix,
    ops_to_discrete_skus,
    ops_to_lp_skus,
    validate_forecast_frame,
)
from src.optimization.lp_multi_period import solve_lost_sales_lp
from src.optimization.milp_discrete_inventory import (
    integrality_gap,
    solve_discrete_inventory_milp,
    solve_discrete_inventory_relaxation,
    write_discrete_failure_outputs,
    write_discrete_outputs,
)

OUT = Path("reports/m4_2_forecast_planning")
FCST_PATH = OUT / "planning_forecasts.parquet"
PANEL = Path("data/processed/m5_weekly.parquet")
PLAN_ORIGIN = pd.Timestamp("2014-09-20")
MILP_TIME_LIMIT = 120
# Predetermined fallback: 1 series per populated stratum (8 series) if 24-SKU MILP
# does not reach proven optimality within the time limit.
FALLBACK_PER_STRATUM = 1


def _payload(name: str, result, elapsed: float) -> Dict[str, Any]:
    if not result.success:
        return {
            "name": name,
            "success": False,
            "status": result.status,
            "solution_status": result.summary.get("solution_status"),
            "runtime_sec": elapsed,
            "diagnostics": result.diagnostics,
            "objective": None,
        }
    costs = result.summary.get("costs") or {}
    service = result.summary.get("service") or {}
    ending = None
    if result.decisions is not None:
        last = result.decisions[result.decisions["period"] == result.decisions["period"].max()]
        ending = float(last["I"].sum())
    return {
        "name": name,
        "success": True,
        "solver_status": result.status,
        "solution_status": result.summary.get("solution_status"),
        "objective": result.objective,
        "variable_purchasing_cost": costs.get(
            "variable_purchasing_cost", costs.get("ordering_cost")
        ),
        "fixed_ordering_cost": costs.get("fixed_ordering_cost", 0.0),
        "holding_cost": costs.get("holding_cost"),
        "shortage_cost": costs.get("shortage_cost"),
        "total_units_ordered": result.summary.get(
            "total_units_ordered",
            float(result.decisions["q"].sum()) if result.decisions is not None else None,
        ),
        "activated_orders": result.summary.get("activated_orders"),
        "fractional_activation_mass": result.summary.get("fractional_activation_mass"),
        "planned_fill_rate": service.get("fill_rate"),
        "stockout_sku_periods": service.get("stockout_periods"),
        "budget_utilization": result.summary.get("budget_utilization"),
        "ending_inventory": ending,
        "runtime_sec": elapsed,
        "validation_ok": bool(result.validation and result.validation.get("ok")),
        "validation_errors": (result.validation or {}).get("errors", []),
    }


def _load_history_for_series(series_ids: pd.DataFrame) -> pd.DataFrame:
    keys = set(zip(series_ids["store_id"].astype(str), series_ids["item_id"].astype(str)))
    cols = ["store_id", "item_id", "week_start_date", "weekly_sales"]
    hist = pd.read_parquet(PANEL, columns=cols)
    hist["store_id"] = hist["store_id"].astype(str)
    hist["item_id"] = hist["item_id"].astype(str)
    hist["week_start_date"] = pd.to_datetime(hist["week_start_date"])
    hist = hist[hist.apply(lambda r: (r["store_id"], r["item_id"]) in keys, axis=1)]
    return hist


def _fallback_ops(ops: Dict[str, Any], selection_path: Path) -> Dict[str, Any]:
    """Predetermined fallback: one series per stratum from the selection manifest."""
    sel = json.loads(selection_path.read_text())
    keep = []
    for st in sel["strata"]:
        if st["n_selected"] > 0:
            s0 = st["series"][0]
            keep.append(f"{s0['store_id']}__{s0['item_id']}")
    skus = [s for s in ops["skus"] if s["sku_id"] in keep]
    assert len(skus) == 8, f"fallback expected 8 series, got {len(skus)}"
    # Rebuild budgets with same fractions on the reduced set
    rules = SyntheticParamRules()
    nominal = sum(s["unit_cost"] * float(sum(s["demand"]) / 4.0) for s in skus)
    budgets = [float(f * max(nominal, 1.0)) for f in rules.budget_frac_of_nominal]
    out = dict(ops)
    out["skus"] = skus
    out["budget_per_period"] = budgets
    out["nominal_period_spend"] = nominal
    out["fallback"] = {
        "applied": True,
        "reason": "24-series MILP did not reach proven optimality within time limit",
        "n_series": 8,
        "rule": "one series per populated stratum (first in predeclared selection)",
        "series_ids": keep,
    }
    return out


def plot_sku_trajectory(decisions: pd.DataFrame, sku_id: str, demand: list, out_path: Path) -> None:
    d = decisions[decisions["sku_id"] == sku_id].sort_values("period")
    if d.empty:
        return
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    periods = d["period"].to_numpy()
    axes[0].bar(periods - 0.15, d["demand"], width=0.3, label="predicted demand", color="#444")
    axes[0].bar(periods + 0.15, d["q"], width=0.3, label="order q", color="#2a6")
    axes[0].set_ylabel("units")
    axes[0].set_title(f"Synthetic planning trajectory: {sku_id}")
    axes[0].legend(fontsize=8)

    axes[1].plot(periods, d["arrivals"], marker="o", label="receipts")
    axes[1].plot(periods, d["I"], marker="s", label="ending inventory")
    axes[1].plot(periods, d["L"], marker="x", label="lost sales")
    axes[1].set_ylabel("units")
    axes[1].legend(fontsize=8)

    if "z_order" in d.columns:
        axes[2].bar(periods, d["z_order"], color="#a63")
        axes[2].set_ylabel("z (activation)")
    axes[2].set_xlabel("planning period (h=period+1)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_formulations(ops: Dict[str, Any], stem_prefix: str) -> Dict[str, Any]:
    budgets = ops["budget_per_period"]
    n_periods = int(ops["n_periods"])
    lp_skus = ops_to_lp_skus(ops)
    disc_skus = ops_to_discrete_skus(ops)

    t0 = time.perf_counter()
    res_a = solve_lost_sales_lp(lp_skus, n_periods, budgets, time_limit_sec=MILP_TIME_LIMIT)
    t_a = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_b = solve_discrete_inventory_relaxation(
        disc_skus, n_periods, budgets, time_limit_sec=MILP_TIME_LIMIT
    )
    t_b = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_c = solve_discrete_inventory_milp(
        disc_skus, n_periods, budgets, time_limit_sec=MILP_TIME_LIMIT
    )
    t_c = time.perf_counter() - t0

    # Persist
    if res_a.success and res_a.decisions is not None:
        res_a.decisions.to_csv(OUT / f"{stem_prefix}_A_lp_decisions.csv", index=False)
    if res_b.success:
        write_discrete_outputs(res_b, OUT, stem=f"{stem_prefix}_B_relaxation")
    else:
        write_discrete_failure_outputs(res_b, OUT, stem=f"{stem_prefix}_B_relaxation")
    if res_c.success:
        write_discrete_outputs(res_c, OUT, stem=f"{stem_prefix}_C_milp")
    else:
        write_discrete_failure_outputs(res_c, OUT, stem=f"{stem_prefix}_C_milp")

    gap = None
    if res_b.success and res_c.success:
        gap = integrality_gap(res_b.objective, res_c.objective)

    return {
        "A_original_lp": _payload("A_original_lp", res_a, t_a),
        "B_relaxation": _payload("B_relaxation", res_b, t_b),
        "C_milp": _payload("C_milp", res_c, t_c),
        "integrality_gap_B_vs_C": gap,
        "results": {"A": res_a, "B": res_b, "C": res_c},
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not FCST_PATH.exists():
        raise SystemExit(
            f"Missing {FCST_PATH}. Run: uv run --locked python -m src.models.run_m4_2_multi_horizon"
        )

    fcst = validate_forecast_frame(
        pd.read_parquet(FCST_PATH), expected_origin=PLAN_ORIGIN, n_series=24
    )
    demand_df = forecasts_to_demand_matrix(fcst)
    demand_df.to_csv(OUT / "planning_demand_matrix.csv", index=False)

    hist = _load_history_for_series(demand_df)
    # Restrict history to <= origin for parameter construction safety
    hist = hist[hist["week_start_date"] <= PLAN_ORIGIN].copy()

    rules = SyntheticParamRules()
    ops = build_synthetic_operations(demand_df, hist, rules=rules)
    (OUT / "synthetic_operations.json").write_text(json.dumps(ops, indent=2), encoding="utf-8")

    print(f"Solving 24-SKU instance (MILP time limit {MILP_TIME_LIMIT}s)...")
    primary = run_formulations(ops, "primary24")
    used_ops = ops
    used_label = "primary_24_series"

    if not primary["C_milp"]["success"]:
        print("Primary MILP not proven optimal — applying predetermined 8-series fallback...")
        sel_path = OUT / "planning_series_selection.json"
        if not sel_path.exists():
            raise SystemExit("Missing planning_series_selection.json for fallback")
        used_ops = _fallback_ops(ops, sel_path)
        (OUT / "synthetic_operations_fallback8.json").write_text(
            json.dumps(used_ops, indent=2), encoding="utf-8"
        )
        primary = run_formulations(used_ops, "fallback8")
        used_label = "fallback_8_series"

    res_c = primary["results"]["C"]
    # Illustrative trajectory: first LT>0 SKU with pipeline if possible
    traj_sku = used_ops["skus"][0]["sku_id"]
    for s in used_ops["skus"]:
        if s["lead_time"] >= 1 and s["initial_pipeline"]:
            traj_sku = s["sku_id"]
            break
    if res_c.success and res_c.decisions is not None:
        plot_sku_trajectory(
            res_c.decisions,
            traj_sku,
            next(s["demand"] for s in used_ops["skus"] if s["sku_id"] == traj_sku),
            OUT / "example_sku_trajectory.png",
        )
        # Opening inventory column for reporting
        dec = res_c.decisions.copy()
        open_inv = []
        sku_init = {s["sku_id"]: s["initial_inventory"] for s in used_ops["skus"]}
        for _, row in dec.iterrows():
            if int(row["period"]) == 0:
                open_inv.append(sku_init[row["sku_id"]])
            else:
                prev = dec[
                    (dec.sku_id == row["sku_id"]) & (dec.period == int(row["period"]) - 1)
                ]["I"].iloc[0]
                open_inv.append(float(prev))
        dec["opening_inventory"] = open_inv
        dec.to_csv(OUT / f"{used_label}_C_milp_decisions_detailed.csv", index=False)

    summary = {
        "label": "synthetic_forecast_conditional_planning",
        "distinction_from_m3": (
            "M3 = single-period probabilistic forecast-to-decision (newsvendor) on realized "
            "targets. M4.2 = deterministic multi-period forecast-to-planning integration "
            "(certainty-equivalent LP/MILP on predicted means)."
        ),
        "kpi_disclaimer": (
            "All planning KPIs are conditional on LightGBM predicted demand and synthetic "
            "operational parameters — not realized costs, actual service levels, or "
            "demonstrated business savings."
        ),
        "forecast_origin": str(PLAN_ORIGIN.date()),
        "instance": used_label,
        "n_skus": len(used_ops["skus"]),
        "n_periods": used_ops["n_periods"],
        "budget_per_period": used_ops["budget_per_period"],
        "fallback": used_ops.get("fallback"),
        "formulation_legend": {
            "A": "Original M2 LP (no case packs / fixed costs)",
            "B": "Continuous relaxation of M4.1 MILP",
            "C": "Full M4.1 MILP",
            "integrality_gap": "Only B versus C",
        },
        "A_original_lp": primary["A_original_lp"],
        "B_relaxation": primary["B_relaxation"],
        "C_milp": primary["C_milp"],
        "integrality_gap_B_vs_C": primary["integrality_gap_B_vs_C"],
        "example_sku_trajectory": traj_sku,
        "reproduction": {
            "forecasts": "uv run --locked python -m src.models.run_m4_2_multi_horizon",
            "planning": "uv run --locked python scripts/run_m4_2_forecast_planning.py",
            "tests": (
                "uv run --locked --extra dev pytest "
                "tests/test_lp_lost_sales.py tests/test_milp_discrete_inventory.py "
                "tests/test_m4_2_forecast_planning.py -q"
            ),
        },
    }
    # Drop non-serializable
    summary_save = {k: v for k, v in summary.items()}
    (OUT / "integrated_planning_summary.json").write_text(
        json.dumps(summary_save, indent=2, default=str), encoding="utf-8"
    )
    (OUT / "reproduction_commands.txt").write_text(
        "\n".join(
            [
                summary["reproduction"]["forecasts"],
                summary["reproduction"]["planning"],
                summary["reproduction"]["tests"],
                "",
            ]
        )
    )

    # Comparison table
    rows = []
    for key in ("A_original_lp", "B_relaxation", "C_milp"):
        row = dict(summary[key])
        row["formulation"] = key
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "formulation_comparison.csv", index=False)

    print(json.dumps({k: summary[k] for k in (
        "instance", "n_skus", "A_original_lp", "B_relaxation", "C_milp", "integrality_gap_B_vs_C"
    )}, indent=2, default=str))


if __name__ == "__main__":
    main()
