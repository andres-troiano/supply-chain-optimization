#!/usr/bin/env python3
"""M4.1 illustrative discrete inventory experiments (synthetic only).

Compares:
  A. Original M2 LP (no case packs / fixed costs)
  B. Continuous relaxation of the new MILP
  C. Full MILP

Only B vs C is an integrality-gap comparison. KPIs are synthetic planning
metrics — not realized business outcomes.

Writes artifacts under reports/m4_1_discrete_inventory/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.optimization.lp_multi_period import solve_lost_sales_lp
from src.optimization.milp_discrete_inventory import (
    DiscreteSKUSpec,
    integrality_gap,
    solve_discrete_inventory_milp,
    solve_discrete_inventory_relaxation,
    write_discrete_failure_outputs,
    write_discrete_outputs,
)

OUT_DIR = Path("reports/m4_1_discrete_inventory")
LABEL = "synthetic_deterministic_planning"


def _result_payload(name: str, result, elapsed: float) -> Dict[str, Any]:
    if not result.success:
        return {
            "name": name,
            "success": False,
            "status": result.status,
            "solution_status": result.summary.get("solution_status"),
            "runtime_sec": elapsed,
            "diagnostics": result.diagnostics,
        }
    costs = result.summary.get("costs") or {}
    service = result.summary.get("service") or {}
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
        "fill_rate": service.get("fill_rate"),
        "stockout_sku_periods": service.get("stockout_periods"),
        "budget_utilization": result.summary.get("budget_utilization"),
        "runtime_sec": elapsed,
        "validation_ok": bool(result.validation and result.validation.get("ok")),
        "validation_errors": (result.validation or {}).get("errors", []),
    }


# ---------------------------------------------------------------------------
# Example 1 — Case-pack + budget: naive rounding is unreliable
# ---------------------------------------------------------------------------
def example_rounding() -> Dict[str, Any]:
    sku = DiscreteSKUSpec(
        sku_id="ROUND_A",
        demand=[7.0],
        unit_cost=1.0,
        holding_cost=0.1,
        shortage_penalty=5.0,
        case_pack_size=4,
        fixed_order_cost=0.0,
        lead_time=0,
    )
    budget = 7.0
    cfg = {
        "example": "rounding_vs_milp",
        "description": (
            "LP orders 7 under budget 7; nearest case pack (8) violates budget. "
            "MILP selects 1 case (q=4)."
        ),
        "budget": budget,
        "case_pack_size": 4,
    }

    t0 = time.perf_counter()
    lp = solve_lost_sales_lp([sku.to_lp_sku()], 1, budget)
    t_lp = time.perf_counter() - t0
    t0 = time.perf_counter()
    rel = solve_discrete_inventory_relaxation([sku], 1, budget)
    t_rel = time.perf_counter() - t0
    t0 = time.perf_counter()
    milp = solve_discrete_inventory_milp([sku], 1, budget)
    t_milp = time.perf_counter() - t0

    q_lp = float(lp.decisions.iloc[0]["q"]) if lp.success else None
    rounded = 4 * round(q_lp / 4.0) if q_lp is not None else None
    rounding_feasible = rounded is not None and rounded * 1.0 <= budget + 1e-9

    gap = None
    if rel.success and milp.success:
        gap = integrality_gap(rel.objective, milp.objective)

    out = {
        "config": cfg,
        "A_original_lp": _result_payload("A_original_lp", lp, t_lp),
        "B_relaxation": _result_payload("B_relaxation", rel, t_rel),
        "C_milp": _result_payload("C_milp", milp, t_milp),
        "naive_rounding": {
            "lp_q": q_lp,
            "rounded_q": rounded,
            "budget_feasible": rounding_feasible,
            "note": (
                "Rounded LP decision is infeasible under the purchasing budget — "
                "not an integrality-gap measurement."
            ),
        },
        "integrality_gap_B_vs_C": gap,
        "interpretation": (
            "Do not treat A vs C as an integrality gap or as evidence of improved "
            "economic performance. The rounded LP plan violates the budget."
        ),
    }

    if milp.success:
        write_discrete_outputs(milp, OUT_DIR, stem="ex1_milp", config_snapshot=cfg)
    else:
        write_discrete_failure_outputs(milp, OUT_DIR, stem="ex1_milp", config_snapshot=cfg)
    if rel.success:
        write_discrete_outputs(rel, OUT_DIR, stem="ex1_relaxation", config_snapshot=cfg)
    return out


# ---------------------------------------------------------------------------
# Example 2 — Fixed order cost vs holding: consolidate orders
# ---------------------------------------------------------------------------
def example_fixed_vs_holding() -> Dict[str, Any]:
    sku = DiscreteSKUSpec(
        sku_id="CONS_A",
        demand=[5.0, 5.0, 5.0, 5.0],
        unit_cost=1.0,
        holding_cost=0.15,
        shortage_penalty=20.0,
        case_pack_size=1,
        fixed_order_cost=8.0,
        lead_time=0,
        initial_inventory=0.0,
    )
    budget = [40.0, 40.0, 40.0, 40.0]
    cfg = {
        "example": "fixed_vs_holding",
        "description": (
            "Multi-period trade-off: high fixed order cost encourages consolidating "
            "purchases earlier and holding inventory."
        ),
        "budget": budget,
        "fixed_order_cost": 8.0,
        "holding_cost": 0.15,
    }

    t0 = time.perf_counter()
    lp = solve_lost_sales_lp([sku.to_lp_sku()], 4, budget)
    t_lp = time.perf_counter() - t0
    t0 = time.perf_counter()
    rel = solve_discrete_inventory_relaxation([sku], 4, budget)
    t_rel = time.perf_counter() - t0
    t0 = time.perf_counter()
    milp = solve_discrete_inventory_milp([sku], 4, budget)
    t_milp = time.perf_counter() - t0

    gap = None
    if rel.success and milp.success:
        gap = integrality_gap(rel.objective, milp.objective)

    order_pattern = None
    if milp.success and milp.decisions is not None:
        order_pattern = milp.decisions[["period", "q", "z_order", "I", "L"]].to_dict(
            orient="records"
        )

    out = {
        "config": cfg,
        "A_original_lp": _result_payload("A_original_lp", lp, t_lp),
        "B_relaxation": _result_payload("B_relaxation", rel, t_rel),
        "C_milp": _result_payload("C_milp", milp, t_milp),
        "milp_order_pattern": order_pattern,
        "integrality_gap_B_vs_C": gap,
        "interpretation": (
            "MILP activates fewer order periods than a myopic per-period policy when "
            "fixed costs dominate incremental holding. A (M2 LP) has K=0 so is not "
            "directly comparable as an integrality-gap baseline."
        ),
    }
    if milp.success:
        write_discrete_outputs(milp, OUT_DIR, stem="ex2_milp", config_snapshot=cfg)
    if rel.success:
        write_discrete_outputs(rel, OUT_DIR, stem="ex2_relaxation", config_snapshot=cfg)
    return out


# ---------------------------------------------------------------------------
# Example 3 — Multi-SKU shared budgets, heterogeneous packs, LT, pipeline
# ---------------------------------------------------------------------------
def example_multi_sku() -> Dict[str, Any]:
    n_periods = 6
    budget = [28.0, 22.0, 22.0, 20.0, 24.0, 18.0]
    skus: List[DiscreteSKUSpec] = [
        DiscreteSKUSpec(
            sku_id="FOOD_A",
            demand=[8, 9, 7, 10, 8, 6],
            unit_cost=1.0,
            holding_cost=0.20,
            shortage_penalty=4.0,
            case_pack_size=2,
            fixed_order_cost=2.0,
            lead_time=1,
            initial_inventory=5.0,
            initial_pipeline={0: 3.0},
        ),
        DiscreteSKUSpec(
            sku_id="FOOD_B",
            demand=[4, 4, 12, 4, 4, 5],
            unit_cost=1.5,
            holding_cost=0.25,
            shortage_penalty=5.0,
            case_pack_size=3,
            fixed_order_cost=3.0,
            lead_time=1,
            initial_inventory=2.0,
            initial_pipeline={},
        ),
        DiscreteSKUSpec(
            sku_id="HOUSE_C",
            demand=[3, 3, 3, 3, 3, 3],
            unit_cost=2.0,
            holding_cost=0.15,
            shortage_penalty=3.5,
            case_pack_size=2,
            fixed_order_cost=2.5,
            lead_time=2,
            initial_inventory=4.0,
            initial_pipeline={0: 2.0, 1: 2.0},
        ),
        DiscreteSKUSpec(
            sku_id="HOBBIES_D",
            demand=[0, 0, 6, 0, 8, 0],
            unit_cost=1.0,
            holding_cost=0.30,
            shortage_penalty=6.0,
            case_pack_size=4,
            fixed_order_cost=4.0,
            lead_time=1,
            initial_inventory=0.0,
            initial_pipeline={},
        ),
        DiscreteSKUSpec(
            sku_id="FOOD_E",
            demand=[5, 6, 5, 7, 6, 5],
            unit_cost=1.2,
            holding_cost=0.18,
            shortage_penalty=3.0,
            case_pack_size=5,
            fixed_order_cost=1.5,
            lead_time=0,
            initial_inventory=1.0,
            initial_pipeline={},
        ),
    ]
    cfg = {
        "example": "multi_sku_shared_budget",
        "label": LABEL,
        "n_periods": n_periods,
        "budget_per_period": budget,
        "modeling_assumption": (
            "Fixed ordering costs enter the objective but do not consume B[t]."
        ),
        "skus": [
            {
                "sku_id": s.sku_id,
                "demand": list(s.demand),
                "unit_cost": s.unit_cost,
                "holding_cost": s.holding_cost,
                "shortage_penalty": s.shortage_penalty,
                "case_pack_size": s.case_pack_size,
                "fixed_order_cost": s.fixed_order_cost,
                "lead_time": s.lead_time,
                "initial_inventory": s.initial_inventory,
                "initial_pipeline": dict(s.initial_pipeline),
            }
            for s in skus
        ],
    }

    t0 = time.perf_counter()
    lp = solve_lost_sales_lp(
        [s.to_lp_sku() for s in skus], n_periods, budget, time_limit_sec=60
    )
    t_lp = time.perf_counter() - t0
    t0 = time.perf_counter()
    rel = solve_discrete_inventory_relaxation(
        skus, n_periods, budget, time_limit_sec=60
    )
    t_rel = time.perf_counter() - t0
    t0 = time.perf_counter()
    milp = solve_discrete_inventory_milp(skus, n_periods, budget, time_limit_sec=60)
    t_milp = time.perf_counter() - t0

    gap = None
    if rel.success and milp.success:
        gap = integrality_gap(rel.objective, milp.objective)

    if milp.success:
        write_discrete_outputs(milp, OUT_DIR, stem="ex3_milp", config_snapshot=cfg)
        milp.decisions.to_csv(OUT_DIR / "ex3_milp_planning_table.csv", index=False)
    else:
        write_discrete_failure_outputs(milp, OUT_DIR, stem="ex3_milp", config_snapshot=cfg)
    if rel.success:
        write_discrete_outputs(rel, OUT_DIR, stem="ex3_relaxation", config_snapshot=cfg)
    if lp.success and lp.decisions is not None:
        lp.decisions.to_csv(OUT_DIR / "ex3_original_lp_decisions.csv", index=False)

    return {
        "config": cfg,
        "A_original_lp": _result_payload("A_original_lp", lp, t_lp),
        "B_relaxation": _result_payload("B_relaxation", rel, t_rel),
        "C_milp": _result_payload("C_milp", milp, t_milp),
        "integrality_gap_B_vs_C": gap,
        "interpretation": (
            "Shared-budget multi-SKU planning with heterogeneous case packs, lead times, "
            "initial inventory, and pipeline receipts. Compare B vs C for integrality "
            "gap only; A ignores case packs and fixed costs."
        ),
    }


# ---------------------------------------------------------------------------
# Example 4 — Clear positive integrality gap (analytical)
# ---------------------------------------------------------------------------
def example_integrality_gap() -> Dict[str, Any]:
    sku = DiscreteSKUSpec(
        sku_id="GAP_A",
        demand=[5.0],
        unit_cost=1.0,
        holding_cost=0.01,
        shortage_penalty=10.0,
        case_pack_size=4,
        fixed_order_cost=0.0,
    )
    budget = 100.0
    cfg = {
        "example": "positive_integrality_gap",
        "description": (
            "Relaxation orders 5 continuous units (1.25 cases). MILP must choose "
            "1 case (shortage) or 2 cases (hold). Gap is strictly positive."
        ),
    }
    rel = solve_discrete_inventory_relaxation([sku], 1, budget)
    milp = solve_discrete_inventory_milp([sku], 1, budget)
    gap = (
        integrality_gap(rel.objective, milp.objective)
        if rel.success and milp.success
        else None
    )
    return {
        "config": cfg,
        "B_relaxation": _result_payload("B_relaxation", rel, rel.summary.get("runtime_sec", 0.0)),
        "C_milp": _result_payload("C_milp", milp, milp.summary.get("runtime_sec", 0.0)),
        "integrality_gap_B_vs_C": gap,
        "analytical_note": (
            "Relaxation: q=5, obj=5. MILP: n=2, q=8, I=3, obj=8.03. "
            "Absolute gap ≈ 3.03; relative gap ≈ 3.03/8.03."
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        "label": LABEL,
        "kpi_disclaimer": (
            "All KPIs are synthetic, forecast-conditional planning metrics — "
            "not realized business outcomes on M5."
        ),
        "formulation_legend": {
            "A": "Original M2 LP without case packs or fixed ordering costs",
            "B": "Continuous relaxation of the M4.1 MILP (same U bounds)",
            "C": "Full M4.1 MILP",
            "integrality_gap": "Only B versus C",
        },
        "modeling_assumption": (
            "Fixed ordering costs enter the objective but do not consume the "
            "purchasing budget B[t]."
        ),
        "examples": {
            "rounding": example_rounding(),
            "fixed_vs_holding": example_fixed_vs_holding(),
            "multi_sku": example_multi_sku(),
            "integrality_gap": example_integrality_gap(),
        },
        "reproduction": {
            "tests_m2": "uv run --locked --extra dev pytest tests/test_lp_lost_sales.py -q",
            "tests_m4_1": "uv run --locked --extra dev pytest tests/test_milp_discrete_inventory.py -q",
            "example": "uv run --locked python scripts/run_m4_1_discrete_inventory_example.py",
        },
    }

    summary_path = OUT_DIR / "illustrative_examples_summary.json"
    summary_path.write_text(json.dumps(results, indent=2))
    (OUT_DIR / "reproduction_commands.txt").write_text(
        "\n".join(
            [
                results["reproduction"]["tests_m2"],
                results["reproduction"]["tests_m4_1"],
                results["reproduction"]["example"],
                "",
            ]
        )
    )

    # Compact comparison table as CSV-friendly JSON rows
    rows = []
    for ex_name, ex in results["examples"].items():
        for key in ("A_original_lp", "B_relaxation", "C_milp"):
            if key not in ex:
                continue
            payload = dict(ex[key])
            payload["example"] = ex_name
            rows.append(payload)
    import pandas as pd

    pd.DataFrame(rows).to_csv(OUT_DIR / "comparison_table.csv", index=False)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
