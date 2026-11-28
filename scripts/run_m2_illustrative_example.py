#!/usr/bin/env python3
"""M2 illustrative multi-SKU deterministic inventory planning example.

Synthetic inputs only — not an evaluation against M5 realized sales.
Writes artifacts under reports/m2_inventory_correctness/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

from src.optimization.lp_multi_period import (
    SKUSpec,
    solve_lost_sales_lp,
    write_failure_outputs,
    write_successful_outputs,
)
from src.optimization.reporting import (
    compute_kpis,
    plot_budget_utilization,
    plot_inventory_timeline,
)

OUT_DIR = Path("reports/m2_inventory_correctness")
LABEL = "synthetic_deterministic_planning"


def build_instance() -> tuple[list[SKUSpec], list[float], Dict[str, Any]]:
    """3–5 SKUs, 4–8 periods, shared budget, positive lead times."""
    n_periods = 6
    # Shared weekly order budget (purchase expenditure)
    budget = [25.0, 20.0, 20.0, 18.0, 22.0, 15.0]

    skus = [
        SKUSpec(
            sku_id="FOOD_A",
            demand=[8, 9, 7, 10, 8, 6],
            unit_cost=1.0,
            holding_cost=0.20,
            shortage_penalty=4.0,
            lead_time=1,
            initial_inventory=5.0,
            initial_pipeline={0: 3.0},
        ),
        SKUSpec(
            sku_id="FOOD_B",
            demand=[4, 4, 12, 4, 4, 5],  # spike in period 2
            unit_cost=1.5,
            holding_cost=0.25,
            shortage_penalty=5.0,
            lead_time=1,
            initial_inventory=2.0,
            initial_pipeline={},
        ),
        SKUSpec(
            sku_id="HOUSE_C",
            demand=[3, 3, 3, 3, 3, 3],  # flat
            unit_cost=2.0,
            holding_cost=0.15,
            shortage_penalty=3.5,
            lead_time=2,
            initial_inventory=4.0,
            initial_pipeline={0: 2.0, 1: 2.0},
        ),
        SKUSpec(
            sku_id="HOBBIES_D",
            demand=[0, 0, 6, 0, 8, 0],  # intermittent
            unit_cost=1.0,
            holding_cost=0.30,
            shortage_penalty=6.0,
            lead_time=1,
            initial_inventory=0.0,
            initial_pipeline={},
        ),
        SKUSpec(
            sku_id="FOOD_E",
            demand=[5, 6, 5, 7, 6, 5],
            unit_cost=1.2,
            holding_cost=0.18,
            shortage_penalty=3.0,
            lead_time=0,  # same-period availability
            initial_inventory=1.0,
            initial_pipeline={},
        ),
    ]

    config = {
        "label": LABEL,
        "n_periods": n_periods,
        "budget_per_period": budget,
        "economic_assumptions": {
            "unit_cost": "order-placement purchase expenditure (synthetic)",
            "holding_cost": "per-unit end-of-period inventory charge (synthetic)",
            "shortage_penalty": "per-unit lost-sales penalty (synthetic)",
            "source": "not estimated from M5",
        },
        "timing": {
            "event_order": [
                "arrivals (including LT=0 current orders)",
                "serve demand from on-hand",
                "unsatisfied demand lost",
                "ending inventory carried forward",
            ],
            "empty_pipeline_default": True,
            "beyond_horizon_orders": "disallowed",
        },
        "skus": [
            {
                "sku_id": s.sku_id,
                "demand": list(s.demand),
                "unit_cost": s.unit_cost,
                "holding_cost": s.holding_cost,
                "shortage_penalty": s.shortage_penalty,
                "lead_time": s.lead_time,
                "initial_inventory": s.initial_inventory,
                "initial_pipeline": dict(s.initial_pipeline),
            }
            for s in skus
        ],
    }
    return skus, budget, config


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    skus, budget, config = build_instance()

    t0 = time.perf_counter()
    result = solve_lost_sales_lp(
        skus,
        n_periods=config["n_periods"],
        budget_per_period=budget,
        disallow_beyond_horizon_orders=True,
        time_limit_sec=60,
    )
    elapsed = time.perf_counter() - t0

    config["runtime_sec"] = elapsed

    if not result.success:
        write_failure_outputs(result, OUT_DIR, config_snapshot=config)
        raise SystemExit(f"Illustrative example failed: {result.status} {result.diagnostics}")

    paths = write_successful_outputs(result, OUT_DIR, config_snapshot=config)
    assert result.decisions is not None

    # KPI table
    kpi_path = OUT_DIR / "optimization_kpis.csv"
    compute_kpis(paths["decisions_csv"], str(kpi_path))

    # Plots (synthetic labels)
    plot_inventory_timeline(
        result.decisions,
        str(OUT_DIR / "timeline_FOOD_A.png"),
        sku_id="FOOD_A",
        title="Synthetic deterministic plan",
    )
    plot_inventory_timeline(
        result.decisions,
        str(OUT_DIR / "timeline_FOOD_B.png"),
        sku_id="FOOD_B",
        title="Synthetic deterministic plan",
    )
    plot_budget_utilization(
        result.decisions,
        budget,
        str(OUT_DIR / "budget_utilization.png"),
        title="Shared budget utilization (synthetic deterministic)",
    )

    # Compact results table for the report
    summary_table = result.decisions[
        ["sku_id", "period", "demand", "q", "arrivals", "I", "fulfilled", "L"]
    ]
    summary_table.to_csv(OUT_DIR / "planning_table.csv", index=False)

    # Reproduction + meta
    meta = {
        "label": LABEL,
        "solver_status": result.status,
        "success": True,
        "objective": result.objective,
        "runtime_sec": elapsed,
        "costs": result.summary.get("costs"),
        "service": result.summary.get("service"),
        "budget_utilization": result.summary.get("budget_utilization"),
        "validation_ok": result.validation.get("ok") if result.validation else False,
        "reproduction": {
            "tests": "uv run --locked --extra dev pytest tests/test_lp_lost_sales.py -q",
            "example": "uv run --locked python scripts/run_m2_illustrative_example.py",
        },
        "paths": {**paths, "kpis_csv": str(kpi_path)},
    }
    (OUT_DIR / "illustrative_example_summary.json").write_text(json.dumps(meta, indent=2))

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
