from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pulp


def build_demand_matrix(dfq: pd.DataFrame, horizon_weeks: int) -> Tuple[pd.DataFrame, List[Tuple[str, str]], List[int]]:
    # dfq: columns store_id, item_id, week, p50, p90
    # Make sorted unique sets
    items = sorted(dfq[["store_id", "item_id"]].drop_duplicates().itertuples(index=False, name=None))
    weeks = sorted(dfq["week"].unique().tolist())[:horizon_weeks]
    # keep only horizon rows
    dfh = dfq[dfq["week"].isin(weeks)].copy()
    return dfh, items, weeks


def lp_optimize(cfg: Dict) -> Dict:
    from .data_interface import load_or_build_quantiles, load_economics_defaults

    econ = load_economics_defaults(cfg)
    dfq = load_or_build_quantiles(cfg)
    horizon = int(cfg.get("horizon_weeks", 8))
    use_quantiles = bool(cfg.get("service", {}).get("use_quantiles", True))
    alpha = float(cfg.get("service", {}).get("safety_stock_alpha", 0.90))
    budget = cfg.get("capacity", {}).get("budget_per_week", None)

    dfh, items, weeks = build_demand_matrix(dfq, horizon)

    # Decision variables per (i,t): order q, inventory I, lost-sales L
    prob = pulp.LpProblem("InventoryOptimizationLP", pulp.LpMinimize)

    q = pulp.LpVariable.dicts("q", (items, weeks), lowBound=0, cat="Continuous")
    I = pulp.LpVariable.dicts("I", (items, weeks), lowBound=0, cat="Continuous")
    L = pulp.LpVariable.dicts("L", (items, weeks), lowBound=0, cat="Continuous")

    # Demand lookup dicts
    dem_p50 = dfh.set_index(["store_id", "item_id", "week"]) ["p50"].to_dict()
    dem_p90 = dfh.set_index(["store_id", "item_id", "week"]) ["p90"].to_dict()

    # Objective
    cost_terms = []
    for it in items:
        for t in weeks:
            cost_terms.append(econ["c"] * q[it][t])
            cost_terms.append(econ["h"] * I[it][t])
            cost_terms.append(econ["p"] * L[it][t])
    prob += pulp.lpSum(cost_terms)

    # Constraints
    # Initial inventory = 0
    for it in items:
        t0 = weeks[0]
        dem0 = dem_p50.get((it[0], it[1], t0), 0.0)
        prob += I[it][t0] + L[it][t0] == q[it][t0] - dem0

    # Balance for t>t0
    for it in items:
        for t_idx in range(1, len(weeks)):
            t = weeks[t_idx]
            t_prev = weeks[t_idx - 1]
            dem = dem_p50.get((it[0], it[1], t), 0.0)
            prob += I[it][t] + L[it][t] == I[it][t_prev] - L[it][t_prev] + q[it][t] - dem

    # Service/safety stock proxy: I >= P90 - P50 when enabled
    if use_quantiles:
        for it in items:
            for t in weeks:
                gap = max(0.0, dem_p90.get((it[0], it[1], t), 0.0) - dem_p50.get((it[0], it[1], t), 0.0))
                prob += I[it][t] >= gap

    # Budget per week
    if budget is not None:
        for t in weeks:
            prob += pulp.lpSum(econ["c"] * q[it][t] for it in items) <= float(budget)

    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=int(cfg.get("solver", {}).get("time_limit_sec", 120))))

    # Build outputs
    decision_rows = []
    for it in items:
        for t in weeks:
            decision_rows.append({
                "store_id": it[0],
                "item_id": it[1],
                "week": t,
                "q": q[it][t].value(),
                "I": I[it][t].value(),
                "L": L[it][t].value(),
                "p50": dem_p50.get((it[0], it[1], t), 0.0),
                "p90": dem_p90.get((it[0], it[1], t), 0.0),
            })
    dec = pd.DataFrame(decision_rows)

    reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_csv = reports_dir / "lp_decisions.csv"
    dec.to_csv(out_csv, index=False)

    total_cost = float(pulp.value(prob.objective))
    summary = {
        "mode": "lp",
        "status": pulp.LpStatus[prob.status],
        "objective_cost": total_cost,
        "decisions_csv": str(out_csv),
    }
    (reports_dir / "optimization_summary.json").write_text(pd.Series(summary).to_json(indent=2))
    return summary
