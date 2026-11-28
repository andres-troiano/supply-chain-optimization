"""Deterministic multi-period lost-sales inventory LP (PuLP/CBC).

Corrected M2 formulation. Fractional continuous quantities are permitted
as an LP approximation of discrete units.

Within-period event ordering (assumed):
  1. Previously scheduled orders arrive (including LT=0 current orders).
  2. Available inventory serves current-period demand.
  3. Unsatisfied demand is lost (not backordered).
  4. Remaining inventory is carried forward.

Inventory balance for SKU i, period t (dense index 0..T-1):
  I[i,t] = I[i,t-1] + A[i,t] - D[i,t] + L[i,t]
with I[i,-1] = initial_on_hand[i], A[i,t] = arrivals from lead-time pipeline.

Lead-time arithmetic uses the dense period index only — never M5 week IDs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pulp

TOL = 1e-6

BudgetSpec = Optional[Union[float, Sequence[Optional[float]]]]


@dataclass
class SKUSpec:
    """One SKU (or store×item) planning entity."""

    sku_id: str
    demand: Sequence[float]
    unit_cost: float
    holding_cost: float
    shortage_penalty: float
    lead_time: int = 0
    initial_inventory: float = 0.0
    # Arrivals scheduled before the horizon, keyed by dense period index.
    # Default empty pipeline: no outstanding receipts.
    initial_pipeline: Mapping[int, float] = field(default_factory=dict)


@dataclass
class SolveResult:
    """Result of a deterministic inventory LP solve."""

    status: str
    success: bool
    objective: Optional[float]
    decisions: Optional[pd.DataFrame]
    summary: Dict[str, Any]
    diagnostics: List[str] = field(default_factory=list)
    validation: Optional[Dict[str, Any]] = None


class UnsupportedServiceConfigError(ValueError):
    """Raised when config requests service/safety constraints the LP does not enforce."""


def _as_budget_list(budget: BudgetSpec, n_periods: int) -> Optional[List[Optional[float]]]:
    if budget is None:
        return None
    if isinstance(budget, (int, float)):
        return [float(budget)] * n_periods
    vals = list(budget)
    if len(vals) != n_periods:
        raise ValueError(f"budget length {len(vals)} != n_periods {n_periods}")
    return [None if v is None else float(v) for v in vals]


def validate_instance(skus: Sequence[SKUSpec], n_periods: int) -> None:
    """Validate instance inputs for the supported M2 LP domain.

    Work-conserving optimality (documented in the M2 report) requires:
      - strictly positive holding cost h_i > 0
      - nonnegative shortage penalty p_i >= 0
      - no inventory-state constraints that force simultaneous I>0 and L>0
        (safety-stock / service constraints are rejected separately)
    Unit purchasing costs must be nonnegative. Zero holding cost is rejected so
    the solver cannot silently operate outside the documented guarantee.
    """
    if n_periods <= 0:
        raise ValueError("n_periods must be positive")
    if not skus:
        raise ValueError("at least one SKU is required")
    for s in skus:
        if len(s.demand) != n_periods:
            raise ValueError(f"{s.sku_id}: demand length {len(s.demand)} != n_periods {n_periods}")
        if s.lead_time < 0:
            raise ValueError(f"{s.sku_id}: lead_time must be nonnegative")
        if s.initial_inventory < 0:
            raise ValueError(f"{s.sku_id}: initial_inventory must be nonnegative")
        if s.unit_cost < 0:
            raise ValueError(f"{s.sku_id}: unit_cost must be nonnegative")
        if s.holding_cost <= 0:
            raise ValueError(
                f"{s.sku_id}: holding_cost must be strictly positive (supported M2 domain "
                "for work-conserving optimality). Zero/negative holding is out of scope."
            )
        if s.shortage_penalty < 0:
            raise ValueError(f"{s.sku_id}: shortage_penalty must be nonnegative")
        for d in s.demand:
            if d < 0:
                raise ValueError(f"{s.sku_id}: demand values must be nonnegative")
        for t, qty in s.initial_pipeline.items():
            if t < 0 or t >= n_periods:
                raise ValueError(f"{s.sku_id}: pipeline period {t} outside [0, {n_periods})")
            if qty < 0:
                raise ValueError(f"{s.sku_id}: pipeline quantity must be nonnegative")


def check_service_config(cfg: Mapping[str, Any]) -> None:
    """Reject unsupported service / safety-stock constraint options.

    Deterministic M2 LP does not enforce fill-rate or cycle-service targets,
    and does not treat P90−P50 as a mandatory safety-stock constraint.
    """
    service = cfg.get("service") or {}
    use_quantiles = bool(service.get("use_quantiles", False))
    if use_quantiles:
        raise UnsupportedServiceConfigError(
            "M2 LP rejects service.use_quantiles=true: P90−P50 is not a valid "
            "fill-rate / safety-stock constraint in this formulation. Set "
            "use_quantiles=false and treat service metrics as descriptive outputs only."
        )
    # Soft warning path: target_value without enforcement is allowed if use_quantiles is false,
    # but explicitly requesting a constrained target_type with enforce flag is rejected.
    if bool(service.get("enforce_service_constraint", False)):
        raise UnsupportedServiceConfigError(
            "M2 LP does not support enforce_service_constraint. Compute fill rate / "
            "stockout periods as post-solve descriptive metrics only."
        )


def _arrival_expr(
    q: Dict[Tuple[str, int], pulp.LpVariable],
    sku: SKUSpec,
    t: int,
    n_periods: int,
) -> pulp.LpAffineExpression:
    """Arrival quantity available at the start of period t for serving demand."""
    lt = int(sku.lead_time)
    pipeline = float(sku.initial_pipeline.get(t, 0.0))
    if lt == 0:
        return q[(sku.sku_id, t)] + pipeline
    place_t = t - lt
    if place_t >= 0:
        return q[(sku.sku_id, place_t)] + pipeline
    return pulp.lpSum([]) + pipeline


def solve_lost_sales_lp(
    skus: Sequence[SKUSpec],
    n_periods: int,
    budget_per_period: BudgetSpec = None,
    *,
    disallow_beyond_horizon_orders: bool = True,
    time_limit_sec: int = 120,
    msg: bool = False,
) -> SolveResult:
    """Solve the corrected deterministic lost-sales inventory LP.

    Orders that would arrive after the last planning period are disallowed when
    ``disallow_beyond_horizon_orders`` is True (default): for lead time L,
    q[i,t] is fixed to 0 for all t > T-1-L. This avoids meaningless terminal
    purchases that never become available inside the horizon.
    """
    validate_instance(skus, n_periods)
    budgets = _as_budget_list(budget_per_period, n_periods)

    prob = pulp.LpProblem("LostSalesInventoryLP", pulp.LpMinimize)

    q: Dict[Tuple[str, int], pulp.LpVariable] = {}
    I: Dict[Tuple[str, int], pulp.LpVariable] = {}
    L: Dict[Tuple[str, int], pulp.LpVariable] = {}

    for s in skus:
        for t in range(n_periods):
            q[(s.sku_id, t)] = pulp.LpVariable(f"q_{s.sku_id}_{t}", lowBound=0, cat="Continuous")
            I[(s.sku_id, t)] = pulp.LpVariable(f"I_{s.sku_id}_{t}", lowBound=0, cat="Continuous")
            L[(s.sku_id, t)] = pulp.LpVariable(
                f"L_{s.sku_id}_{t}", lowBound=0, upBound=float(s.demand[t]), cat="Continuous"
            )

    # Disallow orders that arrive outside the horizon
    if disallow_beyond_horizon_orders:
        for s in skus:
            lt = int(s.lead_time)
            last_place = n_periods - 1 - lt
            for t in range(n_periods):
                if t > last_place:
                    prob += q[(s.sku_id, t)] == 0, f"no_beyond_horizon_{s.sku_id}_{t}"

    # Objective
    obj_terms = []
    for s in skus:
        for t in range(n_periods):
            obj_terms.append(s.unit_cost * q[(s.sku_id, t)])
            obj_terms.append(s.holding_cost * I[(s.sku_id, t)])
            obj_terms.append(s.shortage_penalty * L[(s.sku_id, t)])
    prob += pulp.lpSum(obj_terms)

    # Inventory balance
    for s in skus:
        for t in range(n_periods):
            prev_I = float(s.initial_inventory) if t == 0 else I[(s.sku_id, t - 1)]
            arrivals = _arrival_expr(q, s, t, n_periods)
            dem = float(s.demand[t])
            # I[t] = prev_I + A[t] - D[t] + L[t]
            prob += (
                I[(s.sku_id, t)] == prev_I + arrivals - dem + L[(s.sku_id, t)],
                f"balance_{s.sku_id}_{t}",
            )

    # Shared budget (order-placement expenditure)
    if budgets is not None:
        for t in range(n_periods):
            b = budgets[t]
            if b is None:
                continue
            prob += (
                pulp.lpSum(s.unit_cost * q[(s.sku_id, t)] for s in skus) <= float(b),
                f"budget_{t}",
            )

    status_code = prob.solve(pulp.PULP_CBC_CMD(msg=msg, timeLimit=int(time_limit_sec)))
    status_name = pulp.LpStatus.get(prob.status, str(prob.status))
    diagnostics: List[str] = [f"solver_status={status_name}", f"status_code={status_code}"]

    if pulp.LpStatus[prob.status] != "Optimal":
        return SolveResult(
            status=status_name,
            success=False,
            objective=None,
            decisions=None,
            summary={
                "mode": "lp",
                "status": status_name,
                "success": False,
                "objective_cost": None,
                "n_periods": n_periods,
                "n_skus": len(skus),
                "label": "synthetic_deterministic_planning",
            },
            diagnostics=diagnostics
            + [
                "Unsuccessful solve: no decision tables or KPIs generated.",
                "Do not interpret any prior artifacts as results of this run.",
            ],
            validation=None,
        )

    rows = []
    for s in skus:
        for t in range(n_periods):
            qv = float(q[(s.sku_id, t)].value() or 0.0)
            Iv = float(I[(s.sku_id, t)].value() or 0.0)
            Lv = float(L[(s.sku_id, t)].value() or 0.0)
            dem = float(s.demand[t])
            # Numerical arrivals for reporting
            lt = int(s.lead_time)
            pipeline = float(s.initial_pipeline.get(t, 0.0))
            if lt == 0:
                arrivals = qv + pipeline
            else:
                place_t = t - lt
                if place_t >= 0:
                    arrivals = float(q[(s.sku_id, place_t)].value() or 0.0) + pipeline
                else:
                    arrivals = pipeline
            fulfilled = dem - Lv
            rows.append(
                {
                    "sku_id": s.sku_id,
                    "period": t,
                    "demand": dem,
                    "q": qv,
                    "arrivals": arrivals,
                    "I": Iv,
                    "L": Lv,
                    "fulfilled": fulfilled,
                    "unit_cost": s.unit_cost,
                    "holding_cost": s.holding_cost,
                    "shortage_penalty": s.shortage_penalty,
                    "lead_time": s.lead_time,
                    "order_cost": s.unit_cost * qv,
                    "hold_cost": s.holding_cost * Iv,
                    "shortage_cost": s.shortage_penalty * Lv,
                }
            )

    decisions = pd.DataFrame(rows)
    objective = float(pulp.value(prob.objective))
    validation = validate_solution(skus, n_periods, decisions, objective, budgets)

    if not validation["ok"]:
        return SolveResult(
            status="ValidationFailed",
            success=False,
            objective=objective,
            decisions=None,
            summary={
                "mode": "lp",
                "status": "ValidationFailed",
                "success": False,
                "objective_cost": objective,
                "solver_status": status_name,
                "n_periods": n_periods,
                "n_skus": len(skus),
                "label": "synthetic_deterministic_planning",
            },
            diagnostics=diagnostics + validation.get("errors", []),
            validation=validation,
        )

    service = compute_service_metrics(decisions)
    cost_breakdown = {
        "ordering_cost": float(decisions["order_cost"].sum()),
        "holding_cost": float(decisions["hold_cost"].sum()),
        "shortage_cost": float(decisions["shortage_cost"].sum()),
        "total_objective": objective,
    }
    budget_util = None
    if budgets is not None:
        spend = (
            decisions.groupby("period", as_index=False)["order_cost"]
            .sum()
            .rename(columns={"order_cost": "spend"})
        )
        spend["budget"] = [budgets[int(p)] for p in spend["period"]]
        spend["utilization"] = [
            (float(sp) / float(b) if b is not None and float(b) > 0 else None)
            for sp, b in zip(spend["spend"], spend["budget"])
        ]
        budget_util = spend.to_dict(orient="records")

    summary = {
        "mode": "lp",
        "status": status_name,
        "success": True,
        "objective_cost": objective,
        "n_periods": n_periods,
        "n_skus": len(skus),
        "disallow_beyond_horizon_orders": disallow_beyond_horizon_orders,
        "costs": cost_breakdown,
        "service": service,
        "budget_utilization": budget_util,
        "label": "synthetic_deterministic_planning",
        "economic_note": (
            "Costs are synthetic planning parameters, not estimated from M5. "
            "unit_cost is order-placement purchase cost; holding_cost is per-unit "
            "end-of-period inventory charge; shortage_penalty is per-unit lost-sales penalty."
        ),
        "fractional_note": (
            "Decision variables are continuous nonnegative; fractional quantities "
            "are permitted in this LP approximation."
        ),
    }
    return SolveResult(
        status=status_name,
        success=True,
        objective=objective,
        decisions=decisions,
        summary=summary,
        diagnostics=diagnostics,
        validation=validation,
    )


def validate_solution(
    skus: Sequence[SKUSpec],
    n_periods: int,
    decisions: pd.DataFrame,
    reported_objective: float,
    budgets: Optional[List[Optional[float]]],
    tol: float = TOL,
) -> Dict[str, Any]:
    """Lightweight post-solve validation of conservation and bounds."""
    errors: List[str] = []
    sku_map = {s.sku_id: s for s in skus}

    for _, row in decisions.iterrows():
        sid = row["sku_id"]
        t = int(row["period"])
        s = sku_map[sid]
        if row["q"] < -tol or row["I"] < -tol or row["L"] < -tol:
            errors.append(f"negative variable at {sid},t={t}")
        if row["L"] > float(s.demand[t]) + tol:
            errors.append(f"lost sales exceed demand at {sid},t={t}")

        prev_I = float(s.initial_inventory) if t == 0 else float(
            decisions.loc[(decisions.sku_id == sid) & (decisions.period == t - 1), "I"].iloc[0]
        )
        expected_I = prev_I + float(row["arrivals"]) - float(s.demand[t]) + float(row["L"])
        if abs(expected_I - float(row["I"])) > tol:
            errors.append(
                f"inventory conservation violated at {sid},t={t}: "
                f"expected I={expected_I}, got {row['I']}"
            )

        # Lead-time arrival check
        lt = int(s.lead_time)
        pipeline = float(s.initial_pipeline.get(t, 0.0))
        if lt == 0:
            expected_A = float(row["q"]) + pipeline
        else:
            place_t = t - lt
            if place_t >= 0:
                q_place = float(
                    decisions.loc[(decisions.sku_id == sid) & (decisions.period == place_t), "q"].iloc[0]
                )
                expected_A = q_place + pipeline
            else:
                expected_A = pipeline
        if abs(expected_A - float(row["arrivals"])) > tol:
            errors.append(f"arrival mismatch at {sid},t={t}")

    # Budget
    if budgets is not None:
        for t in range(n_periods):
            b = budgets[t]
            if b is None:
                continue
            spend = float(
                decisions.loc[decisions.period == t].apply(
                    lambda r: r["unit_cost"] * r["q"], axis=1
                ).sum()
            )
            if spend > float(b) + tol:
                errors.append(f"budget violated at t={t}: spend={spend} > {b}")

    # Objective consistency
    recomputed = float(
        decisions["order_cost"].sum() + decisions["hold_cost"].sum() + decisions["shortage_cost"].sum()
    )
    if abs(recomputed - reported_objective) > max(tol, 1e-5 * max(1.0, abs(reported_objective))):
        errors.append(
            f"objective mismatch: reported={reported_objective}, recomputed={recomputed}"
        )

    # Under supported assumptions (h>0, no inventory-state constraints), optimal
    # solutions are work-conserving: no simultaneous positive I and L.
    for _, row in decisions.iterrows():
        if float(row["I"]) > tol and float(row["L"]) > tol:
            errors.append(
                f"non-work-conserving state at {row['sku_id']},t={int(row['period'])}: "
                f"I={row['I']}, L={row['L']}"
            )

    return {"ok": len(errors) == 0, "errors": errors, "recomputed_objective": recomputed}


def compute_service_metrics(decisions: pd.DataFrame) -> Dict[str, Any]:
    """Descriptive deterministic service metrics (not probabilistic guarantees)."""
    demand = float(decisions["demand"].sum())
    lost = float(decisions["L"].sum())
    fulfilled = float(decisions["fulfilled"].sum())
    if demand > 0:
        fill_rate = fulfilled / demand
    else:
        fill_rate = None  # undefined with zero total demand

    stockout_periods = int((decisions["L"] > TOL).sum())
    total_periods = int(len(decisions))
    # Fraction of SKU-periods with zero lost sales. Preferred name:
    # stockout_free_period_rate. Not a probabilistic cycle-service level.
    stockout_free_period_rate = (
        1.0 - (stockout_periods / total_periods) if total_periods else None
    )

    by_sku = []
    for sid, g in decisions.groupby("sku_id"):
        d = float(g["demand"].sum())
        f = float(g["fulfilled"].sum())
        by_sku.append(
            {
                "sku_id": sid,
                "demand": d,
                "fulfilled": f,
                "lost_sales": float(g["L"].sum()),
                "fill_rate": (f / d) if d > 0 else None,
                "stockout_periods": int((g["L"] > TOL).sum()),
            }
        )

    return {
        "fill_rate": fill_rate,
        "total_demand": demand,
        "total_fulfilled": fulfilled,
        "total_lost_sales": lost,
        "stockout_periods": stockout_periods,
        "stockout_free_period_rate": stockout_free_period_rate,
        "note": (
            "Deterministic planning KPIs only. Fill rate = fulfilled/demand "
            "(None if demand=0). stockout_free_period_rate = fraction of "
            "SKU-periods with zero lost sales — not a probabilistic cycle "
            "service level."
        ),
        "by_sku": by_sku,
    }


def write_successful_outputs(
    result: SolveResult,
    out_dir: Union[str, Path],
    *,
    config_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Write decision tables and summaries only for successful solves."""
    if not result.success or result.decisions is None:
        raise RuntimeError("Refusing to write decision outputs for unsuccessful solve")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    dec_path = out / "lp_decisions.csv"
    result.decisions.to_csv(dec_path, index=False)
    paths["decisions_csv"] = str(dec_path)

    summary = dict(result.summary)
    summary["validation"] = result.validation
    summary["diagnostics"] = result.diagnostics
    sum_path = out / "optimization_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    paths["summary_json"] = str(sum_path)

    if config_snapshot is not None:
        cfg_path = out / "input_config.json"
        cfg_path.write_text(json.dumps(config_snapshot, indent=2))
        paths["config_json"] = str(cfg_path)

    val_path = out / "solution_validation.json"
    val_path.write_text(json.dumps(result.validation, indent=2))
    paths["validation_json"] = str(val_path)

    return paths


def write_failure_outputs(
    result: SolveResult,
    out_dir: Union[str, Path],
    *,
    config_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Write failure status only — never decision tables or KPI CSVs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Remove stale success artifacts if present in this M2 output dir
    for stale in ("lp_decisions.csv", "optimization_kpis.csv", "solution_validation.json"):
        p = out / stale
        if p.exists():
            p.unlink()

    payload = {
        "mode": "lp",
        "status": result.status,
        "success": False,
        "objective_cost": result.objective,
        "diagnostics": result.diagnostics,
        "validation": result.validation,
        "label": "synthetic_deterministic_planning",
        "note": "Unsuccessful solve: no decision tables or performance KPIs produced.",
    }
    sum_path = out / "optimization_summary.json"
    sum_path.write_text(json.dumps(payload, indent=2))
    paths = {"summary_json": str(sum_path)}
    if config_snapshot is not None:
        cfg_path = out / "input_config.json"
        cfg_path.write_text(json.dumps(config_snapshot, indent=2))
        paths["config_json"] = str(cfg_path)
    return paths


def build_demand_matrix(
    dfq: pd.DataFrame, horizon_weeks: int
) -> Tuple[pd.DataFrame, List[Tuple[str, str]], List[int]]:
    """Legacy helper: sort weeks chronologically and take the first horizon rows.

    Week identifiers are treated as labels sorted lexicographically/numerically;
    lead-time arithmetic must use dense period positions, not week ID arithmetic.
    """
    items = sorted(dfq[["store_id", "item_id"]].drop_duplicates().itertuples(index=False, name=None))
    weeks = sorted(dfq["week"].unique().tolist())[:horizon_weeks]
    dfh = dfq[dfq["week"].isin(weeks)].copy()
    return dfh, items, weeks


def lp_optimize(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """CLI-oriented wrapper around the corrected LP.

    Demand input remains certainty-equivalent (p50 or historical proxy).
    Unsupported service constraints are rejected. Successful outputs write only
    under cfg['runtime']['logs_dir'] (callers should set an M2 path to avoid
    overwriting historical reports/).
    """
    check_service_config(cfg)

    from .data_interface import load_or_build_quantiles, load_economics_defaults

    econ = load_economics_defaults(cfg)
    dfq = load_or_build_quantiles(cfg)
    horizon = int(cfg.get("horizon_weeks", 8))
    budget = cfg.get("capacity", {}).get("budget_per_week", None)
    lead_default = int(cfg.get("lead_times_default", 0))
    time_limit = int(cfg.get("solver", {}).get("time_limit_sec", 120))

    dfh, items, weeks = build_demand_matrix(dfq, horizon)
    n_periods = len(weeks)
    week_to_period = {w: i for i, w in enumerate(weeks)}

    dem_p50 = dfh.set_index(["store_id", "item_id", "week"])["p50"].to_dict()

    skus: List[SKUSpec] = []
    for store_id, item_id in items:
        demand = [float(dem_p50.get((store_id, item_id, w), 0.0)) for w in weeks]
        skus.append(
            SKUSpec(
                sku_id=f"{store_id}__{item_id}",
                demand=demand,
                unit_cost=float(econ["c"]),
                holding_cost=float(econ["h"]),
                shortage_penalty=float(econ["p"]),
                lead_time=lead_default,
                initial_inventory=0.0,
                initial_pipeline={},
            )
        )

    result = solve_lost_sales_lp(
        skus,
        n_periods,
        budget_per_period=budget,
        time_limit_sec=time_limit,
    )

    reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports/m2_inventory_correctness"))
    if result.success:
        # Attach legacy week labels for compatibility
        assert result.decisions is not None
        period_to_week = {i: w for w, i in week_to_period.items()}
        dec = result.decisions.copy()
        dec["week"] = dec["period"].map(period_to_week)
        parts = dec["sku_id"].str.split("__", n=1, expand=True)
        dec["store_id"] = parts[0]
        dec["item_id"] = parts[1]
        result.decisions = dec
        paths = write_successful_outputs(result, reports_dir, config_snapshot={"horizon_weeks": horizon})
        summary = dict(result.summary)
        summary["decisions_csv"] = paths["decisions_csv"]
        return summary

    paths = write_failure_outputs(result, reports_dir)
    summary = dict(result.summary)
    summary["decisions_csv"] = None
    summary["summary_json"] = paths["summary_json"]
    return summary
