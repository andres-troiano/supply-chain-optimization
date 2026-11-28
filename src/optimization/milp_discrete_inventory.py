"""Mixed-integer discrete procurement extension of the M2 lost-sales LP (M4.1).

Adds case-pack integer orders, binary order activation, and fixed ordering costs.
Provides the full MILP and an explicit continuous relaxation that retains the
same integer-derived case upper bounds U[i,t].

Modeling assumption (documented): fixed ordering costs K[i] enter the objective
only; they do **not** consume the shared purchasing budget B[t]. The budget
constrains variable purchasing spend sum_i c[i]*q[i,t] only.

Inventory balance, lead-time / pipeline semantics, beyond-horizon prohibition,
and work-conserving assumptions are inherited from the corrected M2 LP.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd
import pulp

from .lp_multi_period import (
    TOL,
    BudgetSpec,
    SKUSpec,
    SolveResult,
    _as_budget_list,
    _arrival_expr,
    compute_service_metrics,
    validate_instance as validate_lp_instance,
)

ModeName = str  # "milp" | "relaxation"


@dataclass
class DiscreteSKUSpec:
    """SKU planning entity with case-pack and fixed-order-cost parameters."""

    sku_id: str
    demand: Sequence[float]
    unit_cost: float  # c[i] > 0
    holding_cost: float  # h[i] > 0
    shortage_penalty: float  # p[i] >= 0
    case_pack_size: int  # b[i] >= 1
    fixed_order_cost: float = 0.0  # K[i] >= 0
    lead_time: int = 0
    initial_inventory: float = 0.0
    initial_pipeline: Mapping[int, float] = field(default_factory=dict)

    def to_lp_sku(self) -> SKUSpec:
        return SKUSpec(
            sku_id=self.sku_id,
            demand=self.demand,
            unit_cost=self.unit_cost,
            holding_cost=self.holding_cost,
            shortage_penalty=self.shortage_penalty,
            lead_time=self.lead_time,
            initial_inventory=self.initial_inventory,
            initial_pipeline=self.initial_pipeline,
        )


def safe_case_upper_bound(budget: float, unit_cost: float, case_pack_size: int) -> int:
    """Numerically safe U = floor(B / (c * b)).

    Adds a tiny relative epsilon before flooring so values that are mathematically
    integral but slightly below due to floating-point division are not floored
    down by one. Does not use arbitrary Big-M constants.
    """
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    if unit_cost <= 0:
        raise ValueError("unit_cost must be strictly positive for case upper bounds")
    if case_pack_size < 1:
        raise ValueError("case_pack_size must be a positive integer")
    denom = unit_cost * float(case_pack_size)
    if budget == 0.0:
        return 0
    ratio = float(budget) / denom
    # Relative epsilon: tolerate FP noise near integers without crossing true floors.
    eps = 1e-9 * max(1.0, abs(ratio))
    return max(0, int(math.floor(ratio + eps)))


def demand_derived_case_upper_bound(sku: DiscreteSKUSpec, t: int, n_periods: int) -> int:
    """Finite U when no purchasing budget is configured for period t.

    Orders arriving at a = t + lead_time can only serve demand in periods a..T-1.
    Under supported costs (c>0, h>0), a finite demand horizon, no terminal salvage,
    and no inventory-state constraints that reward leftover stock, ordering more
    cases than needed to cover remaining servable demand cannot improve the
    objective. ceil(remaining_demand / b) is therefore an optimality-preserving
    finite bound — not budget-derived, and not an unboundedness / dual-ray claim.
    """
    lt = int(sku.lead_time)
    arrive = t + lt
    if arrive >= n_periods:
        return 0
    remaining = float(sum(sku.demand[arrive:]))
    if remaining <= 0:
        return 0
    b = int(sku.case_pack_size)
    # ceil(remaining / b) with FP safety
    return max(0, int(math.ceil(remaining / b - 1e-12)))


def validate_discrete_instance(skus: Sequence[DiscreteSKUSpec], n_periods: int) -> None:
    """Validate MILP / relaxation inputs (strictly positive unit costs, etc.)."""
    if n_periods <= 0:
        raise ValueError("n_periods must be positive")
    if not skus:
        raise ValueError("at least one SKU is required")
    # Reuse M2 domain checks via LP projection (h>0, p>=0, ...).
    validate_lp_instance([s.to_lp_sku() for s in skus], n_periods)
    for s in skus:
        if s.unit_cost <= 0:
            raise ValueError(
                f"{s.sku_id}: unit_cost must be strictly positive for discrete procurement "
                "(needed for case upper bounds and budget coupling)"
            )
        if int(s.case_pack_size) != s.case_pack_size or s.case_pack_size < 1:
            raise ValueError(f"{s.sku_id}: case_pack_size must be a positive integer")
        if s.fixed_order_cost < 0:
            raise ValueError(f"{s.sku_id}: fixed_order_cost must be nonnegative")


def compute_upper_bounds(
    skus: Sequence[DiscreteSKUSpec],
    n_periods: int,
    budgets: Optional[List[Optional[float]]],
) -> Dict[Tuple[str, int], int]:
    """Compute integer-derived U[i,t] for every SKU-period.

    When a finite budget B[t] is set: U = floor(B[t] / (c[i]*b[i])).
    When B[t] is None: use the demand-derived bound (no Big-M).
    Beyond-horizon placement periods receive U=0.
    """
    U: Dict[Tuple[str, int], int] = {}
    for s in skus:
        lt = int(s.lead_time)
        last_place = n_periods - 1 - lt
        for t in range(n_periods):
            if t > last_place:
                U[(s.sku_id, t)] = 0
                continue
            if budgets is None or budgets[t] is None:
                U[(s.sku_id, t)] = demand_derived_case_upper_bound(s, t, n_periods)
            else:
                U[(s.sku_id, t)] = safe_case_upper_bound(
                    float(budgets[t]), s.unit_cost, int(s.case_pack_size)
                )
    return U


def _is_proven_optimal(prob: pulp.LpProblem) -> Tuple[bool, str, str]:
    """Require both PuLP problem status and solution status to be Optimal.

    A time-limited CBC incumbent may surface as sol_status == IntegerFeasible
    ("Solution Found") without a proven optimality certificate. Fail closed.
    """
    status_name = pulp.LpStatus.get(prob.status, str(prob.status))
    sol_status = getattr(prob, "sol_status", None)
    sol_name = pulp.LpSolution.get(sol_status, str(sol_status))
    ok = (
        pulp.LpStatus[prob.status] == "Optimal"
        and sol_status == pulp.LpSolutionOptimal
    )
    return ok, status_name, sol_name


def _build_and_solve(
    skus: Sequence[DiscreteSKUSpec],
    n_periods: int,
    budget_per_period: BudgetSpec,
    *,
    integer: bool,
    disallow_beyond_horizon_orders: bool,
    time_limit_sec: int,
    msg: bool,
) -> SolveResult:
    validate_discrete_instance(skus, n_periods)
    budgets = _as_budget_list(budget_per_period, n_periods)
    U = compute_upper_bounds(skus, n_periods, budgets)

    mode: ModeName = "milp" if integer else "relaxation"
    prob_name = "DiscreteInventoryMILP" if integer else "DiscreteInventoryRelaxation"
    prob = pulp.LpProblem(prob_name, pulp.LpMinimize)

    n_cat = "Integer" if integer else "Continuous"
    z_cat = "Binary" if integer else "Continuous"

    n_var: Dict[Tuple[str, int], pulp.LpVariable] = {}
    z_var: Dict[Tuple[str, int], pulp.LpVariable] = {}
    q: Dict[Tuple[str, int], pulp.LpVariable] = {}
    I: Dict[Tuple[str, int], pulp.LpVariable] = {}
    L: Dict[Tuple[str, int], pulp.LpVariable] = {}

    for s in skus:
        for t in range(n_periods):
            u = U[(s.sku_id, t)]
            n_var[(s.sku_id, t)] = pulp.LpVariable(
                f"n_{s.sku_id}_{t}", lowBound=0, upBound=u, cat=n_cat
            )
            z_var[(s.sku_id, t)] = pulp.LpVariable(
                f"z_{s.sku_id}_{t}", lowBound=0, upBound=1, cat=z_cat
            )
            q[(s.sku_id, t)] = pulp.LpVariable(
                f"q_{s.sku_id}_{t}", lowBound=0, cat="Continuous"
            )
            I[(s.sku_id, t)] = pulp.LpVariable(
                f"I_{s.sku_id}_{t}", lowBound=0, cat="Continuous"
            )
            L[(s.sku_id, t)] = pulp.LpVariable(
                f"L_{s.sku_id}_{t}",
                lowBound=0,
                upBound=float(s.demand[t]),
                cat="Continuous",
            )

    # Case-pack linking, activation, zero-U / beyond-horizon handling
    for s in skus:
        b = int(s.case_pack_size)
        lt = int(s.lead_time)
        last_place = n_periods - 1 - lt
        for t in range(n_periods):
            u = U[(s.sku_id, t)]
            beyond = disallow_beyond_horizon_orders and t > last_place
            if beyond or u == 0:
                # Explicit zero: no arbitrary Big-M; orders impossible
                prob += n_var[(s.sku_id, t)] == 0, f"n_zero_{s.sku_id}_{t}"
                prob += z_var[(s.sku_id, t)] == 0, f"z_zero_{s.sku_id}_{t}"
                prob += q[(s.sku_id, t)] == 0, f"q_zero_{s.sku_id}_{t}"
            else:
                prob += (
                    q[(s.sku_id, t)] == b * n_var[(s.sku_id, t)],
                    f"casepack_{s.sku_id}_{t}",
                )
                prob += (
                    n_var[(s.sku_id, t)] <= u * z_var[(s.sku_id, t)],
                    f"activate_ub_{s.sku_id}_{t}",
                )
                prob += (
                    n_var[(s.sku_id, t)] >= z_var[(s.sku_id, t)],
                    f"activate_lb_{s.sku_id}_{t}",
                )

    # Objective: variable purchase + fixed order + holding + shortage
    # Fixed costs do NOT appear in the budget constraint (see module docstring).
    obj_terms = []
    for s in skus:
        for t in range(n_periods):
            obj_terms.append(s.unit_cost * q[(s.sku_id, t)])
            obj_terms.append(s.fixed_order_cost * z_var[(s.sku_id, t)])
            obj_terms.append(s.holding_cost * I[(s.sku_id, t)])
            obj_terms.append(s.shortage_penalty * L[(s.sku_id, t)])
    prob += pulp.lpSum(obj_terms)

    # Inventory balance (corrected M2 lost-sales form)
    lp_skus = [s.to_lp_sku() for s in skus]
    for s in lp_skus:
        for t in range(n_periods):
            prev_I = float(s.initial_inventory) if t == 0 else I[(s.sku_id, t - 1)]
            arrivals = _arrival_expr(q, s, t, n_periods)
            dem = float(s.demand[t])
            prob += (
                I[(s.sku_id, t)] == prev_I + arrivals - dem + L[(s.sku_id, t)],
                f"balance_{s.sku_id}_{t}",
            )

    # Shared purchasing budget — variable spend only (not fixed costs)
    if budgets is not None:
        for t in range(n_periods):
            bgt = budgets[t]
            if bgt is None:
                continue
            prob += (
                pulp.lpSum(s.unit_cost * q[(s.sku_id, t)] for s in skus) <= float(bgt),
                f"budget_{t}",
            )

    t0 = time.perf_counter()
    status_code = prob.solve(pulp.PULP_CBC_CMD(msg=msg, timeLimit=int(time_limit_sec)))
    runtime = time.perf_counter() - t0
    proven, status_name, sol_name = _is_proven_optimal(prob)
    diagnostics: List[str] = [
        f"mode={mode}",
        f"solver_status={status_name}",
        f"solution_status={sol_name}",
        f"status_code={status_code}",
        f"runtime_sec={runtime:.6f}",
        "fixed_order_costs_excluded_from_budget=True",
    ]

    if not proven:
        return SolveResult(
            status=status_name,
            success=False,
            objective=None,
            decisions=None,
            summary={
                "mode": mode,
                "status": status_name,
                "solution_status": sol_name,
                "success": False,
                "objective_cost": None,
                "n_periods": n_periods,
                "n_skus": len(skus),
                "runtime_sec": runtime,
                "label": "synthetic_deterministic_planning",
                "note": (
                    "Unsuccessful or unproven solve: no decision tables or KPIs. "
                    "Time-limited incumbents are not treated as proven optima."
                ),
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
            nv = float(n_var[(s.sku_id, t)].value() or 0.0)
            zv = float(z_var[(s.sku_id, t)].value() or 0.0)
            qv = float(q[(s.sku_id, t)].value() or 0.0)
            Iv = float(I[(s.sku_id, t)].value() or 0.0)
            Lv = float(L[(s.sku_id, t)].value() or 0.0)
            dem = float(s.demand[t])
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
                    "n_cases": nv,
                    "z_order": zv,
                    "q": qv,
                    "arrivals": arrivals,
                    "I": Iv,
                    "L": Lv,
                    "fulfilled": fulfilled,
                    "unit_cost": s.unit_cost,
                    "fixed_order_cost": s.fixed_order_cost,
                    "holding_cost": s.holding_cost,
                    "shortage_penalty": s.shortage_penalty,
                    "case_pack_size": int(s.case_pack_size),
                    "U_cases": U[(s.sku_id, t)],
                    "lead_time": s.lead_time,
                    "order_cost": s.unit_cost * qv,
                    "fixed_cost": s.fixed_order_cost * zv,
                    "hold_cost": s.holding_cost * Iv,
                    "shortage_cost": s.shortage_penalty * Lv,
                }
            )

    decisions = pd.DataFrame(rows)
    objective = float(pulp.value(prob.objective))
    validation = validate_discrete_solution(
        skus,
        n_periods,
        decisions,
        objective,
        budgets,
        U,
        integer=integer,
        disallow_beyond_horizon_orders=disallow_beyond_horizon_orders,
    )

    if not validation["ok"]:
        return SolveResult(
            status="ValidationFailed",
            success=False,
            objective=objective,
            decisions=None,
            summary={
                "mode": mode,
                "status": "ValidationFailed",
                "solution_status": sol_name,
                "success": False,
                "objective_cost": objective,
                "solver_status": status_name,
                "n_periods": n_periods,
                "n_skus": len(skus),
                "runtime_sec": runtime,
                "label": "synthetic_deterministic_planning",
            },
            diagnostics=diagnostics + validation.get("errors", []),
            validation=validation,
        )

    service = compute_service_metrics(decisions)
    cost_breakdown = {
        "variable_purchasing_cost": float(decisions["order_cost"].sum()),
        "fixed_ordering_cost": float(decisions["fixed_cost"].sum()),
        "holding_cost": float(decisions["hold_cost"].sum()),
        "shortage_cost": float(decisions["shortage_cost"].sum()),
        "total_objective": objective,
    }
    total_units = float(decisions["q"].sum())
    if integer:
        activated = int((decisions["z_order"] > 0.5).sum())
        fractional_activation_mass = None
    else:
        activated = None
        fractional_activation_mass = float(decisions["z_order"].sum())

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
        "mode": mode,
        "status": status_name,
        "solution_status": sol_name,
        "success": True,
        "objective_cost": objective,
        "n_periods": n_periods,
        "n_skus": len(skus),
        "runtime_sec": runtime,
        "disallow_beyond_horizon_orders": disallow_beyond_horizon_orders,
        "costs": cost_breakdown,
        "total_units_ordered": total_units,
        "activated_orders": activated,
        "fractional_activation_mass": fractional_activation_mass,
        "service": service,
        "budget_utilization": budget_util,
        "upper_bounds": {f"{k[0]}__{k[1]}": v for k, v in U.items()},
        "label": "synthetic_deterministic_planning",
        "kpi_note": (
            "Synthetic, forecast-conditional planning KPIs — not realized business outcomes."
        ),
        "economic_note": (
            "Costs are synthetic planning parameters. Fixed ordering costs enter the "
            "objective but do not consume the purchasing budget."
        ),
        "formulation_note": (
            "A = original M2 LP (no case packs / fixed costs). "
            "B = continuous relaxation of this MILP. "
            "C = full MILP. Only B vs C is an integrality-gap comparison."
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


def solve_discrete_inventory_milp(
    skus: Sequence[DiscreteSKUSpec],
    n_periods: int,
    budget_per_period: BudgetSpec = None,
    *,
    disallow_beyond_horizon_orders: bool = True,
    time_limit_sec: int = 120,
    msg: bool = False,
) -> SolveResult:
    """Solve the full discrete-procurement MILP (integer cases, binary activation)."""
    return _build_and_solve(
        skus,
        n_periods,
        budget_per_period,
        integer=True,
        disallow_beyond_horizon_orders=disallow_beyond_horizon_orders,
        time_limit_sec=time_limit_sec,
        msg=msg,
    )


def solve_discrete_inventory_relaxation(
    skus: Sequence[DiscreteSKUSpec],
    n_periods: int,
    budget_per_period: BudgetSpec = None,
    *,
    disallow_beyond_horizon_orders: bool = True,
    time_limit_sec: int = 120,
    msg: bool = False,
) -> SolveResult:
    """Solve the continuous relaxation of the discrete-procurement MILP.

    n continuous ≥ 0, z continuous in [0,1]; same integer-derived U bounds.
    """
    return _build_and_solve(
        skus,
        n_periods,
        budget_per_period,
        integer=False,
        disallow_beyond_horizon_orders=disallow_beyond_horizon_orders,
        time_limit_sec=time_limit_sec,
        msg=msg,
    )


def validate_discrete_solution(
    skus: Sequence[DiscreteSKUSpec],
    n_periods: int,
    decisions: pd.DataFrame,
    reported_objective: float,
    budgets: Optional[List[Optional[float]]],
    upper_bounds: Mapping[Tuple[str, int], int],
    *,
    integer: bool,
    disallow_beyond_horizon_orders: bool = True,
    tol: float = TOL,
) -> Dict[str, Any]:
    """Independent post-solve validation. Does not silently round solver outputs."""
    errors: List[str] = []
    sku_map = {s.sku_id: s for s in skus}

    for _, row in decisions.iterrows():
        sid = str(row["sku_id"])
        t = int(row["period"])
        s = sku_map[sid]
        b = int(s.case_pack_size)
        nv = float(row["n_cases"])
        zv = float(row["z_order"])
        qv = float(row["q"])
        Iv = float(row["I"])
        Lv = float(row["L"])
        u = int(upper_bounds[(sid, t)])

        if qv < -tol or Iv < -tol or Lv < -tol or nv < -tol or zv < -tol:
            errors.append(f"negative variable at {sid},t={t}")
        if Lv > float(s.demand[t]) + tol:
            errors.append(f"lost sales exceed demand at {sid},t={t}")
        if zv > 1.0 + tol:
            errors.append(f"z exceeds 1 at {sid},t={t}: z={zv}")

        # Case-pack linking q = b * n (exact up to tol; no silent rounding)
        if abs(qv - b * nv) > tol:
            errors.append(
                f"case-pack link violated at {sid},t={t}: q={qv}, b*n={b * nv}"
            )

        if integer:
            if abs(nv - round(nv)) > tol:
                errors.append(f"n not integer at {sid},t={t}: n={nv}")
            if abs(zv - round(zv)) > tol or round(zv) not in (0, 1):
                errors.append(f"z not binary at {sid},t={t}: z={zv}")
            # Activation consistency for integer solutions
            n_int = int(round(nv))
            z_int = int(round(zv))
            if n_int > 0 and z_int != 1:
                errors.append(f"activation missing at {sid},t={t}: n={n_int}, z={z_int}")
            if z_int == 1 and n_int < 1:
                errors.append(f"activation without order at {sid},t={t}")
            if n_int > u + 1e-9:
                errors.append(f"n exceeds U at {sid},t={t}: n={n_int}, U={u}")
        else:
            # Continuous activation consistency: n <= U*z, n >= z (within tol)
            if nv > u * zv + tol:
                errors.append(
                    f"relaxation activation UB violated at {sid},t={t}: "
                    f"n={nv}, U*z={u * zv}"
                )
            if nv + tol < zv and u > 0:
                errors.append(
                    f"relaxation activation LB violated at {sid},t={t}: n={nv}, z={zv}"
                )
            if nv > u + tol:
                errors.append(f"n exceeds U at {sid},t={t}: n={nv}, U={u}")

        # Beyond-horizon / zero-U prohibition
        lt = int(s.lead_time)
        last_place = n_periods - 1 - lt
        if disallow_beyond_horizon_orders and t > last_place:
            if abs(qv) > tol or abs(nv) > tol or abs(zv) > tol:
                errors.append(f"beyond-horizon order at {sid},t={t}")
        if u == 0 and (abs(qv) > tol or abs(nv) > tol or abs(zv) > tol):
            errors.append(f"nonzero order with U=0 at {sid},t={t}")

        # Inventory balance
        prev_I = float(s.initial_inventory) if t == 0 else float(
            decisions.loc[(decisions.sku_id == sid) & (decisions.period == t - 1), "I"].iloc[0]
        )
        expected_I = prev_I + float(row["arrivals"]) - float(s.demand[t]) + Lv
        if abs(expected_I - Iv) > tol:
            errors.append(
                f"inventory conservation violated at {sid},t={t}: "
                f"expected I={expected_I}, got {Iv}"
            )

        # Lead-time / pipeline alignment
        pipeline = float(s.initial_pipeline.get(t, 0.0))
        if lt == 0:
            expected_A = qv + pipeline
        else:
            place_t = t - lt
            if place_t >= 0:
                q_place = float(
                    decisions.loc[
                        (decisions.sku_id == sid) & (decisions.period == place_t), "q"
                    ].iloc[0]
                )
                expected_A = q_place + pipeline
            else:
                expected_A = pipeline
        if abs(expected_A - float(row["arrivals"])) > tol:
            errors.append(f"arrival mismatch at {sid},t={t}")

    # Budgets (variable purchasing only)
    if budgets is not None:
        for t in range(n_periods):
            bgt = budgets[t]
            if bgt is None:
                continue
            spend = float(
                decisions.loc[decisions.period == t]
                .apply(lambda r: r["unit_cost"] * r["q"], axis=1)
                .sum()
            )
            if spend > float(bgt) + tol:
                errors.append(f"budget violated at t={t}: spend={spend} > {bgt}")

    # Objective reconstruction from cost components
    recomputed = float(
        decisions["order_cost"].sum()
        + decisions["fixed_cost"].sum()
        + decisions["hold_cost"].sum()
        + decisions["shortage_cost"].sum()
    )
    if abs(recomputed - reported_objective) > max(tol, 1e-5 * max(1.0, abs(reported_objective))):
        errors.append(
            f"objective mismatch: reported={reported_objective}, recomputed={recomputed}"
        )

    # Work-conserving under M2 assumptions (h>0, no inventory-state constraints)
    for _, row in decisions.iterrows():
        if float(row["I"]) > tol and float(row["L"]) > tol:
            errors.append(
                f"non-work-conserving state at {row['sku_id']},t={int(row['period'])}: "
                f"I={row['I']}, L={row['L']}"
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "recomputed_objective": recomputed,
        "integer": integer,
    }


def integrality_gap(
    objective_relaxation: float,
    objective_milp: float,
    *,
    tol: float = TOL,
) -> Dict[str, Any]:
    """Absolute and relative integrality gaps (minimization).

    Distinct from the solver's optimality gap. Relative gap uses the MILP
    objective as denominator when it is strictly positive.
    """
    if objective_relaxation > objective_milp + tol:
        raise ValueError(
            f"relaxation objective {objective_relaxation} exceeds MILP "
            f"{objective_milp} beyond tolerance — invalid for minimization"
        )
    abs_gap = float(objective_milp - objective_relaxation)
    if objective_milp > tol:
        rel_gap = abs_gap / float(objective_milp)
    else:
        rel_gap = None
    return {
        "objective_relaxation": float(objective_relaxation),
        "objective_milp": float(objective_milp),
        "absolute_integrality_gap": abs_gap,
        "relative_integrality_gap": rel_gap,
        "relative_gap_denominator": "objective_milp" if rel_gap is not None else None,
        "note": (
            "Integrality gap = obj(MILP) - obj(relaxation). "
            "Not the CBC optimality gap. Not comparable to the original M2 LP."
        ),
    }


def write_discrete_outputs(
    result: SolveResult,
    out_dir: Union[str, Path],
    *,
    stem: str,
    config_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Write successful discrete solve artifacts; refuse unsuccessful solves."""
    if not result.success or result.decisions is None:
        raise RuntimeError("Refusing to write decision outputs for unsuccessful solve")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    dec_path = out / f"{stem}_decisions.csv"
    result.decisions.to_csv(dec_path, index=False)
    paths["decisions_csv"] = str(dec_path)

    summary = dict(result.summary)
    summary["validation"] = result.validation
    summary["diagnostics"] = result.diagnostics
    sum_path = out / f"{stem}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    paths["summary_json"] = str(sum_path)

    val_path = out / f"{stem}_validation.json"
    val_path.write_text(json.dumps(result.validation, indent=2))
    paths["validation_json"] = str(val_path)

    if config_snapshot is not None:
        cfg_path = out / f"{stem}_config.json"
        cfg_path.write_text(json.dumps(config_snapshot, indent=2))
        paths["config_json"] = str(cfg_path)

    return paths


def write_discrete_failure_outputs(
    result: SolveResult,
    out_dir: Union[str, Path],
    *,
    stem: str,
    config_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Write failure status only — never decision tables or KPI CSVs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for stale in (
        f"{stem}_decisions.csv",
        f"{stem}_validation.json",
    ):
        p = out / stale
        if p.exists():
            p.unlink()

    payload = {
        "mode": result.summary.get("mode"),
        "status": result.status,
        "success": False,
        "objective_cost": result.objective,
        "diagnostics": result.diagnostics,
        "validation": result.validation,
        "label": "synthetic_deterministic_planning",
        "note": "Unsuccessful solve: no decision tables or performance KPIs produced.",
    }
    sum_path = out / f"{stem}_summary.json"
    sum_path.write_text(json.dumps(payload, indent=2))
    paths = {"summary_json": str(sum_path)}
    if config_snapshot is not None:
        cfg_path = out / f"{stem}_config.json"
        cfg_path.write_text(json.dumps(config_snapshot, indent=2))
        paths["config_json"] = str(cfg_path)
    return paths
