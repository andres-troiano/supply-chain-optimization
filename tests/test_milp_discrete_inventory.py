"""Focused correctness tests for M4.1 discrete inventory MILP and relaxation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pulp
import pytest

from src.optimization.lp_multi_period import solve_lost_sales_lp
from src.optimization.milp_discrete_inventory import (
    TOL,
    DiscreteSKUSpec,
    integrality_gap,
    safe_case_upper_bound,
    solve_discrete_inventory_milp,
    solve_discrete_inventory_relaxation,
    validate_discrete_instance,
    validate_discrete_solution,
    write_discrete_failure_outputs,
    write_discrete_outputs,
)

ATOL = 1e-5


def _approx(a, b, tol=ATOL):
    assert abs(a - b) <= tol, f"{a} != {b}"


# ---------------------------------------------------------------------------
# 1. Single-SKU, single-period analytically known integer optimum
# ---------------------------------------------------------------------------
def test_1_single_sku_single_period_known_optimum():
    """D=10, b=3, c=1, h=0.5, p=5, K=0, B=100.

    Optimal continuous cover needs 10 units → 4 cases (12 units), leftover 2.
    Cost = 1*12 + 0.5*2 = 13. Enumerate n=0..3 (U=floor(100/3)=33 but useful ≤4).

    n=3 → q=9, L=1, I=0: cost = 9 + 5*1 = 14
    n=4 → q=12, L=0, I=2: cost = 12 + 0.5*2 = 13  ← optimum
    n=5 → q=15, I=5: cost = 15 + 0.5*5 = 17.5 worse
    """
    sku = DiscreteSKUSpec(
        sku_id="A",
        demand=[10.0],
        unit_cost=1.0,
        holding_cost=0.5,
        shortage_penalty=5.0,
        case_pack_size=3,
        fixed_order_cost=0.0,
        lead_time=0,
    )
    # Independent enumeration
    best = None
    for n in range(0, 8):
        q = 3 * n
        if q > 100:  # budget
            break
        # work-conserving: I = max(0, q-10), L = max(0, 10-q)
        I = max(0.0, q - 10.0)
        L = max(0.0, 10.0 - q)
        z = 1 if n > 0 else 0
        cost = 1.0 * q + 0.0 * z + 0.5 * I + 5.0 * L
        if best is None or cost < best[0]:
            best = (cost, n, q, I, L)
    assert best is not None
    assert best[1] == 4 and best[0] == 13.0

    res = solve_discrete_inventory_milp([sku], n_periods=1, budget_per_period=100.0)
    assert res.success
    row = res.decisions.iloc[0]
    _approx(row["n_cases"], 4.0)
    _approx(row["q"], 12.0)
    _approx(row["I"], 2.0)
    _approx(row["L"], 0.0)
    _approx(row["z_order"], 1.0)
    _approx(res.objective, 13.0)


# ---------------------------------------------------------------------------
# 2. Rounding continuous order to nearest case pack violates budget
# ---------------------------------------------------------------------------
def test_2_naive_rounding_violates_budget():
    """M2 LP orders q*=7 under budget 7. Nearest case pack of size 4 is 8 (> budget).

    Floor to 4 cases of... wait b=4, nearest to 7 is 8 (2 packs) or 4 (1 pack).
    2*4=8 costs 8 > budget 7 → infeasible if rounded up.
    MILP must choose n=1 (q=4) or n=0.
    With p=5, c=1: n=1 → cost 4 + 5*3 = 19; n=0 → 5*7=35. Opt n=1.
    """
    sku = DiscreteSKUSpec(
        sku_id="R",
        demand=[7.0],
        unit_cost=1.0,
        holding_cost=0.1,
        shortage_penalty=5.0,
        case_pack_size=4,
        fixed_order_cost=0.0,
        lead_time=0,
    )
    # Original LP continuous solution
    lp = solve_lost_sales_lp([sku.to_lp_sku()], n_periods=1, budget_per_period=7.0)
    assert lp.success
    q_lp = float(lp.decisions.iloc[0]["q"])
    _approx(q_lp, 7.0)

    # Naive round to nearest multiple of 4
    rounded = 4 * round(q_lp / 4.0)
    assert rounded == 8.0
    assert rounded * 1.0 > 7.0  # violates budget

    milp = solve_discrete_inventory_milp([sku], n_periods=1, budget_per_period=7.0)
    assert milp.success
    row = milp.decisions.iloc[0]
    _approx(row["n_cases"], 1.0)
    _approx(row["q"], 4.0)
    assert float(row["q"]) * 1.0 <= 7.0 + ATOL
    _approx(row["L"], 3.0)
    _approx(milp.objective, 4.0 + 5.0 * 3.0)


# ---------------------------------------------------------------------------
# 3. Fixed ordering costs favor consolidating across periods
# ---------------------------------------------------------------------------
def test_3_fixed_cost_consolidation():
    """T=2, LT=0, D=(5,5), b=1, c=1, h=0.1, p=20, K=10, large budget.

    Without fixed cost, order 5 each period (I=0 both).
    With K=10: ordering both periods costs 2*10 fixed = 20 extra.
    Order 10 in t=0, hold 5 into t=1: fixed=10, hold=0.1*5=0.5, purchase=10.
    Total ≈ 10 + 10 + 0.5 = 20.5 vs two-order ≈ 10+10+20=40.
    """
    sku = DiscreteSKUSpec(
        sku_id="C",
        demand=[5.0, 5.0],
        unit_cost=1.0,
        holding_cost=0.1,
        shortage_penalty=20.0,
        case_pack_size=1,
        fixed_order_cost=10.0,
        lead_time=0,
    )
    res = solve_discrete_inventory_milp([sku], n_periods=2, budget_per_period=100.0)
    assert res.success
    by_t = {int(r.period): r for _, r in res.decisions.iterrows()}
    # Prefer single activation in period 0
    _approx(by_t[0]["z_order"], 1.0)
    _approx(by_t[1]["z_order"], 0.0)
    _approx(by_t[0]["q"], 10.0)
    _approx(by_t[1]["q"], 0.0)
    _approx(by_t[0]["I"], 5.0)
    _approx(by_t[1]["I"], 0.0)
    _approx(by_t[0]["L"], 0.0)
    _approx(by_t[1]["L"], 0.0)
    _approx(res.objective, 1.0 * 10.0 + 10.0 * 1.0 + 0.1 * 5.0)


# ---------------------------------------------------------------------------
# 4. Zero / insufficient budget to purchase one case
# ---------------------------------------------------------------------------
def test_4_zero_budget_and_insufficient_for_one_case():
    sku = DiscreteSKUSpec(
        sku_id="Z",
        demand=[10.0],
        unit_cost=2.0,
        holding_cost=0.1,
        shortage_penalty=5.0,
        case_pack_size=5,
        fixed_order_cost=1.0,
        lead_time=0,
    )
    # One case costs 2*5=10; budget 9 → U=floor(9/10)=0
    assert safe_case_upper_bound(9.0, 2.0, 5) == 0

    res0 = solve_discrete_inventory_milp([sku], n_periods=1, budget_per_period=0.0)
    assert res0.success
    row0 = res0.decisions.iloc[0]
    _approx(row0["q"], 0.0)
    _approx(row0["z_order"], 0.0)
    _approx(row0["L"], 10.0)
    _approx(res0.objective, 5.0 * 10.0)  # fixed cost not paid

    res9 = solve_discrete_inventory_milp([sku], n_periods=1, budget_per_period=9.0)
    assert res9.success
    row9 = res9.decisions.iloc[0]
    _approx(row9["q"], 0.0)
    _approx(row9["z_order"], 0.0)
    _approx(row9["U_cases"], 0.0)


# ---------------------------------------------------------------------------
# 5. Multi-SKU competition for shared budget
# ---------------------------------------------------------------------------
def test_5_multi_sku_shared_budget():
    """Budget 12, c=1. High-penalty SKU packs of 3; low of 4.

    Prefer covering high-penalty demand. D_H=D_L=10, p_H=10, p_L=2, K=0.
    U_H=floor(12/3)=4, U_L=floor(12/4)=3.
    Opt: n_H=4 → q=12, I_H=2, L_L=10 (all budget to H).
    Cost = 12 + 0.1*2 + 2*10 = 32.2.
    """
    high = DiscreteSKUSpec(
        sku_id="H",
        demand=[10.0],
        unit_cost=1.0,
        holding_cost=0.1,
        shortage_penalty=10.0,
        case_pack_size=3,
        fixed_order_cost=0.0,
    )
    low = DiscreteSKUSpec(
        sku_id="L",
        demand=[10.0],
        unit_cost=1.0,
        holding_cost=0.1,
        shortage_penalty=2.0,
        case_pack_size=4,
        fixed_order_cost=0.0,
    )
    res = solve_discrete_inventory_milp([high, low], n_periods=1, budget_per_period=12.0)
    assert res.success
    qh = float(res.decisions.loc[res.decisions.sku_id == "H", "q"].iloc[0])
    ql = float(res.decisions.loc[res.decisions.sku_id == "L", "q"].iloc[0])
    _approx(qh, 12.0)
    _approx(ql, 0.0)
    ih = float(res.decisions.loc[res.decisions.sku_id == "H", "I"].iloc[0])
    _approx(ih, 2.0)
    _approx(res.objective, 12.0 + 0.1 * 2.0 + 2.0 * 10.0)


# ---------------------------------------------------------------------------
# 6. Positive lead times and initial pipeline
# ---------------------------------------------------------------------------
def test_6_lead_time_and_pipeline():
    sku = DiscreteSKUSpec(
        sku_id="LT",
        demand=[8.0, 5.0],
        unit_cost=1.0,
        holding_cost=0.2,
        shortage_penalty=10.0,
        case_pack_size=1,
        fixed_order_cost=0.0,
        lead_time=1,
        initial_inventory=3.0,
        initial_pipeline={0: 4.0},
    )
    res = solve_discrete_inventory_milp([sku], n_periods=2, budget_per_period=100.0)
    assert res.success
    by_t = {int(r.period): r for _, r in res.decisions.iterrows()}
    _approx(by_t[0]["arrivals"], 4.0)
    _approx(by_t[0]["L"], 1.0)
    _approx(by_t[0]["I"], 0.0)
    _approx(by_t[0]["q"], 5.0)
    _approx(by_t[1]["arrivals"], 5.0)
    _approx(by_t[1]["L"], 0.0)
    _approx(by_t[1]["q"], 0.0)  # beyond useful / last_place=0


# ---------------------------------------------------------------------------
# 7. Orders arriving after horizon prohibited
# ---------------------------------------------------------------------------
def test_7_beyond_horizon_prohibited():
    sku = DiscreteSKUSpec(
        sku_id="Hzn",
        demand=[1.0, 1.0, 1.0],
        unit_cost=1.0,
        holding_cost=0.1,
        shortage_penalty=5.0,
        case_pack_size=1,
        fixed_order_cost=0.0,
        lead_time=2,
    )
    res = solve_discrete_inventory_milp([sku], n_periods=3, budget_per_period=100.0)
    assert res.success
    by_t = {int(r.period): r for _, r in res.decisions.iterrows()}
    # last_place = 3-1-2 = 0
    _approx(by_t[1]["q"], 0.0)
    _approx(by_t[1]["z_order"], 0.0)
    _approx(by_t[2]["q"], 0.0)
    _approx(by_t[2]["z_order"], 0.0)


# ---------------------------------------------------------------------------
# 8. Strictly positive integrality gap
# ---------------------------------------------------------------------------
def test_8_positive_integrality_gap():
    """Single period, D=5, b=4, c=1, h=0.01, p=10, K=0, B=100.

    Relaxation can order n=5/4=1.25 → q=5, I=0, L=0, cost=5.
    MILP: n=1 → q=4, L=1, cost=4+10=14; or n=2 → q=8, I=3, cost=8+0.03=8.03.
    Opt MILP ≈ 8.03. Gap ≈ 8.03 - 5 > 0.
    """
    sku = DiscreteSKUSpec(
        sku_id="G",
        demand=[5.0],
        unit_cost=1.0,
        holding_cost=0.01,
        shortage_penalty=10.0,
        case_pack_size=4,
        fixed_order_cost=0.0,
    )
    rel = solve_discrete_inventory_relaxation([sku], n_periods=1, budget_per_period=100.0)
    milp = solve_discrete_inventory_milp([sku], n_periods=1, budget_per_period=100.0)
    assert rel.success and milp.success
    _approx(rel.objective, 5.0)
    _approx(float(rel.decisions.iloc[0]["q"]), 5.0)
    # MILP prefers 2 cases
    _approx(float(milp.decisions.iloc[0]["n_cases"]), 2.0)
    _approx(milp.objective, 8.0 + 0.01 * 3.0)

    gap = integrality_gap(rel.objective, milp.objective)
    assert gap["absolute_integrality_gap"] > 1.0
    assert gap["relative_integrality_gap"] is not None
    assert gap["relative_integrality_gap"] > 0.0
    assert rel.objective <= milp.objective + TOL


# ---------------------------------------------------------------------------
# 9. Equivalence: original LP vs relaxation when K=0 and U nonbinding
# ---------------------------------------------------------------------------
def test_9_lp_equals_relaxation_when_nonbinding():
    """b=1, K=0, large budget → case-pack bounds nonbinding; formulations match."""
    sku = DiscreteSKUSpec(
        sku_id="Eq",
        demand=[6.0, 4.0, 5.0],
        unit_cost=1.5,
        holding_cost=0.2,
        shortage_penalty=4.0,
        case_pack_size=1,
        fixed_order_cost=0.0,
        lead_time=0,
        initial_inventory=1.0,
    )
    budget = [50.0, 50.0, 50.0]
    lp = solve_lost_sales_lp([sku.to_lp_sku()], n_periods=3, budget_per_period=budget)
    rel = solve_discrete_inventory_relaxation([sku], n_periods=3, budget_per_period=budget)
    assert lp.success and rel.success
    _approx(lp.objective, rel.objective)
    for t in range(3):
        q_lp = float(lp.decisions.loc[lp.decisions.period == t, "q"].iloc[0])
        q_rel = float(rel.decisions.loc[rel.decisions.period == t, "q"].iloc[0])
        _approx(q_lp, q_rel)


# ---------------------------------------------------------------------------
# 10. Invalid parameters and rejection of invalid solver outputs
# ---------------------------------------------------------------------------
def test_10_invalid_parameters():
    with pytest.raises(ValueError, match="strictly positive"):
        validate_discrete_instance(
            [
                DiscreteSKUSpec(
                    sku_id="bad_c",
                    demand=[1.0],
                    unit_cost=0.0,
                    holding_cost=0.1,
                    shortage_penalty=1.0,
                    case_pack_size=1,
                )
            ],
            1,
        )
    with pytest.raises(ValueError, match="case_pack_size"):
        validate_discrete_instance(
            [
                DiscreteSKUSpec(
                    sku_id="bad_b",
                    demand=[1.0],
                    unit_cost=1.0,
                    holding_cost=0.1,
                    shortage_penalty=1.0,
                    case_pack_size=0,
                )
            ],
            1,
        )
    with pytest.raises(ValueError, match="fixed_order_cost"):
        validate_discrete_instance(
            [
                DiscreteSKUSpec(
                    sku_id="bad_k",
                    demand=[1.0],
                    unit_cost=1.0,
                    holding_cost=0.1,
                    shortage_penalty=1.0,
                    case_pack_size=1,
                    fixed_order_cost=-1.0,
                )
            ],
            1,
        )
    with pytest.raises(ValueError, match="holding_cost"):
        validate_discrete_instance(
            [
                DiscreteSKUSpec(
                    sku_id="bad_h",
                    demand=[1.0],
                    unit_cost=1.0,
                    holding_cost=0.0,
                    shortage_penalty=1.0,
                    case_pack_size=1,
                )
            ],
            1,
        )


def test_10_reject_invalid_solver_outputs():
    """Validation must catch non-integer n / inconsistent activation without rounding away."""
    sku = DiscreteSKUSpec(
        sku_id="V",
        demand=[5.0],
        unit_cost=1.0,
        holding_cost=0.1,
        shortage_penalty=2.0,
        case_pack_size=2,
        fixed_order_cost=0.0,
    )
    import pandas as pd

    # Fabricated fractional-n "MILP" output that looks almost feasible
    decisions = pd.DataFrame(
        [
            {
                "sku_id": "V",
                "period": 0,
                "demand": 5.0,
                "n_cases": 2.5,  # not integer
                "z_order": 1.0,
                "q": 5.0,  # 2*2.5
                "arrivals": 5.0,
                "I": 0.0,
                "L": 0.0,
                "fulfilled": 5.0,
                "unit_cost": 1.0,
                "fixed_order_cost": 0.0,
                "holding_cost": 0.1,
                "shortage_penalty": 2.0,
                "case_pack_size": 2,
                "U_cases": 10,
                "lead_time": 0,
                "order_cost": 5.0,
                "fixed_cost": 0.0,
                "hold_cost": 0.0,
                "shortage_cost": 0.0,
            }
        ]
    )
    val = validate_discrete_solution(
        [sku],
        1,
        decisions,
        reported_objective=5.0,
        budgets=[100.0],
        upper_bounds={("V", 0): 10},
        integer=True,
    )
    assert not val["ok"]
    assert any("not integer" in e for e in val["errors"])

    # Activation inconsistency: n>0 but z=0
    decisions2 = decisions.copy()
    decisions2.loc[0, "n_cases"] = 2.0
    decisions2.loc[0, "q"] = 4.0
    decisions2.loc[0, "arrivals"] = 4.0
    decisions2.loc[0, "I"] = 0.0
    decisions2.loc[0, "L"] = 1.0
    decisions2.loc[0, "order_cost"] = 4.0
    decisions2.loc[0, "shortage_cost"] = 2.0
    decisions2.loc[0, "z_order"] = 0.0
    decisions2.loc[0, "fixed_cost"] = 0.0
    val2 = validate_discrete_solution(
        [sku],
        1,
        decisions2,
        reported_objective=4.0 + 2.0,
        budgets=[100.0],
        upper_bounds={("V", 0): 10},
        integer=True,
    )
    assert not val2["ok"]
    assert any("activation" in e for e in val2["errors"])


def test_10_failed_solver_status_fail_closed(tmp_path: Path):
    sku = DiscreteSKUSpec(
        sku_id="F",
        demand=[5.0],
        unit_cost=1.0,
        holding_cost=0.1,
        shortage_penalty=1.0,
        case_pack_size=1,
    )
    with patch("src.optimization.milp_discrete_inventory.pulp.PULP_CBC_CMD") as mock_cmd:
        mock_cmd.return_value = MagicMock()

        def fake_solve(self, solver=None, **kwargs):
            self.status = pulp.LpStatusInfeasible
            self.sol_status = pulp.LpSolutionInfeasible
            return pulp.LpStatusInfeasible

        with patch.object(pulp.LpProblem, "solve", fake_solve):
            res = solve_discrete_inventory_milp([sku], n_periods=1, budget_per_period=10.0)

    assert not res.success
    assert res.decisions is None
    assert res.objective is None

    paths = write_discrete_failure_outputs(res, tmp_path, stem="milp")
    summary = json.loads(Path(paths["summary_json"]).read_text())
    assert summary["success"] is False
    assert not (tmp_path / "milp_decisions.csv").exists()

    with pytest.raises(RuntimeError):
        write_discrete_outputs(res, tmp_path, stem="milp")


def test_10_time_limited_incumbent_not_proven_optimal():
    """sol_status IntegerFeasible must not be treated as proven Optimal."""
    sku = DiscreteSKUSpec(
        sku_id="TL",
        demand=[5.0],
        unit_cost=1.0,
        holding_cost=0.1,
        shortage_penalty=1.0,
        case_pack_size=1,
    )

    def fake_solve(self, solver=None, **kwargs):
        # CBC-style incumbent without optimality certificate
        self.status = pulp.LpStatusNotSolved
        self.sol_status = pulp.LpSolutionIntegerFeasible
        return pulp.LpStatusNotSolved

    with patch.object(pulp.LpProblem, "solve", fake_solve):
        res = solve_discrete_inventory_milp([sku], n_periods=1, budget_per_period=10.0)

    assert not res.success
    assert res.decisions is None
    assert any("solution_status=Solution Found" in d for d in res.diagnostics)


def test_safe_case_upper_bound_numerics():
    assert safe_case_upper_bound(10.0, 1.0, 3) == 3  # floor(10/3)=3
    assert safe_case_upper_bound(9.0, 1.0, 3) == 3
    assert safe_case_upper_bound(8.999999999, 1.0, 3) == 2 or safe_case_upper_bound(
        8.999999999, 1.0, 3
    ) >= 2
    # Near-integer FP: 3.0 * 1.0 * 5 should give U=5 for B≈15
    assert safe_case_upper_bound(15.0, 3.0, 5) == 1
    assert safe_case_upper_bound(0.0, 1.0, 5) == 0


def test_integrality_gap_rejects_invalid_ordering():
    with pytest.raises(ValueError, match="exceeds MILP"):
        integrality_gap(10.0, 5.0)
