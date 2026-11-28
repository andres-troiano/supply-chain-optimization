"""Focused correctness and integration tests for M4.2 forecast-to-planning."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pulp
import pytest

from src.models.run_m4_2_multi_horizon import (
    HORIZONS,
    build_forecast_artifact,
    build_multi_horizon_targets,
    select_planning_series,
    validate_forecast_artifact,
)
from src.optimization.forecast_planning_interface import (
    ForecastInterfaceError,
    SyntheticParamRules,
    build_synthetic_operations,
    forecasts_to_demand_matrix,
    horizon_to_period,
    ops_to_discrete_skus,
    validate_forecast_frame,
)
from src.optimization.lp_multi_period import solve_lost_sales_lp
from src.optimization.milp_discrete_inventory import (
    integrality_gap,
    solve_discrete_inventory_milp,
    solve_discrete_inventory_relaxation,
)


# ---------------------------------------------------------------------------
# 1. Direct target construction for h=1..4
# ---------------------------------------------------------------------------
def test_1_direct_target_construction():
    df = pd.DataFrame(
        {
            "store_id": ["CA_1"] * 6,
            "item_id": ["FOODS_1"] * 6,
            "week_start_date": pd.to_datetime(
                [
                    "2014-01-04",
                    "2014-01-11",
                    "2014-01-18",
                    "2014-01-25",
                    "2014-02-01",
                    "2014-02-08",
                ]
            ),
            "weekly_sales": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    out = build_multi_horizon_targets(df, HORIZONS)
    # Origin 2014-01-04 → h1=01-11 (2), h2=01-18 (3), h3=01-25 (4), h4=02-01 (5)
    row = out[out["week_start_date"] == "2014-01-04"].iloc[0]
    assert row["target_h1"] == 2.0
    assert row["target_h2"] == 3.0
    assert row["target_h3"] == 4.0
    assert row["target_h4"] == 5.0
    assert (row["target_date_h1"] - row["week_start_date"]).days == 7
    assert (row["target_date_h4"] - row["week_start_date"]).days == 28


# ---------------------------------------------------------------------------
# 2. Temporal label / feature availability (calendar alignment)
# ---------------------------------------------------------------------------
def test_2_temporal_alignment_and_no_wm_yr_wk_arithmetic():
    origins = pd.date_range("2014-06-01", periods=5, freq="7D")
    df = pd.DataFrame(
        {
            "store_id": ["S"] * 5,
            "item_id": ["I"] * 5,
            "week_start_date": origins,
            "weekly_sales": np.arange(5, dtype=float),
            "wm_yr_wk": [99999, 10000, 10001, 1, 2],  # deliberately nonsensical
        }
    )
    out = build_multi_horizon_targets(df)
    for h in HORIZONS:
        ok = out[f"target_h{h}"].notna()
        deltas = (out.loc[ok, f"target_date_h{h}"] - out.loc[ok, "week_start_date"]).dt.days
        assert (deltas == 7 * h).all()


# ---------------------------------------------------------------------------
# 3. Identical forecast origin across horizons
# ---------------------------------------------------------------------------
def test_3_identical_forecast_origin():
    origin = pd.Timestamp("2014-09-20")
    origin_rows = pd.DataFrame(
        {
            "store_id": ["CA_1", "TX_1"],
            "item_id": ["FOODS_1", "FOODS_2"],
            "vol_bin": ["high", "low"],
            "zero_bin": ["dense", "sparse"],
        }
    )
    preds = {h: np.array([float(h), float(h) + 0.5]) for h in HORIZONS}
    model_ids = {h: f"m_h{h}" for h in HORIZONS}
    fcst = build_forecast_artifact(origin_rows, preds, origin, model_ids)
    validate_forecast_artifact(fcst, n_series=2)
    assert fcst["forecast_origin"].nunique() == 1
    assert fcst["forecast_origin"].iloc[0] == origin


# ---------------------------------------------------------------------------
# 4. Forecast interface completeness and uniqueness
# ---------------------------------------------------------------------------
def test_4_forecast_interface_completeness():
    origin = pd.Timestamp("2014-09-20")
    rows = []
    for sid, store, item in [("A__X", "A", "X"), ("B__Y", "B", "Y")]:
        for h in HORIZONS:
            rows.append(
                {
                    "series_id": sid,
                    "store_id": store,
                    "item_id": item,
                    "forecast_origin": origin,
                    "target_date": origin + pd.Timedelta(days=7 * h),
                    "horizon": h,
                    "forecast_raw": float(h),
                    "forecast_clip": float(h),
                    "model_id": f"m{h}",
                }
            )
    fcst = validate_forecast_frame(pd.DataFrame(rows), expected_origin=origin, n_series=2)
    mat = forecasts_to_demand_matrix(fcst)
    assert len(mat) == 2
    assert mat.iloc[0]["demand"] == [1.0, 2.0, 3.0, 4.0]


# ---------------------------------------------------------------------------
# 5. Rejection of invalid optimizer inputs
# ---------------------------------------------------------------------------
def test_5_reject_invalid_forecast_inputs():
    origin = pd.Timestamp("2014-09-20")
    base = []
    for h in HORIZONS:
        base.append(
            {
                "series_id": "S__I",
                "store_id": "S",
                "item_id": "I",
                "forecast_origin": origin,
                "target_date": origin + pd.Timedelta(days=7 * h),
                "horizon": h,
                "forecast_raw": 1.0,
                "forecast_clip": 1.0,
                "model_id": "m",
            }
        )
    ok = pd.DataFrame(base)
    validate_forecast_frame(ok)

    bad = ok.copy()
    bad.loc[0, "forecast_clip"] = -1.0
    with pytest.raises(ForecastInterfaceError, match="negative"):
        validate_forecast_frame(bad)

    bad2 = ok.copy()
    bad2.loc[0, "forecast_raw"] = np.nan
    with pytest.raises(ForecastInterfaceError, match="non-finite"):
        validate_forecast_frame(bad2)

    bad3 = pd.concat([ok, ok.iloc[[0]]], ignore_index=True)
    with pytest.raises(ForecastInterfaceError, match="duplicate"):
        validate_forecast_frame(bad3)

    bad4 = ok[ok["horizon"] != 3].copy()
    with pytest.raises(ForecastInterfaceError):
        validate_forecast_frame(bad4)

    bad5 = ok.copy()
    bad5.loc[0, "target_date"] = origin + pd.Timedelta(days=9)
    with pytest.raises(ForecastInterfaceError, match="misaligned"):
        validate_forecast_frame(bad5)


# ---------------------------------------------------------------------------
# 6. Horizon ↔ period mapping
# ---------------------------------------------------------------------------
def test_6_horizon_period_mapping():
    assert horizon_to_period(1) == 0
    assert horizon_to_period(2) == 1
    assert horizon_to_period(3) == 2
    assert horizon_to_period(4) == 3
    with pytest.raises(ForecastInterfaceError):
        horizon_to_period(5)


# ---------------------------------------------------------------------------
# 7. End-to-end on small controlled forecasting fixture
# ---------------------------------------------------------------------------
def test_7_end_to_end_controlled_fixture():
    origin = pd.Timestamp("2014-09-20")
    rows = []
    for store, item, demands in [
        ("CA_1", "FOODS_1", [5.0, 5.0, 5.0, 5.0]),
        ("TX_1", "HOUSE_1", [3.0, 4.0, 3.0, 4.0]),
    ]:
        for h, d in zip(HORIZONS, demands):
            rows.append(
                {
                    "series_id": f"{store}__{item}",
                    "store_id": store,
                    "item_id": item,
                    "forecast_origin": origin,
                    "target_date": origin + pd.Timedelta(days=7 * h),
                    "horizon": h,
                    "forecast_raw": d,
                    "forecast_clip": d,
                    "model_id": "fixture",
                }
            )
    fcst = validate_forecast_frame(pd.DataFrame(rows), n_series=2)
    demand_df = forecasts_to_demand_matrix(fcst)

    # Synthetic history at/before origin only
    hist_rows = []
    for store, item in [("CA_1", "FOODS_1"), ("TX_1", "HOUSE_1")]:
        for w in pd.date_range(origin - pd.Timedelta(days=28), origin, freq="7D"):
            hist_rows.append(
                {
                    "store_id": store,
                    "item_id": item,
                    "week_start_date": w,
                    "weekly_sales": 4.0,
                }
            )
    hist = pd.DataFrame(hist_rows)
    ops = build_synthetic_operations(demand_df, hist, rules=SyntheticParamRules())
    assert all(b >= 0 for b in ops["budget_per_period"])
    assert len(ops["budget_per_period"]) == 4

    skus = ops_to_discrete_skus(ops)
    milp = solve_discrete_inventory_milp(
        skus, n_periods=4, budget_per_period=ops["budget_per_period"], time_limit_sec=30
    )
    assert milp.success
    assert milp.validation["ok"]
    # Periods match horizons
    assert set(milp.decisions["period"]) == {0, 1, 2, 3}


# ---------------------------------------------------------------------------
# 8. Lead times and initial pipeline through integration interface
# ---------------------------------------------------------------------------
def test_8_lead_time_pipeline_through_interface():
    origin = pd.Timestamp("2014-09-20")
    rows = []
    for h in HORIZONS:
        rows.append(
            {
                "series_id": "S__I",
                "store_id": "S",
                "item_id": "I",
                "forecast_origin": origin,
                "target_date": origin + pd.Timedelta(days=7 * h),
                "horizon": h,
                "forecast_raw": 6.0,
                "forecast_clip": 6.0,
                "model_id": "m",
            }
        )
    demand_df = forecasts_to_demand_matrix(pd.DataFrame(rows))
    hist = pd.DataFrame(
        {
            "store_id": ["S"] * 5,
            "item_id": ["I"] * 5,
            "week_start_date": pd.date_range(origin - pd.Timedelta(days=28), origin, freq="7D"),
            "weekly_sales": [8.0] * 5,
        }
    )
    # Force LT cycle position: series index 0 → lead_time_cycle[0]=0; use custom rules
    rules = SyntheticParamRules(lead_time_cycle=(1, 1, 1, 1), case_pack_cycle=(1, 1, 1, 1))
    ops = build_synthetic_operations(demand_df, hist, rules=rules)
    sku = ops["skus"][0]
    assert sku["lead_time"] == 1
    assert 0 in sku["initial_pipeline"]
    assert sku["initial_pipeline"][0] > 0

    disc = ops_to_discrete_skus(ops)[0]
    res = solve_discrete_inventory_milp(
        [disc], n_periods=4, budget_per_period=ops["budget_per_period"]
    )
    assert res.success
    by_t = {int(r.period): r for _, r in res.decisions.iterrows()}
    # Pipeline arrival in period 0
    assert by_t[0]["arrivals"] >= disc.initial_pipeline[0] - 1e-6
    # Beyond-horizon: last_place = 4-1-1=2 → period 3 q=0
    assert by_t[3]["q"] == 0.0


# ---------------------------------------------------------------------------
# 9. Fail-closed unsuccessful optimization
# ---------------------------------------------------------------------------
def test_9_fail_closed_unsuccessful_optimization():
    from src.optimization.milp_discrete_inventory import DiscreteSKUSpec

    sku = DiscreteSKUSpec(
        sku_id="F",
        demand=[5.0, 5.0, 5.0, 5.0],
        unit_cost=1.0,
        holding_cost=0.2,
        shortage_penalty=4.0,
        case_pack_size=1,
        fixed_order_cost=1.0,
    )

    def fake_solve(self, solver=None, **kwargs):
        self.status = pulp.LpStatusNotSolved
        self.sol_status = pulp.LpSolutionIntegerFeasible
        return pulp.LpStatusNotSolved

    with patch.object(pulp.LpProblem, "solve", fake_solve):
        res = solve_discrete_inventory_milp([sku], 4, budget_per_period=[10, 10, 10, 10])
    assert not res.success
    assert res.decisions is None
    assert res.objective is None


# ---------------------------------------------------------------------------
# 10. LP relaxation lower bound vs MILP
# ---------------------------------------------------------------------------
def test_10_relaxation_lower_bounds_milp():
    from src.optimization.milp_discrete_inventory import DiscreteSKUSpec

    skus = [
        DiscreteSKUSpec(
            sku_id="A",
            demand=[5.0, 4.0, 6.0, 3.0],
            unit_cost=1.0,
            holding_cost=0.2,
            shortage_penalty=5.0,
            case_pack_size=2,
            fixed_order_cost=3.0,
            lead_time=1,
            initial_inventory=2.0,
            initial_pipeline={0: 1.0},
        ),
        DiscreteSKUSpec(
            sku_id="B",
            demand=[3.0, 3.0, 3.0, 3.0],
            unit_cost=1.5,
            holding_cost=0.25,
            shortage_penalty=4.0,
            case_pack_size=3,
            fixed_order_cost=2.0,
            lead_time=0,
            initial_inventory=1.0,
        ),
    ]
    budgets = [20.0, 18.0, 18.0, 15.0]
    rel = solve_discrete_inventory_relaxation(skus, 4, budgets)
    milp = solve_discrete_inventory_milp(skus, 4, budgets)
    assert rel.success and milp.success
    assert rel.objective <= milp.objective + 1e-6
    gap = integrality_gap(rel.objective, milp.objective)
    assert gap["absolute_integrality_gap"] >= -1e-9

    # Original LP still runs on same demand (no fixed costs / packs)
    lp = solve_lost_sales_lp([s.to_lp_sku() for s in skus], 4, budgets)
    assert lp.success


def test_planning_series_selection_deterministic():
    rows = []
    strata = [
        ("low", "mixed"),
        ("low", "sparse"),
        ("mid", "dense"),
        ("mid", "mixed"),
        ("mid", "sparse"),
        ("high", "dense"),
        ("high", "mixed"),
        ("high", "sparse"),
    ]
    for vb, zb in strata:
        for k in range(10):
            rows.append(
                {
                    "store_id": f"{vb}_{zb}_{k}",
                    "item_id": f"ITEM_{k}",
                    "vol_bin": vb,
                    "zero_bin": zb,
                }
            )
    manifest = pd.DataFrame(rows)
    a = select_planning_series(manifest, seed=42042)
    b = select_planning_series(manifest, seed=42042)
    assert len(a) == 24
    pd.testing.assert_frame_equal(
        a.sort_values(["store_id", "item_id"]).reset_index(drop=True),
        b.sort_values(["store_id", "item_id"]).reset_index(drop=True),
    )
