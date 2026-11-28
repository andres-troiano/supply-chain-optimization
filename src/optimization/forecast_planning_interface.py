"""Forecast-to-optimizer interface for M4.2 certainty-equivalent planning.

Converts a validated multi-horizon forecast artifact into DiscreteSKUSpec /
SKUSpec demand vectors for the existing M2 LP and M4.1 MILP.

Timing convention (compatible with M2/M4.1):
  - Forecast issued at end of week t (forecast_origin).
  - Planning periods 0..3 correspond to weeks t+1 .. t+4 (horizons h=1..4).
  - Initial inventory is available immediately before period-0 receipts/demand.
  - Orders placed at the beginning of each planning period.
  - LT=0 orders arrive before that period's demand.
  - Positive LT orders arrive after the specified number of periods.
  - Initial pipeline = orders placed before the horizon.
  - Orders arriving after the last planning period remain prohibited.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.optimization.lp_multi_period import SKUSpec
from src.optimization.milp_discrete_inventory import DiscreteSKUSpec

PLAN_HORIZONS = (1, 2, 3, 4)
N_PERIODS = 4


class ForecastInterfaceError(ValueError):
    """Invalid forecast artifact or optimizer demand mapping."""


@dataclass(frozen=True)
class SyntheticParamRules:
    """Predeclared synthetic operational parameter rules (not estimated from M5 ops)."""

    seed: int = 42042
    # Costs
    base_unit_cost: float = 1.0
    holding_frac_of_c: float = 0.20
    shortage_mult_of_c: float = 4.0
    fixed_cost_base: float = 2.0
    fixed_cost_per_pack_unit: float = 0.5
    # Case packs / lead times (cycled by sorted series index)
    case_pack_cycle: Tuple[int, ...] = (1, 2, 3, 4, 2, 3, 1, 4)
    lead_time_cycle: Tuple[int, ...] = (0, 1, 2, 1, 0, 2, 1, 0)
    # Initial state from history available at/before origin
    init_inv_weeks: float = 0.5  # fraction of trailing 4-week mean
    pipeline_weeks: float = 0.35
    # Shared budgets: fraction of sum_i c_i * mean_demand per period
    budget_frac_of_nominal: Tuple[float, ...] = (0.85, 0.80, 0.80, 0.75)
    trailing_weeks: int = 4


def validate_forecast_frame(
    fcst: pd.DataFrame,
    *,
    expected_origin: Optional[pd.Timestamp] = None,
    n_series: Optional[int] = None,
) -> pd.DataFrame:
    """Reject missing/duplicate/negative/nonfinite/misaligned forecast inputs."""
    required = {
        "series_id",
        "store_id",
        "item_id",
        "forecast_origin",
        "target_date",
        "horizon",
        "forecast_raw",
        "forecast_clip",
        "model_id",
    }
    missing = required - set(fcst.columns)
    if missing:
        raise ForecastInterfaceError(f"forecast artifact missing columns: {sorted(missing)}")

    out = fcst.copy()
    out["forecast_origin"] = pd.to_datetime(out["forecast_origin"])
    out["target_date"] = pd.to_datetime(out["target_date"])
    out["horizon"] = out["horizon"].astype(int)

    if out["horizon"].isna().any():
        raise ForecastInterfaceError("horizon contains nulls")
    if set(out["horizon"].unique()) != set(PLAN_HORIZONS):
        raise ForecastInterfaceError(
            f"horizons must be exactly {PLAN_HORIZONS}, got {sorted(out['horizon'].unique())}"
        )
    if out["forecast_origin"].nunique() != 1:
        raise ForecastInterfaceError("all rows must share one forecast origin")
    origin = out["forecast_origin"].iloc[0]
    if expected_origin is not None and pd.Timestamp(origin) != pd.Timestamp(expected_origin):
        raise ForecastInterfaceError(
            f"forecast origin {origin.date()} != expected {pd.Timestamp(expected_origin).date()}"
        )

    if out.duplicated(["series_id", "horizon"]).any():
        raise ForecastInterfaceError("duplicate series_id×horizon rows")
    if out.duplicated(["store_id", "item_id", "horizon"]).any():
        raise ForecastInterfaceError("duplicate store×item×horizon rows")

    for sid, g in out.groupby("series_id"):
        if set(g["horizon"]) != set(PLAN_HORIZONS) or len(g) != 4:
            raise ForecastInterfaceError(f"series {sid} missing complete h=1..4 coverage")

    if n_series is not None and out["series_id"].nunique() != n_series:
        raise ForecastInterfaceError(
            f"expected {n_series} series, got {out['series_id'].nunique()}"
        )

    if not np.isfinite(out["forecast_raw"]).all() or not np.isfinite(out["forecast_clip"]).all():
        raise ForecastInterfaceError("non-finite forecast values")
    if (out["forecast_clip"] < 0).any():
        raise ForecastInterfaceError("negative clipped forecasts")
    # Optimizer inputs use nonnegative clip
    if (out["forecast_clip"].isna()).any():
        raise ForecastInterfaceError("null clipped forecasts")

    for _, row in out.iterrows():
        expected_td = pd.Timestamp(row["forecast_origin"]) + pd.Timedelta(
            days=7 * int(row["horizon"])
        )
        if pd.Timestamp(row["target_date"]) != expected_td:
            raise ForecastInterfaceError(
                f"misaligned target_date for {row['series_id']} h={row['horizon']}: "
                f"{row['target_date'].date()} != {expected_td.date()}"
            )

    return out.sort_values(["series_id", "horizon"]).reset_index(drop=True)


def forecasts_to_demand_matrix(fcst: pd.DataFrame) -> pd.DataFrame:
    """Wide demand matrix: series_id × periods 0..3 from horizons 1..4."""
    fcst = validate_forecast_frame(fcst)
    rows = []
    for sid, g in fcst.groupby("series_id"):
        g = g.sort_values("horizon")
        demand = [float(g.loc[g["horizon"] == h, "forecast_clip"].iloc[0]) for h in PLAN_HORIZONS]
        r0 = g.iloc[0]
        rows.append(
            {
                "series_id": sid,
                "store_id": r0["store_id"],
                "item_id": r0["item_id"],
                "forecast_origin": r0["forecast_origin"],
                "d0": demand[0],
                "d1": demand[1],
                "d2": demand[2],
                "d3": demand[3],
                "demand": demand,
            }
        )
    return pd.DataFrame(rows)


def _trailing_mean_sales(
    history: pd.DataFrame,
    store_id: str,
    item_id: str,
    origin: pd.Timestamp,
    n_weeks: int,
) -> float:
    """Mean weekly sales over the last n_weeks with week_start_date <= origin."""
    origin = pd.Timestamp(origin)
    part = history[
        (history["store_id"].astype(str) == str(store_id))
        & (history["item_id"].astype(str) == str(item_id))
        & (pd.to_datetime(history["week_start_date"]) <= origin)
    ].sort_values("week_start_date")
    if part.empty:
        return 0.0
    tail = part.tail(n_weeks)
    return float(tail["weekly_sales"].mean())


def build_synthetic_operations(
    demand_df: pd.DataFrame,
    history: pd.DataFrame,
    *,
    rules: SyntheticParamRules = SyntheticParamRules(),
) -> Dict[str, Any]:
    """Build synthetic ops parameters from history available at/before origin only.

    Rules are predeclared in ``SyntheticParamRules`` and do not depend on realized
    future sales or optimization outcomes.
    """
    origin = pd.Timestamp(demand_df["forecast_origin"].iloc[0])
    series = demand_df.sort_values("series_id").reset_index(drop=True)
    skus: List[Dict[str, Any]] = []
    for i, row in series.iterrows():
        mean4 = _trailing_mean_sales(
            history, row["store_id"], row["item_id"], origin, rules.trailing_weeks
        )
        pack = int(rules.case_pack_cycle[i % len(rules.case_pack_cycle)])
        lt = int(rules.lead_time_cycle[i % len(rules.lead_time_cycle)])
        # Mild cost heterogeneity from trailing mean (available at origin), clipped
        c = float(rules.base_unit_cost + 0.05 * min(mean4, 20.0))
        h = float(rules.holding_frac_of_c * c)
        p = float(rules.shortage_mult_of_c * c)
        K = float(rules.fixed_cost_base + rules.fixed_cost_per_pack_unit * pack)
        init_inv = float(max(0.0, rules.init_inv_weeks * mean4))
        pipeline: Dict[int, float] = {}
        if lt >= 1:
            # Outstanding receipt arriving in period 0 (placed before horizon)
            pipeline[0] = float(max(0.0, rules.pipeline_weeks * mean4))
        if lt >= 2:
            pipeline[1] = float(max(0.0, 0.5 * rules.pipeline_weeks * mean4))

        skus.append(
            {
                "sku_id": row["series_id"],
                "store_id": row["store_id"],
                "item_id": row["item_id"],
                "demand": list(row["demand"]),
                "unit_cost": c,
                "holding_cost": h,
                "shortage_penalty": p,
                "fixed_order_cost": K,
                "case_pack_size": pack,
                "lead_time": lt,
                "initial_inventory": init_inv,
                "initial_pipeline": pipeline,
                "trailing_mean_4w": mean4,
                "synthetic": True,
            }
        )

    # Shared finite budgets every period
    nominal = sum(s["unit_cost"] * float(np.mean(s["demand"])) for s in skus)
    budgets = [float(frac * max(nominal, 1.0)) for frac in rules.budget_frac_of_nominal]
    assert len(budgets) == N_PERIODS
    assert all(b >= 0 and np.isfinite(b) for b in budgets)

    return {
        "rules": {
            "seed": rules.seed,
            "base_unit_cost": rules.base_unit_cost,
            "holding_frac_of_c": rules.holding_frac_of_c,
            "shortage_mult_of_c": rules.shortage_mult_of_c,
            "fixed_cost_base": rules.fixed_cost_base,
            "fixed_cost_per_pack_unit": rules.fixed_cost_per_pack_unit,
            "case_pack_cycle": list(rules.case_pack_cycle),
            "lead_time_cycle": list(rules.lead_time_cycle),
            "init_inv_weeks": rules.init_inv_weeks,
            "pipeline_weeks": rules.pipeline_weeks,
            "budget_frac_of_nominal": list(rules.budget_frac_of_nominal),
            "trailing_weeks": rules.trailing_weeks,
            "note": (
                "All operational parameters are synthetic assumptions. "
                "They may use sales history available at/before the forecast origin only."
            ),
        },
        "forecast_origin": str(origin.date()),
        "n_periods": N_PERIODS,
        "budget_per_period": budgets,
        "nominal_period_spend": nominal,
        "skus": skus,
        "timing": {
            "forecast_issued": "end of week t (forecast_origin)",
            "planning_periods": "weeks t+1..t+4 ↔ horizons h=1..4 ↔ dense indices 0..3",
            "initial_inventory": "available immediately before period-0 receipts and demand",
            "order_placement": "beginning of each planning period",
            "lt0_arrival": "before that period's demand",
            "positive_lt": "after the specified number of periods",
            "initial_pipeline": "orders placed before the planning horizon",
            "beyond_horizon_orders": "prohibited",
        },
    }


def ops_to_discrete_skus(ops: Mapping[str, Any]) -> List[DiscreteSKUSpec]:
    skus = []
    for s in ops["skus"]:
        skus.append(
            DiscreteSKUSpec(
                sku_id=s["sku_id"],
                demand=list(s["demand"]),
                unit_cost=float(s["unit_cost"]),
                holding_cost=float(s["holding_cost"]),
                shortage_penalty=float(s["shortage_penalty"]),
                case_pack_size=int(s["case_pack_size"]),
                fixed_order_cost=float(s["fixed_order_cost"]),
                lead_time=int(s["lead_time"]),
                initial_inventory=float(s["initial_inventory"]),
                initial_pipeline={int(k): float(v) for k, v in dict(s["initial_pipeline"]).items()},
            )
        )
    return skus


def ops_to_lp_skus(ops: Mapping[str, Any]) -> List[SKUSpec]:
    return [s.to_lp_sku() for s in ops_to_discrete_skus(ops)]


def horizon_to_period(horizon: int) -> int:
    """Map forecast horizon h∈{1,2,3,4} to dense optimizer period 0..3."""
    if horizon not in PLAN_HORIZONS:
        raise ForecastInterfaceError(f"horizon {horizon} not in {PLAN_HORIZONS}")
    return int(horizon) - 1
