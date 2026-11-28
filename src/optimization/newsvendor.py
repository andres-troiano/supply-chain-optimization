"""Single-period newsvendor order-up-to helper.

Classical critical fractile:
    tau = underage_cost / (underage_cost + overage_cost)

In this module, raw config parameters are mapped as:
    underage_cost (cu) := shortage_penalty_per_unit  (p)
    overage_cost  (co) := holding_cost_per_unit       (h)

Purchase cost c is NOT folded into cu/co. That is appropriate only when the
newsvendor decision is framed as an inventory overage/underage tradeoff on an
already-owned or separately-costed unit. If purchase cost is paid up front and
salvage/holding differ, effective overage/underage costs generally depend on c
and must be derived explicitly — that mapping is out of scope for M2.

Quantile interpolation limitation:
    Only p50 and p90 forecasts are available. For tau in (0.5, 0.9) the order
    quantity is linearly interpolated between those two points. For tau <= 0.5
    or tau >= 0.9 the result is clamped to p50 or p90 respectively. When the
    economically optimal quantile lies outside [0.5, 0.9], clamping is biased
    and should not be treated as the true critical-fractile optimum.

M2 does not run a newsvendor backtest or feed M1/M1.1 forecasts into this
policy. Broader policy evaluation is deferred to optional M3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def compute_newsvendor_quantile(dfq: pd.DataFrame, cu: float, co: float) -> pd.DataFrame:
    """Map critical fractile tau=cu/(cu+co) onto available p50/p90 forecasts."""
    if cu < 0 or co < 0:
        raise ValueError("underage and overage costs must be nonnegative")
    if cu + co <= 0:
        raise ValueError("underage_cost + overage_cost must be positive")

    tau = cu / (cu + co)

    def interp(p50, p90):
        if np.isnan(p50):
            return np.nan
        if np.isnan(p90):
            return p50
        if tau <= 0.5:
            return p50
        if tau >= 0.9:
            return p90
        w = (tau - 0.5) / 0.4
        return p50 + w * (p90 - p50)

    df = dfq.copy()
    df["q_star"] = [interp(p50, p90) for p50, p90 in zip(df["p50"], df["p90"])]
    df["target_tau"] = tau
    return df


def newsvendor_main(cfg: Dict) -> Dict:
    from .data_interface import load_or_build_quantiles, load_economics_defaults

    econ = load_economics_defaults(cfg)
    dfq = load_or_build_quantiles(cfg)
    # cu=p (shortage), co=h (holding); purchase cost c excluded from fractile
    out = compute_newsvendor_quantile(dfq, cu=econ["p"], co=econ["h"]).rename(
        columns={"q_star": "order_up_to"}
    )

    reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_file = reports_dir / "newsvendor_decisions.csv"
    out.to_csv(out_file, index=False)

    tau = econ["p"] / (econ["p"] + econ["h"])
    summary = {
        "mode": "newsvendor",
        "rows": int(out.shape[0]),
        "cu": econ["p"],
        "co": econ["h"],
        "unit_cost_excluded_from_fractile": econ["c"],
        "target_tau": tau,
        "interpolation_note": (
            "Order-up-to interpolated between p50 and p90 for tau in (0.5, 0.9); "
            "clamped outside that range. Not a full-distribution critical fractile."
        ),
        "decisions_csv": str(out_file),
    }
    (reports_dir / "optimization_summary.json").write_text(pd.Series(summary).to_json(indent=2))
    return summary
