from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def compute_newsvendor_quantile(dfq: pd.DataFrame, cu: float, co: float) -> pd.DataFrame:
    # target quantile
    tau = cu / (cu + co)
    # interpolate between p50 and p90 if tau in [0.5, 0.9]; clamp otherwise
    def interp(p50, p90):
        if np.isnan(p50):
            return np.nan
        if np.isnan(p90):
            return p50
        if tau <= 0.5:
            return p50
        if tau >= 0.9:
            return p90
        # linear interpolation
        w = (tau - 0.5) / (0.4)
        return p50 + w * (p90 - p50)

    df = dfq.copy()
    df["q_star"] = [interp(p50, p90) for p50, p90 in zip(df["p50"], df["p90"])]
    return df


def newsvendor_main(cfg: Dict) -> Dict:
    from .data_interface import load_or_build_quantiles, load_economics_defaults

    econ = load_economics_defaults(cfg)
    dfq = load_or_build_quantiles(cfg)
    out = compute_newsvendor_quantile(dfq, cu=econ["p"], co=econ["h"]).rename(columns={"q_star": "order_up_to"})

    reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_file = reports_dir / "newsvendor_decisions.csv"
    out.to_csv(out_file, index=False)

    summary = {
        "mode": "newsvendor",
        "rows": int(out.shape[0]),
        "cu": econ["p"],
        "co": econ["h"],
        "target_tau": econ["p"] / (econ["p"] + econ["h"]),
        "decisions_csv": str(out_file),
    }
    (reports_dir / "optimization_summary.json").write_text(pd.Series(summary).to_json(indent=2))
    return summary
