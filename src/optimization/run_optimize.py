from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import yaml

from .newsvendor import newsvendor_main
from .lp_multi_period import lp_optimize
from .reporting import compute_kpis, plot_cost_vs_service


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory optimization CLI")
    parser.add_argument("--mode", required=True, choices=["newsvendor", "lp"])  # SP omitted for now
    parser.add_argument("--config", default="config/optimization_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.mode == "newsvendor":
        summary = newsvendor_main(cfg)
    elif args.mode == "lp":
        summary = lp_optimize(cfg)
        # KPIs & simple plot
        reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports"))
        kpi_csv = reports_dir / "optimization_kpis.csv"
        compute_kpis(summary["decisions_csv"], str(kpi_csv))
        plot_cost_vs_service(str(reports_dir / "optimization_summary.json"), str(kpi_csv), str(reports_dir / "cost_vs_service.png"))
    else:
        raise NotImplementedError(args.mode)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
