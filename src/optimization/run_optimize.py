from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import yaml

from .newsvendor import newsvendor_main
from .lp_multi_period import UnsupportedServiceConfigError, lp_optimize
from .reporting import compute_kpis, plot_cost_vs_service


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory optimization CLI")
    parser.add_argument("--mode", required=True, choices=["newsvendor", "lp"])  # SP omitted for now
    parser.add_argument("--config", default="config/optimization_config.yaml")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override runtime.logs_dir. For M2 use reports/m2_inventory_correctness "
        "to avoid overwriting historical reports/ artifacts.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg.setdefault("runtime", {})
        cfg["runtime"]["logs_dir"] = args.output_dir
    elif args.mode == "lp":
        # Default LP writes away from legacy reports/ to protect historical artifacts
        runtime = cfg.setdefault("runtime", {})
        if runtime.get("logs_dir") in (None, "reports"):
            runtime["logs_dir"] = "reports/m2_inventory_correctness"

    if args.mode == "newsvendor":
        summary = newsvendor_main(cfg)
    elif args.mode == "lp":
        try:
            summary = lp_optimize(cfg)
        except UnsupportedServiceConfigError as exc:
            reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports/m2_inventory_correctness"))
            reports_dir.mkdir(parents=True, exist_ok=True)
            summary = {
                "mode": "lp",
                "status": "ConfigRejected",
                "success": False,
                "objective_cost": None,
                "error": str(exc),
            }
            (reports_dir / "optimization_summary.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps(summary, indent=2))
            raise SystemExit(2) from exc

        reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports/m2_inventory_correctness"))
        if summary.get("success"):
            kpi_csv = reports_dir / "optimization_kpis.csv"
            compute_kpis(summary["decisions_csv"], str(kpi_csv))
            plot_cost_vs_service(
                str(reports_dir / "optimization_summary.json"),
                str(kpi_csv),
                str(reports_dir / "cost_vs_service.png"),
            )
        else:
            # Do not produce KPI/decision plots for unsuccessful solves
            for stale in ("optimization_kpis.csv", "cost_vs_service.png", "lp_decisions.csv"):
                p = reports_dir / stale
                if p.exists() and stale != "lp_decisions.csv":
                    # lp_decisions already removed by write_failure_outputs
                    p.unlink()
    else:
        raise NotImplementedError(args.mode)

    print(json.dumps(summary, indent=2))
    if args.mode == "lp" and not summary.get("success", False):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
