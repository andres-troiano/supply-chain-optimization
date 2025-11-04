from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from pytorch_forecasting.models import DeepAR
from pytorch_forecasting.metrics import RMSE, SMAPE

from src.models.train_deepar import load_config as load_deepar_cfg, make_datasets


logger = logging.getLogger(__name__)


def resolve_deepar_checkpoint(reports_dir: Path, models_dir: Path) -> Path | None:
    md = reports_dir / "metrics_deepar.json"
    if md.exists():
        try:
            m = json.loads(md.read_text())
            ckpt = m.get("checkpoint")
            if ckpt and Path(ckpt).exists():
                return Path(ckpt)
        except Exception:
            pass
    # fallback: any saved ckpt under models_dir/run_label
    cands = sorted(models_dir.glob("**/deepar_model-*.ckpt"))
    return cands[-1] if cands else None


def load_model_and_data(config_path: str, device: str) -> Tuple[DeepAR, Dict, pd.DataFrame, object]:
    cfg = load_deepar_cfg(config_path)
    df = pd.read_parquet(cfg["data"]["parquet"])  # for dataset
    df[cfg["data"]["date_col"]] = pd.to_datetime(df[cfg["data"]["date_col"]])

    training, train_loader, val_loader = make_datasets(cfg, df)

    reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports"))
    models_dir = Path(cfg.get("runtime", {}).get("models_dir", "models"))
    ckpt_path = resolve_deepar_checkpoint(reports_dir, models_dir)

    map_loc = "cuda" if (device == "auto" and torch.cuda.is_available()) else "cpu"

    try:
        model = DeepAR.load_from_checkpoint(ckpt_path, map_location=map_loc) if ckpt_path else DeepAR.from_dataset(training)
    except Exception:
        # Fallback: instantiate and load state_dict if .pt is available
        model = DeepAR.from_dataset(training)
        pt_path = models_dir / "deepar_model.pt"
        if pt_path.exists():
            state = torch.load(pt_path, map_location=map_loc)
            model.load_state_dict(state, strict=False)

    model.to(map_loc)
    model.eval()
    return model, cfg, df, val_loader


def plot_forecast(model: DeepAR, cfg: Dict, val_loader, out_path: Path) -> None:
    ret = model.predict(val_loader, mode="raw", return_x=True, trainer_kwargs={"limit_predict_batches": 1, 'logger': False, 'enable_progress_bar': False})
    raw, x = (ret[0], ret[1]) if isinstance(ret, (tuple, list)) else (ret, next(iter(val_loader)))
    fig = model.plot_prediction(x, raw, idx=0, add_loss_to_title=True)
    if len(fig.axes) > 1 and not fig.axes[1].get_lines():
        try:
            fig.delaxes(fig.axes[1])
        except Exception:
            fig.axes[1].remove()
    fig.set_size_inches(10, 4)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def evaluate_metrics(model: DeepAR, val_loader, out_path: Path) -> Dict:
    try:
        # Mean prediction
        preds_mean, x = model.predict(val_loader, return_x=True, trainer_kwargs={"limit_predict_batches": 1, 'logger': False, 'enable_progress_bar': False})
        y = x.get("decoder_target", None)
        if y is None:
            return {}
        pv = preds_mean.detach().cpu().numpy().reshape(-1)
        yv = y.detach().cpu().numpy().reshape(-1)
        rmse_v = float(RMSE()(torch.tensor(pv), torch.tensor(yv)).item())
        smape_v = float(SMAPE()(torch.tensor(pv), torch.tensor(yv)).item())
        # Sample-based P90
        samples = model.predict(val_loader, mode="samples", n_samples=200, trainer_kwargs={"limit_predict_batches": 1, 'logger': False, 'enable_progress_bar': False})
        p90 = np.percentile(samples.detach().cpu().numpy(), 90, axis=0).reshape(-1)
        alpha = 0.9
        err = yv - p90
        pinball_p90 = float(np.mean(np.maximum(alpha * err, (alpha - 1) * err)))
        metrics = {"rmse_valid": rmse_v, "smape_valid": smape_v, "pinball_p90_valid": pinball_p90}
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics
    except Exception as e:
        logger.warning("Metric evaluation failed: %s", e)
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DeepAR model and generate chart")
    parser.add_argument("--config", default="config/deepar_config.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu"])
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    model, cfg, df, val_loader = load_model_and_data(args.config, args.device)
    reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports")); reports_dir.mkdir(parents=True, exist_ok=True)

    # Optional run label from training metrics file
    run_label = None
    md = reports_dir / "metrics_deepar.json"
    if md.exists():
        try:
            run_label = json.loads(md.read_text()).get("run_label")
        except Exception:
            pass

    fig_path = reports_dir / (f"forecast_deepar_{run_label}.png" if run_label else "forecast_deepar.png")
    plot_forecast(model, cfg, val_loader, fig_path)

    metrics_path = reports_dir / (f"metrics_deepar_{run_label}.json" if run_label else "metrics_deepar.json")
    _ = evaluate_metrics(model, val_loader, metrics_path)
    logger.info("Saved DeepAR forecast and metrics to %s", str(reports_dir))


if __name__ == "__main__":
    main()
