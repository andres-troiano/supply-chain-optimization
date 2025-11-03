from __future__ import annotations

import argparse
import glob
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss

# Reuse helpers to build datasets/load config
from src.models.train_tft import load_config, make_datasets


logger = logging.getLogger(__name__)


def resolve_checkpoint(reports_dir: Path, models_dir: Path) -> Path:
    metrics_path = reports_dir / "metrics_deep.json"
    if metrics_path.exists():
        try:
            m = json.loads(metrics_path.read_text())
            ckpt = m.get("checkpoint")
            if ckpt and Path(ckpt).exists():
                return Path(ckpt)
        except Exception:
            pass
    # fallback to latest tft_model*.ckpt
    ckpts = sorted(models_dir.glob("tft_model*.ckpt"))
    if not ckpts:
        raise FileNotFoundError("No checkpoint found. Train the model first.")
    return ckpts[-1]


def pick_logger_metrics_csv(reports_dir: Path) -> Path | None:
    # Prefer exact logger_dir from metrics_deep.json if present
    md = reports_dir / "metrics_deep.json"
    if md.exists():
        try:
            m = json.loads(md.read_text())
            p = m.get("training", {}).get("logger_dir")
            if p:
                cand = Path(p) / "metrics.csv"
                if cand.exists():
                    return cand
        except Exception:
            pass
    # Fallback: accept any subfolder name under reports/tft/*/metrics.csv
    candidates = sorted((reports_dir / "tft").glob("*/metrics.csv"))
    return candidates[-1] if candidates else None


def load_model_and_data(config_path: str, device: str) -> Tuple[TemporalFusionTransformer, Dict, pd.DataFrame, object]:
    cfg = load_config(config_path)
    df = pd.read_parquet(cfg["data"]["parquet"])  # for mapping dates and dataset

    # Build datasets/loaders consistent with training
    training, train_loader, val_loader = make_datasets(cfg, df)

    # Resolve paths
    reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports"))
    models_dir = Path(cfg.get("runtime", {}).get("models_dir", "models"))
    ckpt_path = resolve_checkpoint(reports_dir, models_dir)

    # Device
    map_loc = "cuda" if (device == "auto" and torch.cuda.is_available()) else "cpu"

    # Prefer Lightning loader; if it fails on CPU-only env, fallback to state_dict restore
    try:
        model = TemporalFusionTransformer.load_from_checkpoint(ckpt_path, map_location=map_loc)
    except Exception:
        # Fallback: instantiate from dataset and load weights with matching quantiles
        full = torch.load(ckpt_path, map_location=map_loc)
        state = full["state_dict"]
        # infer number of quantiles from output layer
        num_q = None
        for k in ("output_layer.weight", "quantile_output_layer.weight", "output_output_layer.weight"):
            if k in state:
                num_q = int(state[k].shape[0])
                break
        if num_q is None:
            num_q = len(cfg.get("model", {}).get("loss_quantiles", [0.1, 0.5, 0.9]))
        quantiles = np.linspace(0.1, 0.9, num_q).tolist()
        loss = QuantileLoss(quantiles=quantiles)

        model = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=cfg["model"].get("learning_rate", 1e-3),
            hidden_size=cfg["model"].get("hidden_size", 64),
            attention_head_size=cfg["model"].get("attention_head_size", 4),
            dropout=cfg["model"].get("dropout", 0.1),
            loss=loss,
            log_interval=10,
            reduce_on_plateau_patience=4,
        )
        model.load_state_dict(state, strict=True)

    model.to(map_loc)
    model.eval()
    return model, cfg, df, val_loader


def plot_pf_prediction(model: TemporalFusionTransformer, cfg: Dict, val_loader, out_path: Path) -> None:
    # Raw predictions and batch
    ret = model.predict(val_loader, mode="raw", return_x=True, trainer_kwargs={"limit_predict_batches": 1, 'logger': False, 'enable_progress_bar': False})
    raw, x = (ret[0], ret[1]) if isinstance(ret, (tuple, list)) else (ret, next(iter(val_loader)))

    fig = model.plot_prediction(x, raw, idx=0, add_loss_to_title=True)
    # Drop any secondary axes if present and undesired
    if len(fig.axes) > 1:
        ax_right = fig.axes[1]
        if not ax_right.get_lines():
            try:
                fig.delaxes(ax_right)
            except Exception:
                ax_right.remove()
    fig.axes[0].set_xlabel("Relative time (history→forecast)")
    fig.axes[0].set_ylabel(cfg["data"]["target_col"])
    fig.set_size_inches(10, 4)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_dates_forecast(model: TemporalFusionTransformer, cfg: Dict, df: pd.DataFrame, val_loader, out_path: Path) -> None:
    # Build time_idx -> date map
    if cfg["data"].get("time_index") == "wm_yr_wk":
        time_to_date = (
            df[["wm_yr_wk", "week_start_date"]]
            .drop_duplicates()
            .set_index("wm_yr_wk")["week_start_date"]
        )
    else:
        ordered = np.sort(df[cfg["data"]["date_col"]].unique())
        inv = pd.Series({i: d for i, d in enumerate(ordered)})
        time_to_date = inv

    # Predict single batch
    ret = model.predict(val_loader, mode="raw", return_x=True, trainer_kwargs={"limit_predict_batches": 1, 'logger': False, 'enable_progress_bar': False})
    raw, x = (ret[0], ret[1]) if isinstance(ret, (tuple, list)) else (ret, next(iter(val_loader)))

    # Choose first sample, P50
    i = 0
    pred = raw["prediction"][i]
    if pred.ndim == 2:  # [H, n_quantiles]
        pred = pred[:, 1].detach().cpu().numpy()
    else:
        pred = pred.detach().cpu().numpy()

    # Absolute decoder indices
    if "decoder_time_idx" in x:
        dec_idx = x["decoder_time_idx"][i].detach().cpu().numpy()
        if dec_idx.min() < 0 and "encoder_time_idx" in x:
            enc_idx = x["encoder_time_idx"][i].detach().cpu().numpy()
            start = int(enc_idx[-1]) + 1
            abs_idx = np.arange(start, start + len(dec_idx))
        else:
            abs_idx = dec_idx.astype(int)
    else:
        enc_idx = x["encoder_time_idx"][i].detach().cpu().numpy()
        start = int(enc_idx[-1]) + 1
        abs_idx = np.arange(start, start + pred.shape[0])

    dates = pd.to_datetime(pd.Series(abs_idx).map(time_to_date).values)

    # Optional actuals
    true = x.get("decoder_target", None)
    true = true[i].detach().cpu().numpy() if true is not None else None

    plt.figure(figsize=(10, 4))
    plt.plot(dates, pred, label="pred P50")
    if true is not None:
        plt.plot(dates, true, label="actual")
    plt.xlabel("Week"); plt.ylabel(cfg["data"]["target_col"]); plt.legend(); plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_loss_curves(reports_dir: Path, out_path: Path) -> None:
    csv_path = pick_logger_metrics_csv(reports_dir)
    if not csv_path or not csv_path.exists():
        logger.warning("No metrics CSV found at %s", str(csv_path))
        return
    df = pd.read_csv(csv_path)

    # Train: prefer epoch-level; else last step per epoch
    tr = pd.DataFrame(columns=["epoch", "train"])
    if "train_loss_epoch" in df and df["train_loss_epoch"].notna().any():
        tr = df[df["train_loss_epoch"].notna()][["epoch", "train_loss_epoch"]].rename(columns={"train_loss_epoch": "train"})
    elif "train_loss_step" in df and df["train_loss_step"].notna().any():
        tr = df[df["train_loss_step"].notna()].groupby("epoch", as_index=False)["train_loss_step"].last().rename(columns={"train_loss_step": "train"})

    # Val if present
    va = pd.DataFrame(columns=["epoch", "val"])
    if "val_loss" in df and df["val_loss"].notna().any():
        va = df[df["val_loss"].notna()][["epoch", "val_loss"]].rename(columns={"val_loss": "val"})

    plt.figure(figsize=(8, 4))
    if not tr.empty:
        plt.plot(tr["epoch"], tr["train"], label="train_loss")
    if not va.empty:
        plt.plot(va["epoch"], va["val"], label="val_loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("Train/Val Loss"); plt.legend(); plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_residuals_hist(model: TemporalFusionTransformer, val_loader, out_path: Path) -> None:
    try:
        ret = model.predict(val_loader, mode="raw", return_x=True, trainer_kwargs={"limit_predict_batches": 1, 'logger': False, 'enable_progress_bar': False})
        raw, x = (ret[0], ret[1]) if isinstance(ret, (tuple, list)) else (ret, next(iter(val_loader)))
        pred = raw["prediction"]
        if "decoder_target" not in x:
            logger.info("decoder_target not available; skipping residuals hist")
            return
        y = x["decoder_target"].detach().cpu().numpy().reshape(-1)
        p = pred.detach().cpu().numpy()
        if p.ndim == 3:  # [B, H, Q]
            p = p[:, :, 1]  # P50
        p = p.reshape(-1)
        resid = y - p
        plt.figure(figsize=(6, 4))
        plt.hist(resid, bins=50)
        plt.title("Residuals (validation)"); plt.xlabel("y - ŷ"); plt.ylabel("count"); plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
    except Exception as e:
        logger.warning("Residuals plot failed: %s", e)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TFT model and generate charts")
    parser.add_argument("--config", default="config/deep_model_config.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu"])
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    model, cfg, df, val_loader = load_model_and_data(args.config, args.device)
    reports_dir = Path(cfg.get("runtime", {}).get("logs_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Use run_label for consistent artifact names when available
    run_label = None
    metrics_path = reports_dir / "metrics_deep.json"
    if metrics_path.exists():
        try:
            m = json.loads(metrics_path.read_text())
            run_label = m.get("run_label")
        except Exception:
            pass

    pf_path = reports_dir / (f"forecast_deep_pf_{run_label}.png" if run_label else "forecast_deep_pf.png")
    dates_path = reports_dir / (f"forecast_deep_dates_{run_label}.png" if run_label else "forecast_deep_dates.png")
    losses_path = reports_dir / (f"loss_curves_{run_label}.png" if run_label else "loss_curves.png")
    resid_path = reports_dir / (f"residuals_hist_{run_label}.png" if run_label else "residuals_hist.png")

    plot_pf_prediction(model, cfg, val_loader, pf_path)
    plot_dates_forecast(model, cfg, df, val_loader, dates_path)
    plot_loss_curves(reports_dir, losses_path)
    plot_residuals_hist(model, val_loader, resid_path)
    logger.info("Saved charts to %s", str(reports_dir))


if __name__ == "__main__":
    main()
