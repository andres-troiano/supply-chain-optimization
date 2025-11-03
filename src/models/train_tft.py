from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

import matplotlib.pyplot as plt
import yaml
import logging

logger = logging.getLogger(__name__)

# Hint for Tensor Cores (A100, etc.): speed up float32 matmul
try:
    import torch
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    logger.info("Loaded deep model config: %s", path)
    return cfg


def build_time_index(df: pd.DataFrame, date_col: str, time_index_col: str) -> pd.DataFrame:
    if time_index_col in df.columns and np.issubdtype(df[time_index_col].dtype, np.integer):
        # Use provided integer weekly index
        df = df.copy()
        df["time_idx"] = df[time_index_col].astype(int)
    else:
        # Map unique dates to a continuous index
        ordered_dates = np.sort(df[date_col].unique())
        mapping = {d: i for i, d in enumerate(ordered_dates)}
        df = df.copy()
        df["time_idx"] = df[date_col].map(mapping).astype(int)
    logger.info("Built time index column 'time_idx' (min=%s, max=%s)", int(df["time_idx"].min()), int(df["time_idx"].max()))
    return df


def time_cutoffs(df: pd.DataFrame, date_col: str, train_end: str, val_weeks: int, test_weeks: int):
    train_end_dt = pd.to_datetime(train_end)
    val_end_dt = train_end_dt + pd.to_timedelta(val_weeks * 7, unit="D")
    test_end_dt = val_end_dt + pd.to_timedelta(test_weeks * 7, unit="D")
    return train_end_dt, val_end_dt, test_end_dt


def make_datasets(cfg: Dict, df: pd.DataFrame):
    data_cfg = cfg["data"]
    split_cfg = cfg["split"]
    ds_cfg = cfg["dataset"]

    df = build_time_index(df, data_cfg["date_col"], data_cfg.get("time_index", ""))

    # Optional subsetting to reduce memory
    subset_cfg = cfg.get("subset", {})
    if subset_cfg.get("enabled", False):
        # Keep only last N weeks if specified
        last_weeks = int(subset_cfg.get("last_weeks", 0) or 0)
        if last_weeks > 0:
            max_idx = int(df["time_idx"].max())
            df = df[df["time_idx"] >= max_idx - last_weeks + 1]
            logger.info("Subset applied: last_weeks=%d → rows=%d", last_weeks, df.shape[0])
        # Keep top-K series by volume if specified
        max_series = int(subset_cfg.get("max_series", 0) or 0)
        if max_series > 0:
            grp = df.groupby(data_cfg["id_cols_encoded"], as_index=False)[data_cfg["target_col"]].sum()
            top = grp.sort_values(data_cfg["target_col"], ascending=False).head(max_series)
            key = tuple(data_cfg["id_cols_encoded"]) if len(data_cfg["id_cols_encoded"]) > 1 else data_cfg["id_cols_encoded"][0]
            df = df.merge(top[data_cfg["id_cols_encoded"]], on=data_cfg["id_cols_encoded"], how="inner")
            logger.info("Subset applied: max_series=%d → series=%d, rows=%d", max_series, top.shape[0], df.shape[0])

    # Ensure series have enough length for encoder + prediction windows
    min_required_len = int(ds_cfg["encoder_length"]) + int(ds_cfg["prediction_length"]) + 1
    sizes = df.groupby(data_cfg["id_cols_encoded"]).size()
    keep_idx = sizes[sizes >= min_required_len].index
    before = df.shape[0]
    if len(data_cfg["id_cols_encoded"]) == 1:
        df = df[df[data_cfg["id_cols_encoded"][0]].isin(keep_idx)]
    else:
        df = df.set_index(data_cfg["id_cols_encoded"]).loc[keep_idx].reset_index()
    logger.info("Filtered short series: kept=%d, rows %d→%d (min_required_len=%d)", len(keep_idx), before, df.shape[0], min_required_len)

    # Splits by date (initial)
    train_end_dt, val_end_dt, test_end_dt = time_cutoffs(df, data_cfg["date_col"], split_cfg["train_end"], split_cfg["val_weeks"], split_cfg["test_weeks"])
    train_mask = df[data_cfg["date_col"]] <= train_end_dt
    valid_mask = (df[data_cfg["date_col"]] > train_end_dt) & (df[data_cfg["date_col"]] <= val_end_dt)

    # If subsetting removed early history, the static cutoff may yield empty splits.
    if (train_mask.sum() == 0) or (valid_mask.sum() == 0):
        from datetime import timedelta
        max_date = df[data_cfg["date_col"]].max()
        val_end_dt = max_date - timedelta(days=int(split_cfg["test_weeks"]) * 7)
        train_end_dt = val_end_dt - timedelta(days=int(split_cfg["val_weeks"]) * 7)
        train_mask = df[data_cfg["date_col"]] <= train_end_dt
        valid_mask = (df[data_cfg["date_col"]] > train_end_dt) & (df[data_cfg["date_col"]] <= val_end_dt)
        logger.info(
            "Adjusted cutoffs due to subset: train_end=%s, val_end=%s (train_rows=%d, valid_rows=%d)",
            train_end_dt.date(), val_end_dt.date(), int(train_mask.sum()), int(valid_mask.sum())
        )

    # Columns existence guards
    def keep_existing(cols: List[str]) -> List[str]:
        return [c for c in cols if c in df.columns]

    time_varying_known_reals = keep_existing(ds_cfg.get("time_varying_known_reals", []))
    time_varying_known_categoricals = keep_existing(ds_cfg.get("time_varying_known_categoricals", []))
    time_varying_unknown_reals = keep_existing(ds_cfg.get("time_varying_unknown_reals", []))
    static_categoricals = keep_existing(ds_cfg.get("static_categoricals", []))
    logger.info(
        "Feature sets → known_reals=%d, known_cats=%d, unknown_reals=%d, static_cats=%d",
        len(time_varying_known_reals), len(time_varying_known_categoricals), len(time_varying_unknown_reals), len(static_categoricals)
    )

    # Ensure float dtype for all real-valued features and target (required by GroupNormalizer/torch)
    real_cols = [c for c in (time_varying_known_reals + time_varying_unknown_reals + [data_cfg["target_col"]]) if c in df.columns and c != "time_idx"]
    for c in real_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("float32")
    # Replace inf with NaN then impute (per-column to avoid shape/key mismatch)
    for c in real_cols:
        if c in df.columns:
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    # Impute missing reals (e.g., leading lags) and add missingness indicators
    real_impute_cols = [c for c in (time_varying_known_reals + time_varying_unknown_reals) if c in df.columns and c not in (data_cfg["target_col"], "time_idx")]
    for c in real_impute_cols:
        na_mask = df[c].isna()
        if na_mask.any():
            ind_col = f"{c}_isna"
            df[ind_col] = na_mask.astype("float32")
            # groupwise forward fill, then zeros for remaining heads
            df[c] = (
                df.groupby(data_cfg["id_cols_encoded"], observed=True)[c]
                  .transform(lambda s: s.ffill())
                  .fillna(0.0)
                  .astype("float32")
            )
            if ind_col not in time_varying_known_reals:
                time_varying_known_reals.append(ind_col)
    # Workaround for NumPy 2.0 / torch.as_tensor issue on scalar float32: cast target to float64
    df[data_cfg["target_col"]] = df[data_cfg["target_col"]].astype("float64")

    # Ensure categorical/string dtypes for categorical features and group ids
    cat_cols_to_str = list(set(static_categoricals + time_varying_known_categoricals + data_cfg["id_cols_encoded"]))
    for c in cat_cols_to_str:
        if c in df.columns:
            # Ensure string categories (not numeric) then category-encode to reduce memory
            df[c] = df[c].astype(str).astype("category")
    if cat_cols_to_str:
        logger.info(
            "Ensured string-categorical dtype for: %s | dtypes=%s",
            cat_cols_to_str,
            {c: str(df[c].dtype) for c in cat_cols_to_str if c in df.columns}
        )

    # Training dataset
    logger.info("Building TimeSeriesDataSet...")
    # Materialize split frames with a defined index
    train_df = df.loc[train_mask].reset_index(drop=True).copy()
    valid_df = df.loc[valid_mask].reset_index(drop=True).copy()
    logger.info("Split sizes → train_rows=%d, valid_rows=%d", len(train_df), len(valid_df))

    training = TimeSeriesDataSet(
        train_df.copy(),
        time_idx="time_idx",
        target=data_cfg["target_col"],
        group_ids=data_cfg["id_cols_encoded"],
        max_encoder_length=ds_cfg["encoder_length"],
        max_prediction_length=ds_cfg["prediction_length"],
        min_encoder_length=max(4, int(ds_cfg["encoder_length"]) // 2),
        min_prediction_length=int(ds_cfg["prediction_length"]),
        time_varying_known_reals=time_varying_known_reals + ["time_idx"],
        time_varying_known_categoricals=time_varying_known_categoricals,
        time_varying_unknown_reals=[data_cfg["target_col"]] + time_varying_unknown_reals,
        static_categoricals=static_categoricals,
        target_normalizer=GroupNormalizer(groups=data_cfg["id_cols_encoded"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    logger.info(
        "Dataset built: encoder_len=%d, pred_len=%d, train_rows=%d, valid_rows=%d, num_series=%d",
        ds_cfg["encoder_length"], ds_cfg["prediction_length"], int(train_mask.sum()), int(valid_mask.sum()),
        int(df[data_cfg["id_cols_encoded"]].drop_duplicates().shape[0])
    )

    # Validation: use global window that guarantees encoder history exists; evaluate (predict=False)
    enc_len = int(ds_cfg["encoder_length"])
    train_end_idx = int(train_df["time_idx"].max())
    min_idx = train_end_idx - enc_len + 1
    val_window_df = df[df["time_idx"] >= min_idx].copy()
    validation = TimeSeriesDataSet.from_dataset(
        training,
        val_window_df,
        predict=False,
        stop_randomization=True,
        min_encoder_length=max(4, enc_len // 2),
    )

    train_loader = training.to_dataloader(train=True, batch_size=cfg["trainer"]["batch_size"], num_workers=cfg["trainer"].get("num_workers", 0), persistent_workers=True, pin_memory=True,)
    val_loader = validation.to_dataloader(train=False, batch_size=cfg["trainer"]["batch_size"], num_workers=cfg["trainer"].get("num_workers", 0), persistent_workers=True, pin_memory=True,)
    try:
        logger.info("Dataloaders: train_batches=%d, val_batches=%d", len(train_loader), len(val_loader))
    except Exception:
        pass
    return training, train_loader, val_loader


def train_tft(cfg_path: str) -> Dict:
    cfg = load_config(cfg_path)
    start_ts = time.time()
    data_cfg = cfg["data"]
    runtime = cfg.get("runtime", {})
    models_dir = Path(runtime.get("models_dir", "models")); models_dir.mkdir(exist_ok=True)
    reports_dir = Path(runtime.get("logs_dir", "reports")); reports_dir.mkdir(exist_ok=True)

    df = pd.read_parquet(data_cfg["parquet"]).copy()
    # Ensure datetime for date_col
    df[data_cfg["date_col"]] = pd.to_datetime(df[data_cfg["date_col"]])
    logger.info("Loaded parquet %s → rows=%d, cols=%d", data_cfg["parquet"], df.shape[0], df.shape[1])

    training, train_loader, val_loader = make_datasets(cfg, df)

    # Loss with quantiles
    q = cfg["model"].get("loss_quantiles", [0.1, 0.5, 0.9])
    loss = QuantileLoss(quantiles=q)

    lr = float(cfg["model"]["learning_rate"]) if not isinstance(cfg["model"]["learning_rate"], (int, float)) else cfg["model"]["learning_rate"]
    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=lr,
        hidden_size=cfg["model"]["hidden_size"],
        attention_head_size=cfg["model"]["attention_head_size"],
        dropout=cfg["model"]["dropout"],
        loss=loss,
        log_interval=10,
        reduce_on_plateau_patience=4,
    )
    logger.info("Initialized TFT: hidden_size=%d, heads=%d, dropout=%.2f, lr=%.6f, quantiles=%s",
                cfg["model"]["hidden_size"], cfg["model"]["attention_head_size"], cfg["model"]["dropout"], float(lr), q)

    # Use a CSV logger with explicit version (timestamp + short UUID)
    from datetime import datetime
    import uuid as _uuid
    run_version = f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{_uuid.uuid4().hex[:6]}"
    csv_logger = CSVLogger(save_dir=str(reports_dir), name="tft", version=run_version)
    # Stable run label (e.g., version_0)
    try:
        run_label = Path(csv_logger.experiment.log_dir).name
    except Exception:
        run_label = None
    ckpt_dir = models_dir / run_label if run_label else models_dir
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, mode="min"),
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="tft_model-{epoch:02d}-{val_loss:.2f}",
            save_top_k=-1,             # keep all epochs
            save_last=True,            # also write last.ckpt
            every_n_epochs=1,
            monitor="val_loss",
            mode="min",
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    trainer = pl.Trainer(
        max_epochs=cfg["trainer"]["max_epochs"],
        gradient_clip_val=cfg["trainer"]["gradient_clip_val"],
        accelerator="auto",
        devices=1,
        callbacks=callbacks,
        logger=csv_logger,
        enable_progress_bar=True,
        precision=cfg["trainer"].get("precision", 32),
    )
    logger.info("Starting training: epochs=%d, batch_size=%d", cfg["trainer"]["max_epochs"], cfg["trainer"]["batch_size"])
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)
    logger.info("Training finished")

    # Best checkpoint path and export metrics
    ckpt = callbacks[1].best_model_path
    end_ts = time.time()

    # Dataset/info introspection
    ds_info = {}
    try:
        ds_df = getattr(training, "data", None)
        group_cols = cfg["data"]["id_cols_encoded"]
        if ds_df is not None:
            ds_info = {
                "num_series": int(ds_df[group_cols].drop_duplicates().shape[0]) if all(c in ds_df for c in group_cols) else None,
                "train_rows": int(ds_df.shape[0]),
                "encoder_length": int(getattr(training, "max_encoder_length", cfg["dataset"]["encoder_length"])) ,
                "prediction_length": int(getattr(training, "max_prediction_length", cfg["dataset"]["prediction_length"])) ,
            }
    except Exception:
        pass

    # Logger dir/artifacts
    logger_dir = None
    try:
        ld = csv_logger.experiment.log_dir
        logger_dir = Path(ld) if ld else None
    except Exception:
        logger_dir = None

    # Device / precision
    import torch, lightning
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = cfg["trainer"].get("precision", 32)

    # Early stopping heuristic: finished before max epochs
    epochs_trained = int(getattr(trainer, "current_epoch", 0)) + 1
    early_stopped = epochs_trained < int(cfg["trainer"]["max_epochs"])

    # JSON-safe splits (YAML may parse dates)
    safe_splits = {}
    try:
        for k, v in cfg["split"].items():
            if hasattr(v, "isoformat"):
                safe_splits[k] = v.isoformat()
            else:
                safe_splits[k] = v
    except Exception:
        safe_splits = cfg.get("split", {})

    # Artifact filenames with run label
    forecast_pf_path = reports_dir / (f"forecast_deep_pf_{run_label}.png" if run_label else "forecast_deep_pf.png")
    forecast_dates_path = reports_dir / (f"forecast_deep_dates_{run_label}.png" if run_label else "forecast_deep_dates.png")
    residuals_hist_path = reports_dir / (f"residuals_hist_{run_label}.png" if run_label else "residuals_hist.png")

    # Collect checkpoints and best epoch
    all_ckpts = []
    try:
        all_ckpts = sorted(str(p) for p in (ckpt_dir.glob("tft_model-*.ckpt") if 'ckpt_dir' in locals() else models_dir.glob("tft_model-*.ckpt")))
        last_ckpt = str((ckpt_dir / "last.ckpt")) if 'ckpt_dir' in locals() and (ckpt_dir / "last.ckpt").exists() else None
    except Exception:
        last_ckpt = None
    import re
    best_epoch = None
    try:
        m = re.search(r"tft_model-(\d+)-", Path(ckpt).name)
        best_epoch = int(m.group(1)) if m else None
    except Exception:
        pass

    metrics = {
        "best_val_loss": float(trainer.callback_metrics.get("val_loss", np.nan)),
        "checkpoint": str(ckpt),
        "best_epoch": best_epoch,
        "run_label": run_label,
        "run": {
            "start_time": start_ts,
            "end_time": end_ts,
            "duration_sec": end_ts - start_ts,
            "device": device,
            "precision": precision,
        },
        "data": {
            **ds_info,
            "subset": cfg.get("subset", {}),
        },
        "splits": safe_splits,
        "training": {
            "epochs_trained": epochs_trained,
            "early_stopped": early_stopped,
            "logger_dir": str(logger_dir) if logger_dir else None,
        },
        "artifacts": {
            "forecast_pf": str(forecast_pf_path),
            "forecast_dates": str(forecast_dates_path),
            "residuals_hist": str(residuals_hist_path),
            "loss_curves_csv": str((logger_dir / "metrics.csv")) if logger_dir else None,
            "checkpoints": all_ckpts,
            "last_ckpt": last_ckpt,
        },
        "env": {
            "torch": torch.__version__,
            "lightning": lightning.__version__,
            "pytorch_forecasting": __import__("pytorch_forecasting").__version__,
            "numpy": __import__("numpy").__version__,
        },
        "config_snapshot_path": str(Path("reports") / "deep_model_config_snapshot.yaml"),
    }
    with open(reports_dir / "metrics_deep.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Wrote metrics to %s", str(reports_dir / "metrics_deep.json"))

    # Save config snapshot for reproducibility
    try:
        src_cfg_path = Path(cfg_path)
        dst_cfg_path = Path(metrics["config_snapshot_path"])
        dst_cfg_path.parent.mkdir(parents=True, exist_ok=True)
        dst_cfg_path.write_text(Path(cfg_path).read_text(encoding="utf-8"), encoding="utf-8")
    except Exception:
        logger.warning("Could not write config snapshot", exc_info=True)

    # Plot a sample forecast on validation
    try:
        ret = tft.predict(val_loader, mode="raw", return_x=True)
        raw_preds, x = (ret[0], ret[1]) if isinstance(ret, (tuple, list)) else (ret, next(iter(val_loader)))
        fig = tft.plot_prediction(x, raw_preds, idx=0, add_loss_to_title=True)
        # Drop empty secondary axis if present
        if len(fig.axes) > 1 and not fig.axes[1].get_lines():
            try:
                fig.delaxes(fig.axes[1])
            except Exception:
                fig.axes[1].remove()
        fig.set_size_inches(10, 4)
        plt.tight_layout()
        fig.savefig(forecast_pf_path)
        plt.close(fig)
        logger.info("Saved sample forecast plot to %s", str(forecast_pf_path))
    except Exception:
        logger.warning("Could not generate forecast plot", exc_info=True)

    return {"checkpoint": ckpt, **metrics}


if __name__ == "__main__":
    import argparse
    import logging

    parser = argparse.ArgumentParser(description="Train Temporal Fusion Transformer (Stage 3)")
    parser.add_argument("--config", default="config/deep_model_config.yaml")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR","CRITICAL"])
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = train_tft(args.config)
    print(json.dumps(out, indent=2))
