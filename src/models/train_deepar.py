from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger

from pytorch_forecasting.models import DeepAR
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer, NaNLabelEncoder
from pytorch_forecasting.metrics import SMAPE, RMSE, NegativeBinomialDistributionLoss

import matplotlib.pyplot as plt
import yaml
import logging
import torch


torch.set_float32_matmul_precision("medium")

logger = logging.getLogger(__name__)


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    logger.info("Loaded DeepAR config: %s", path)
    return cfg


def build_time_index(df: pd.DataFrame, date_col: str, time_index_col: str) -> pd.DataFrame:
    if time_index_col and time_index_col in df.columns and np.issubdtype(df[time_index_col].dtype, np.integer):
        out = df.copy()
        out["time_idx"] = out[time_index_col].astype(int)
    else:
        ordered_dates = np.sort(df[date_col].unique())
        mapping = {d: i for i, d in enumerate(ordered_dates)}
        out = df.copy()
        out["time_idx"] = out[date_col].map(mapping).astype(int)
    logger.info("Built time index column 'time_idx' (min=%s, max=%s)", int(out["time_idx"].min()), int(out["time_idx"].max()))
    return out


def time_cutoffs(df: pd.DataFrame, date_col: str, train_end: str, val_weeks: int, test_weeks: int):
    train_end_dt = pd.to_datetime(train_end)
    val_end_dt = train_end_dt + pd.to_timedelta(val_weeks * 7, unit="D")
    test_end_dt = val_end_dt + pd.to_timedelta(test_weeks * 7, unit="D")
    return train_end_dt, val_end_dt, test_end_dt


def _keep_existing(df: pd.DataFrame, cols):
    return [c for c in (cols or []) if c in df.columns]


def make_datasets(cfg: Dict, df: pd.DataFrame):
    data_cfg = cfg["data"]
    split_cfg = cfg["split"]
    ds_cfg = cfg["dataset"]

    df = build_time_index(df, data_cfg["date_col"], data_cfg.get("time_index", ""))

    # Optional subsetting
    subset_cfg = cfg.get("subset", {})
    if subset_cfg.get("enabled", False):
        last_weeks = int(subset_cfg.get("last_weeks", 0) or 0)
        if last_weeks > 0:
            max_idx = int(df["time_idx"].max())
            df = df[df["time_idx"] >= max_idx - last_weeks + 1]
            logger.info("Subset applied: last_weeks=%d → rows=%d", last_weeks, df.shape[0])
        max_series = int(subset_cfg.get("max_series", 0) or 0)
        if max_series > 0:
            grp = df.groupby(data_cfg["id_cols_encoded"], as_index=False)[data_cfg["target_col"]].sum()
            top = grp.sort_values(data_cfg["target_col"], ascending=False).head(max_series)
            df = df.merge(top[data_cfg["id_cols_encoded"]], on=data_cfg["id_cols_encoded"], how="inner")
            logger.info("Subset applied: max_series=%d → series=%d, rows=%d", max_series, top.shape[0], df.shape[0])

    # Filter short series
    min_required_len = int(ds_cfg["encoder_length"]) + int(ds_cfg["prediction_length"]) + 1
    sizes = df.groupby(data_cfg["id_cols_encoded"]).size()
    keep_idx = sizes[sizes >= min_required_len].index
    before = df.shape[0]
    if len(data_cfg["id_cols_encoded"]) == 1:
        df = df[df[data_cfg["id_cols_encoded"][0]].isin(keep_idx)]
    else:
        df = df.set_index(data_cfg["id_cols_encoded"]).loc[keep_idx].reset_index()
    logger.info("Filtered short series: kept=%d, rows %d→%d (min_required_len=%d)", len(keep_idx), before, df.shape[0], min_required_len)

    # Time splits
    train_end_dt, val_end_dt, _ = time_cutoffs(df, data_cfg["date_col"], split_cfg["train_end"], split_cfg["val_weeks"], split_cfg["test_weeks"])
    train_mask = df[data_cfg["date_col"]] <= train_end_dt
    valid_mask = (df[data_cfg["date_col"]] > train_end_dt) & (df[data_cfg["date_col"]] <= val_end_dt)
    if (train_mask.sum() == 0) or (valid_mask.sum() == 0):
        from datetime import timedelta
        max_date = df[data_cfg["date_col"]].max()
        val_end_dt = max_date - timedelta(days=int(split_cfg["test_weeks"]) * 7)
        train_end_dt = val_end_dt - timedelta(days=int(split_cfg["val_weeks"]) * 7)
        train_mask = df[data_cfg["date_col"]] <= train_end_dt
        valid_mask = (df[data_cfg["date_col"]] > train_end_dt) & (df[data_cfg["date_col"]] <= val_end_dt)
        logger.info("Adjusted cutoffs: train_end=%s, val_end=%s (train_rows=%d, valid_rows=%d)", train_end_dt.date(), val_end_dt.date(), int(train_mask.sum()), int(valid_mask.sum()))

    # Features
    time_varying_known_reals = _keep_existing(df, ds_cfg.get("time_varying_known_reals", []))
    time_varying_known_categoricals = _keep_existing(df, ds_cfg.get("time_varying_known_categoricals", []))
    time_varying_unknown_reals = _keep_existing(df, ds_cfg.get("time_varying_unknown_reals", []))
    static_categoricals = _keep_existing(df, ds_cfg.get("static_categoricals", []))
    logger.info("Feature sets → known_reals=%d, known_cats=%d, unknown_reals=%d, static_cats=%d", len(time_varying_known_reals), len(time_varying_known_categoricals), len(time_varying_unknown_reals), len(static_categoricals))

    # Dtypes: reals float32, target float64 for stability
    real_cols = [c for c in (time_varying_known_reals + time_varying_unknown_reals + [data_cfg["target_col"]]) if c in df.columns and c != "time_idx"]
    for c in real_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("float32")
    for c in real_cols:
        if c in df.columns:
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    # Impute missing reals groupwise
    impute_cols = [c for c in (time_varying_known_reals + time_varying_unknown_reals) if c in df.columns and c not in (data_cfg["target_col"], "time_idx")]
    for c in impute_cols:
        na_mask = df[c].isna()
        if na_mask.any():
            ind_col = f"{c}_isna"
            df[ind_col] = na_mask.astype("float32")
            df[c] = (
                df.groupby(data_cfg["id_cols_encoded"], observed=True)[c]
                  .transform(lambda s: s.ffill())
                  .fillna(0.0)
                  .astype("float32")
            )
            if ind_col not in time_varying_known_reals:
                time_varying_known_reals.append(ind_col)
    df[data_cfg["target_col"]] = df[data_cfg["target_col"]].astype("float64")

    # Categorical ids as strings
    cat_cols_to_str = list(set(static_categoricals + time_varying_known_categoricals + data_cfg["id_cols_encoded"]))
    for c in cat_cols_to_str:
        if c in df.columns:
            df[c] = df[c].astype(str).astype("category")
    if cat_cols_to_str:
        logger.info("Ensured string-categorical dtype for: %s", cat_cols_to_str)

    # Split frames
    train_df = df.loc[train_mask].reset_index(drop=True).copy()
    valid_df = df.loc[valid_mask].reset_index(drop=True).copy()
    logger.info("Split sizes → train_rows=%d, valid_rows=%d", len(train_df), len(valid_df))

    # Categorical encoders (allow unseen)
    categorical_encoders = {c: NaNLabelEncoder(add_nan=True) for c in (static_categoricals + time_varying_known_categoricals)}

    # Training dataset with fixed encoder length
    training = TimeSeriesDataSet(
        train_df.copy(),
        time_idx="time_idx",
        target=data_cfg["target_col"],
        group_ids=data_cfg["id_cols_encoded"],
        max_encoder_length=int(ds_cfg["encoder_length"]),
        max_prediction_length=int(ds_cfg["prediction_length"]),
        min_encoder_length=int(ds_cfg["encoder_length"]),
        min_prediction_length=int(ds_cfg["prediction_length"]),
        time_varying_known_reals=time_varying_known_reals + ["time_idx"],
        time_varying_known_categoricals=time_varying_known_categoricals,
        time_varying_unknown_reals=[data_cfg["target_col"]] + time_varying_unknown_reals,
        static_categoricals=static_categoricals,
        target_normalizer=GroupNormalizer(groups=data_cfg["id_cols_encoded"], transformation="softplus"),
        categorical_encoders=categorical_encoders,
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
        randomize_length=False,
    )

    # Validation window: fixed prediction window right after train end
    train_end_idx = int(train_df["time_idx"].max())
    validation = TimeSeriesDataSet.from_dataset(
        training,
        df.copy(),
        predict=True,
        stop_randomization=True,
        min_prediction_idx=train_end_idx + 1,
        min_encoder_length=int(ds_cfg["encoder_length"]),
        randomize_length=False,
    )

    train_loader = training.to_dataloader(
        train=True,
        batch_size=cfg["trainer"]["batch_size"],
        num_workers=cfg["trainer"].get("num_workers", 0),
        persistent_workers=True,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = validation.to_dataloader(
        train=False,
        batch_size=cfg["trainer"]["batch_size"],
        num_workers=cfg["trainer"].get("num_workers", 0),
        persistent_workers=True,
        pin_memory=True,
        drop_last=False,
    )

    try:
        logger.info("Dataloaders: train_batches=%d, val_batches=%d", len(train_loader), len(val_loader))
    except Exception:
        pass
    return training, train_loader, val_loader


def train_deepar(cfg_path: str) -> Dict:
    # Now using local make_datasets

    cfg = load_config(cfg_path)
    start_ts = time.time()
    data_cfg = cfg["data"]
    runtime = cfg.get("runtime", {})
    models_dir = Path(runtime.get("models_dir", "models")); models_dir.mkdir(exist_ok=True)
    reports_dir = Path(runtime.get("logs_dir", "reports")); reports_dir.mkdir(exist_ok=True)

    df = pd.read_parquet(data_cfg["parquet"]).copy()
    df[data_cfg["date_col"]] = pd.to_datetime(df[data_cfg["date_col"]])
    logger.info("Loaded parquet %s → rows=%d, cols=%d", data_cfg["parquet"], df.shape[0], df.shape[1])

    id_cols = data_cfg["id_cols_encoded"]
    date_col = data_cfg["date_col"]

    logger.info("Checking for irregular weekly gaps by date...")

    # Compute gaps in days (should be multiples of 7 for weekly data)
    def _has_gaps(x):
        diffs = np.diff(np.sort(x.view("int64"))) // (1e9 * 60 * 60 * 24)  # convert ns → days
        return np.any(diffs > 7.5)  # tolerate 1-day drift due to calendar alignment

    irregular_flags = (
        df.groupby(id_cols)[date_col]
        .apply(lambda x: _has_gaps(x.values))
    )
    bad_ids = irregular_flags[irregular_flags].index
    logger.info("Found %d irregular series → dropping them", len(bad_ids))

    if len(bad_ids) > 0:
        if len(id_cols) == 1:
            df = df[~df[id_cols[0]].isin(bad_ids)]
        else:
            bad_df = pd.DataFrame(list(bad_ids), columns=id_cols)
            df = df.merge(bad_df, on=id_cols, how="outer", indicator=True)
            df = df[df["_merge"] == "left_only"].drop(columns="_merge")

    logger.info("After dropping irregular series → rows=%d", len(df))

    training, train_loader, val_loader = make_datasets(cfg, df)

    # DeepAR expects a distribution loss (sales are counts → Negative Binomial works well)
    loss = NegativeBinomialDistributionLoss()

    lr = float(cfg["model"]["learning_rate"]) if not isinstance(cfg["model"]["learning_rate"], (int, float)) else cfg["model"]["learning_rate"]
    model = DeepAR.from_dataset(
        training,
        learning_rate=lr,
        hidden_size=cfg["model"]["hidden_size"],
        dropout=cfg["model"]["dropout"],
        loss=loss,
        log_interval=10,
        reduce_on_plateau_patience=4,
    )
    logger.info("Initialized DeepAR: hidden_size=%d, dropout=%.2f, lr=%.6f, loss=NegativeBinomial",
                cfg["model"]["hidden_size"], cfg["model"]["dropout"], float(lr))

    # CSV logger with explicit version
    from datetime import datetime
    import uuid as _uuid
    run_version = f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{_uuid.uuid4().hex[:6]}"
    csv_logger = CSVLogger(save_dir=str(reports_dir), name="deepar", version=run_version)
    try:
        run_label = Path(csv_logger.experiment.log_dir).name
    except Exception:
        run_label = None

    ckpt_dir = models_dir / run_label if run_label else models_dir
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, mode="min"),
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="deepar_model-{epoch:02d}-{val_loss:.2f}",
            save_top_k=1,
            monitor="val_loss",
            mode="min",
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    trainer = pl.Trainer(
        max_epochs=cfg["trainer"]["max_epochs"],
        gradient_clip_val=cfg["trainer"]["gradient_clip_val"],
        accelerator=cfg["trainer"].get("accelerator", "auto"),
        devices=cfg["trainer"].get("devices", 1),
        callbacks=callbacks,
        logger=csv_logger,
        enable_progress_bar=True,
        precision=cfg["trainer"].get("precision", 32),
        num_sanity_val_steps=0,
    )
    logger.info("Starting DeepAR training: epochs=%d, batch_size=%d", cfg["trainer"]["max_epochs"], cfg["trainer"]["batch_size"])
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    logger.info("DeepAR training finished")

    best_ckpt = callbacks[1].best_model_path

    # Save state_dict to .pt for portability
    try:
        import torch
        state = model.state_dict()
        (ckpt_dir if run_label else models_dir).mkdir(parents=True, exist_ok=True)
        weights_path = (ckpt_dir if run_label else models_dir) / "deepar_model.pt"
        torch.save(state, weights_path)
    except Exception:
        weights_path = None

    # Predict on a small validation window and compute metrics
    try:
        # Mean prediction
        preds_mean, x = model.predict(val_loader, return_x=True, trainer_kwargs={"limit_predict_batches": 1, 'logger': False, 'enable_progress_bar': False})
        p50 = preds_mean.detach().cpu().numpy()
        # y true
        y = x.get("decoder_target", None)
        y = y.detach().cpu().numpy() if y is not None else None
        # Sample-based P90
        samples = model.predict(val_loader, mode="samples", n_samples=200, trainer_kwargs={"limit_predict_batches": 1, 'logger': False, 'enable_progress_bar': False})
        p90 = np.percentile(samples.detach().cpu().numpy(), 90, axis=0)
    except Exception:
        p50, y, p90 = None, None, None

    rmse_v, smape_v, pinball_p90 = None, None, None
    if p50 is not None and y is not None:
        yv = y.reshape(-1)
        pv = p50.reshape(-1)
        try:
            rmse_v = float(RMSE()(torch.tensor(pv), torch.tensor(yv)).item())
            smape_v = float(SMAPE()(torch.tensor(pv), torch.tensor(yv)).item())
        except Exception:
            # fallback manual
            rmse_v = float(np.sqrt(np.mean((pv - yv) ** 2)))
            denom = (np.abs(yv) + np.abs(pv)) / 2.0
            smape_v = float(np.mean(np.where(denom == 0, 0.0, np.abs(pv - yv) / denom))) * 100.0
        # pinball for alpha=0.9 using sampled p90 if available else mean
        try:
            p90v = p90.reshape(-1) if p90 is not None else pv
            alpha = 0.9
            err = yv - p90v
            pinball_p90 = float(np.mean(np.maximum(alpha * err, (alpha - 1) * err)))
        except Exception:
            pinball_p90 = None

    # Compose metrics json
    end_ts = time.time()
    import torch, lightning
    device = "cuda" if torch.cuda.is_available() else "cpu"

    metrics = {
        "best_val_loss": float(trainer.callback_metrics.get("val_loss", np.nan)),
        "checkpoint": str(best_ckpt),
        "run_label": run_label,
        "metrics": {
            "rmse_valid": rmse_v,
            "smape_valid": smape_v,
            "pinball_p90_valid": pinball_p90,
        },
        "run": {
            "start_time": start_ts,
            "end_time": end_ts,
            "duration_sec": end_ts - start_ts,
            "device": device,
            "precision": cfg["trainer"].get("precision", 32),
        },
        "training": {
            "logger_dir": str(Path(csv_logger.experiment.log_dir)) if getattr(csv_logger, "experiment", None) else None,
        },
    }
    (reports_dir / "metrics_deepar.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Wrote metrics to %s", str(reports_dir / "metrics_deepar.json"))

    # Plot sample forecast
    try:
        # Use raw mode for plotting utilities
        ret2 = model.predict(val_loader, mode="raw", return_x=True, trainer_kwargs={"limit_predict_batches": 1, 'logger': False, 'enable_progress_bar': False})
        raw2, x2 = (ret2[0], ret2[1]) if isinstance(ret2, (tuple, list)) else (ret2, next(iter(val_loader)))
        fig = model.plot_prediction(x2, raw2, idx=0, add_loss_to_title=True)
        if fig is not None:
            if len(fig.axes) > 1 and not fig.axes[1].get_lines():
                try:
                    fig.delaxes(fig.axes[1])
                except Exception:
                    fig.axes[1].remove()
            fig.set_size_inches(10, 4)
            plt.tight_layout()
            out_path = reports_dir / (f"forecast_deepar_{run_label}.png" if run_label else "forecast_deepar.png")
            fig.savefig(out_path)
            plt.close(fig)
            logger.info("Saved DeepAR forecast plot to %s", str(out_path))
    except Exception:
        logger.warning("Could not generate DeepAR forecast plot", exc_info=True)

    return {"checkpoint": best_ckpt, **metrics}


if __name__ == "__main__":
    import argparse
    import logging

    parser = argparse.ArgumentParser(description="Train DeepAR (Stage 3b)")
    parser.add_argument("--config", default="config/deepar_config.yaml")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR","CRITICAL"])
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = train_deepar(args.config)
    print(json.dumps(out, indent=2))
