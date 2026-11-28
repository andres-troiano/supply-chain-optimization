"""M1 leakage-corrected LightGBM forecasting benchmark (h=4, stratified subset)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from pandas.api.types import is_numeric_dtype

PROTOCOL_ID = "m1_embargo_v1"
HORIZON_WEEKS = 4
SEASONAL_LAG_WEEKS = 52
SEED = 42
MAX_SERIES = 1200
PER_STRATUM = 150
TRAIN_END = pd.Timestamp("2014-04-01")
VAL_ORIGINS = 12
TEST_ORIGINS = 8

BASE_EXCLUDE = [
    "id",
    "state_id",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "cat_month_avg",  # full-panel leakage
    "week_start_date",
    "target_date",
    "target_h4",
    "pred_naive",
    "pred_seasonal_naive",
    "pred_tweedie",
    "pred_q50",
    "pred_q90",
    "pred_tweedie_clip",
    "pred_q50_clip",
    "pred_q90_clip",
    "split",
    "vol_bin",
    "zero_bin",
]
CATEGORICAL_CODE_COLS = ["store_id_id", "dept_id_id", "cat_id_id", "item_id_id"]

LGBM_PARAMS = {
    "num_leaves": 64,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "feature_fraction": 0.8,
    "n_jobs": -1,
    "verbosity": -1,
}


@dataclass
class SplitBounds:
    train_end_config: str
    first_val_origin: str
    last_val_origin: str
    first_test_origin: str
    last_test_origin: str
    first_val_target: str
    last_val_es_target: str  # last target allowed for early-stopping rows
    first_test_target: str
    last_test_target: str
    n_train_rows: int
    n_val_es_rows: int
    n_val_eval_rows: int
    n_test_rows: int
    n_val_es_origins: int
    n_val_eval_origins: int
    n_test_origins: int


def _reports_dir() -> Path:
    return Path("reports") / PROTOCOL_ID


def _models_dir() -> Path:
    return Path("models") / PROTOCOL_ID


def load_id_panel(parquet_path: str) -> pd.DataFrame:
    cols = ["store_id", "item_id", "week_start_date", "weekly_sales"]
    df = pd.read_parquet(parquet_path, columns=cols)
    df["week_start_date"] = pd.to_datetime(df["week_start_date"])
    return df


def stratified_sample(
    panel: pd.DataFrame,
    train_end: pd.Timestamp,
    seed: int = SEED,
    max_series: int = MAX_SERIES,
    per_stratum: int = PER_STRATUM,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Sample series using train-period volume and zero-share only."""
    train = panel[panel["week_start_date"] <= train_end].copy()
    # Eligibility: at least one train observation (all panel series qualify)
    stats = (
        train.groupby(["store_id", "item_id"], observed=True)["weekly_sales"]
        .agg(train_volume="sum", train_zero_share=lambda s: float((s == 0).mean()), train_n="size")
        .reset_index()
    )
    n_available = len(stats)
    # Terciles with duplicates='drop'
    stats["vol_bin"] = pd.qcut(stats["train_volume"], q=3, labels=["low", "mid", "high"], duplicates="drop")
    stats["zero_bin"] = pd.qcut(
        stats["train_zero_share"], q=3, labels=["dense", "mixed", "sparse"], duplicates="drop"
    )
    # Drop rows that somehow lack bins
    stats = stats.dropna(subset=["vol_bin", "zero_bin"]).copy()

    rng = np.random.default_rng(seed)
    picked = []
    stratum_report = []
    for (vb, zb), g in stats.groupby(["vol_bin", "zero_bin"], observed=True):
        g = g.reset_index(drop=True)
        n_take = min(per_stratum, len(g))
        idx = rng.choice(len(g), size=n_take, replace=False)
        sel = g.iloc[idx]
        picked.append(sel)
        stratum_report.append(
            {
                "vol_bin": str(vb),
                "zero_bin": str(zb),
                "n_available": int(len(g)),
                "n_sampled": int(n_take),
                "vol_min": float(g["train_volume"].min()),
                "vol_max": float(g["train_volume"].max()),
                "zero_min": float(g["train_zero_share"].min()),
                "zero_max": float(g["train_zero_share"].max()),
            }
        )

    selected = pd.concat(picked, ignore_index=True)
    # Cap at max_series if somehow over (shouldn't with 8*150)
    if len(selected) > max_series:
        selected = selected.sample(n=max_series, random_state=seed)

    # Volume/zero boundaries from full train stats terciles
    vol_edges = pd.qcut(stats["train_volume"], q=3, retbins=True, duplicates="drop")[1].tolist()
    zero_edges = pd.qcut(stats["train_zero_share"], q=3, retbins=True, duplicates="drop")[1].tolist()

    meta = {
        "seed": seed,
        "max_series": max_series,
        "per_stratum": per_stratum,
        "n_series_available": int(n_available),
        "n_series_sampled": int(len(selected)),
        "train_end": str(train_end.date()),
        "vol_bin_edges": vol_edges,
        "zero_bin_edges": zero_edges,
        "strata": stratum_report,
        "description": (
            "Heterogeneous stratified benchmark by train-period volume × zero-share terciles; "
            "not a statistically representative sample of all 30,490 series."
        ),
    }
    return selected, meta


def load_series_frame(parquet_path: str, series_df: pd.DataFrame) -> pd.DataFrame:
    """Load all columns for selected series via row-group filtering."""
    keys = set(zip(series_df["store_id"].astype(str), series_df["item_id"].astype(str)))
    pf = pq.ParquetFile(parquet_path)
    parts: List[pd.DataFrame] = []
    for i in range(pf.metadata.num_row_groups):
        rg = pf.read_row_group(i).to_pandas()
        rg["_k"] = list(zip(rg["store_id"].astype(str), rg["item_id"].astype(str)))
        sub = rg[rg["_k"].isin(keys)].drop(columns=["_k"])
        if len(sub):
            parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    out["week_start_date"] = pd.to_datetime(out["week_start_date"])
    # attach stratum labels
    lab = series_df[["store_id", "item_id", "vol_bin", "zero_bin", "train_volume", "train_zero_share"]].copy()
    lab["store_id"] = lab["store_id"].astype(str)
    lab["item_id"] = lab["item_id"].astype(str)
    out["store_id"] = out["store_id"].astype(str)
    out["item_id"] = out["item_id"].astype(str)
    out = out.merge(lab, on=["store_id", "item_id"], how="left")
    return out


def build_supervised(df: pd.DataFrame, horizon: int = HORIZON_WEEKS) -> pd.DataFrame:
    """Attach target via calendar +28 days (not wm_yr_wk arithmetic)."""
    df = df.sort_values(["store_id", "item_id", "week_start_date"]).copy()
    sales = df[["store_id", "item_id", "week_start_date", "weekly_sales"]].rename(
        columns={"week_start_date": "target_date", "weekly_sales": "target_h4"}
    )
    df["target_date"] = df["week_start_date"] + pd.Timedelta(days=7 * horizon)
    out = df.merge(sales, on=["store_id", "item_id", "target_date"], how="left")
    # Assert alignment on non-null targets: target_date - origin == 28 days
    ok = out["target_h4"].notna()
    deltas = (out.loc[ok, "target_date"] - out.loc[ok, "week_start_date"]).dt.days
    if not (deltas == 7 * horizon).all():
        raise AssertionError("Origin-to-target calendar delta is not exactly 28 days for all rows")
    return out


def origin_calendar(df: pd.DataFrame) -> List[pd.Timestamp]:
    return sorted(pd.to_datetime(df["week_start_date"].unique()))


def assign_splits(
    df: pd.DataFrame,
    train_end: pd.Timestamp = TRAIN_END,
    n_val: int = VAL_ORIGINS,
    n_test: int = TEST_ORIGINS,
    horizon: int = HORIZON_WEEKS,
) -> Tuple[pd.DataFrame, SplitBounds]:
    """Assign split labels with horizon embargo for fit / early-stopping rows."""
    weeks = origin_calendar(df)
    # First origin strictly after train_end
    after = [w for w in weeks if w > train_end]
    if len(after) < n_val + n_test:
        raise RuntimeError(f"Not enough post-train origins: {len(after)}")
    val_origins = after[:n_val]
    test_origins = after[n_val : n_val + n_test]
    first_val = val_origins[0]
    first_test = test_origins[0]

    # Training fit rows: targets available by first val origin (end-of-week info at first_val).
    train_mask = df["target_h4"].notna() & (df["target_date"] <= first_val)

    # Val early-stopping: targets available by first test origin.
    val_es_mask = (
        df["week_start_date"].isin(val_origins)
        & df["target_h4"].notna()
        & (df["target_date"] <= first_test)
    )
    # Full val eval origins (for reporting val metrics on all 12 origins with observed targets)
    val_eval_mask = df["week_start_date"].isin(val_origins) & df["target_h4"].notna()

    test_mask = df["week_start_date"].isin(test_origins) & df["target_h4"].notna()

    out = df.copy()
    out["split"] = "none"
    out.loc[train_mask, "split"] = "train"
    # Prefer more specific labels for eval frames
    out.loc[val_eval_mask, "split"] = "val_eval"
    out.loc[val_es_mask, "split"] = "val_es"  # subset of val used for early stopping
    out.loc[test_mask, "split"] = "test"

    # Rows that are val_eval but not val_es keep val_eval
    out.loc[val_eval_mask & ~val_es_mask, "split"] = "val_eval_hold"

    bounds = SplitBounds(
        train_end_config=str(train_end.date()),
        first_val_origin=str(first_val.date()),
        last_val_origin=str(val_origins[-1].date()),
        first_test_origin=str(first_test.date()),
        last_test_origin=str(test_origins[-1].date()),
        first_val_target=str((first_val + pd.Timedelta(days=7 * horizon)).date()),
        last_val_es_target=str((df.loc[val_es_mask, "target_date"].max().date()) if val_es_mask.any() else "NA"),
        first_test_target=str((first_test + pd.Timedelta(days=7 * horizon)).date()),
        last_test_target=str((df.loc[test_mask, "target_date"].max().date()) if test_mask.any() else "NA"),
        n_train_rows=int(train_mask.sum()),
        n_val_es_rows=int(val_es_mask.sum()),
        n_val_eval_rows=int(val_eval_mask.sum()),
        n_test_rows=int(test_mask.sum()),
        n_val_es_origins=int(df.loc[val_es_mask, "week_start_date"].nunique()),
        n_val_eval_origins=int(df.loc[val_eval_mask, "week_start_date"].nunique()),
        n_test_origins=int(df.loc[test_mask, "week_start_date"].nunique()),
    )
    return out, bounds


def run_assertions(df: pd.DataFrame, bounds: SplitBounds, feature_cols: Sequence[str]) -> List[str]:
    msgs: List[str] = []
    h = HORIZON_WEEKS
    # Origin-target alignment
    m = df["target_h4"].notna()
    deltas = (df.loc[m, "target_date"] - df.loc[m, "week_start_date"]).dt.days
    assert (deltas == 7 * h).all(), "horizon days"
    msgs.append("OK origin→target = 28 calendar days")

    train = df[df["split"] == "train"]
    assert (train["target_date"] <= pd.Timestamp(bounds.first_val_origin)).all()
    msgs.append("OK train targets available by first val origin")

    val_es = df[df["split"] == "val_es"]
    assert (val_es["target_date"] <= pd.Timestamp(bounds.first_test_origin)).all()
    msgs.append("OK val early-stopping targets available by first test origin")

    test = df[df["split"] == "test"]
    assert (test["week_start_date"] >= pd.Timestamp(bounds.first_test_origin)).all()
    msgs.append("OK test origins on/after first test origin")

    # Unique series-origin keys in eval
    for name, part in [("val_es", val_es), ("test", test)]:
        dup = part.duplicated(["store_id", "item_id", "week_start_date"]).sum()
        assert dup == 0, f"duplicate keys in {name}"
    msgs.append("OK unique series-origin keys")

    forbidden = {"target_h4", "target_date", "weekly_sales"}
    # weekly_sales at origin is OK as feature conceptually but select_features historically excludes target_col
    # We exclude weekly_sales from X to match historical LightGBM (target_col excluded)
    leak = [c for c in feature_cols if c in {"target_h4", "target_date"} or c.startswith("pred_")]
    assert not leak, leak
    assert "cat_month_avg" not in feature_cols
    assert "weekly_sales" not in feature_cols  # excluded like historical train_lightgbm
    msgs.append("OK feature list excludes targets, preds, cat_month_avg, weekly_sales")
    return msgs


def select_feature_matrix(
    df: pd.DataFrame,
    extra_exclude: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    exclude = set(BASE_EXCLUDE) | set(extra_exclude or []) | {"weekly_sales"}
    # Also drop non-feature ids / object columns
    exclude |= {"store_id", "item_id", "dept_id", "cat_id", "wm_yr_wk"}
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if not is_numeric_dtype(df[c]):
            continue
        cols.append(c)
    X = df[cols].copy()
    for c in CATEGORICAL_CODE_COLS:
        if c in X.columns:
            X[c] = X[c].astype("category")
    return X, cols


def add_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Naïve = y_t; seasonal naïve = y_{target_date - 52 weeks}."""
    out = df.copy()
    out["pred_naive"] = out["weekly_sales"].astype("float64")

    sales = df[["store_id", "item_id", "week_start_date", "weekly_sales"]].rename(
        columns={"week_start_date": "seasonal_date", "weekly_sales": "pred_seasonal_naive"}
    )
    out["_seasonal_date"] = out["target_date"] - pd.Timedelta(days=7 * SEASONAL_LAG_WEEKS)
    out = out.merge(
        sales,
        left_on=["store_id", "item_id", "_seasonal_date"],
        right_on=["store_id", "item_id", "seasonal_date"],
        how="left",
    )
    out = out.drop(columns=["_seasonal_date", "seasonal_date"])
    return out


def train_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: Dict[str, Any],
) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    return model


def _safe_div(num: float, den: float) -> Optional[float]:
    if den == 0 or not np.isfinite(den):
        return None
    return float(num / den)


def point_metrics(y: np.ndarray, pred: np.ndarray, y_naive: np.ndarray, y_seas: np.ndarray) -> Dict[str, Any]:
    err = pred - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    wape = _safe_div(float(np.sum(np.abs(err))), float(np.sum(np.abs(y))))
    mae_n = float(np.mean(np.abs(y - y_naive)))
    # seasonal may have NaNs — caller should pass common-support arrays
    mae_s = float(np.mean(np.abs(y - y_seas)))
    return {
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "bias_mean_pred_minus_y": float(np.mean(err)),
        "rel_mae_vs_naive": _safe_div(mae, mae_n),
        "rel_mae_vs_seasonal_naive": _safe_div(mae, mae_s),
        "mae_naive": mae_n,
        "mae_seasonal_naive": mae_s,
        "n": int(len(y)),
    }


def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    e = y - q
    return float(np.mean(np.maximum(alpha * e, (alpha - 1.0) * e)))


def quantile_metrics(y: np.ndarray, q: np.ndarray, alpha: float) -> Dict[str, Any]:
    return {
        "alpha": alpha,
        "pinball": pinball(y, q, alpha),
        "coverage_le": float(np.mean(y <= q)),
        "coverage_lt": float(np.mean(y < q)),
        "neg_rate_raw": float(np.mean(q < 0)),
        "n": int(len(y)),
    }


def common_support_mask(df: pd.DataFrame) -> pd.Series:
    return df["target_h4"].notna() & df["pred_seasonal_naive"].notna() & df["pred_naive"].notna()


def evaluate_split(df: pd.DataFrame, split_name: str) -> Dict[str, Any]:
    d = df[df["_eval_split"] == split_name].copy()
    mask = common_support_mask(d)
    dropped = int((~mask).sum())
    d = d.loc[mask]
    y = d["target_h4"].to_numpy(dtype=float)
    out: Dict[str, Any] = {
        "split": split_name,
        "n_rows_common_support": int(len(d)),
        "n_rows_dropped_missing_seasonal": dropped,
        "n_series": int(d.groupby(["store_id", "item_id"], observed=True).ngroups),
        "n_origins": int(d["week_start_date"].nunique()),
        "origin_min": str(d["week_start_date"].min().date()) if len(d) else None,
        "origin_max": str(d["week_start_date"].max().date()) if len(d) else None,
        "target_min": str(d["target_date"].min().date()) if len(d) else None,
        "target_max": str(d["target_date"].max().date()) if len(d) else None,
    }
    naive = d["pred_naive"].to_numpy(dtype=float)
    seas = d["pred_seasonal_naive"].to_numpy(dtype=float)
    point_cols = {
        "naive": naive,
        "seasonal_naive": seas,
        "tweedie_raw": d["pred_tweedie"].to_numpy(dtype=float),
        "tweedie_clip": d["pred_tweedie_clip"].to_numpy(dtype=float),
        "q50_raw": d["pred_q50"].to_numpy(dtype=float),
        "q50_clip": d["pred_q50_clip"].to_numpy(dtype=float),
    }
    out["point"] = {k: point_metrics(y, p, naive, seas) for k, p in point_cols.items()}
    out["quantile"] = {
        "q50_raw": quantile_metrics(y, d["pred_q50"].to_numpy(dtype=float), 0.5),
        "q50_clip": quantile_metrics(y, d["pred_q50_clip"].to_numpy(dtype=float), 0.5),
        "q90_raw": quantile_metrics(y, d["pred_q90"].to_numpy(dtype=float), 0.9),
        "q90_clip": quantile_metrics(y, d["pred_q90_clip"].to_numpy(dtype=float), 0.9),
    }
    cross_raw = float(np.mean(d["pred_q90"] < d["pred_q50"]))
    cross_clip = float(np.mean(d["pred_q90_clip"] < d["pred_q50_clip"]))
    out["crossing_rate_raw"] = cross_raw
    out["crossing_rate_clip"] = cross_clip
    return out


def segment_eval(df: pd.DataFrame, split_name: str, segment_col: str) -> List[Dict[str, Any]]:
    d0 = df[df["_eval_split"] == split_name]
    rows = []
    for seg, d in d0.groupby(segment_col, observed=True):
        mask = common_support_mask(d)
        d = d.loc[mask]
        if not len(d):
            continue
        y = d["target_h4"].to_numpy(dtype=float)
        naive = d["pred_naive"].to_numpy(dtype=float)
        seas = d["pred_seasonal_naive"].to_numpy(dtype=float)
        tw = d["pred_tweedie_clip"].to_numpy(dtype=float)
        q50 = d["pred_q50_clip"].to_numpy(dtype=float)
        q90 = d["pred_q90_clip"].to_numpy(dtype=float)
        pm_tw = point_metrics(y, tw, naive, seas)
        pm_q = point_metrics(y, q50, naive, seas)
        rows.append(
            {
                "split": split_name,
                "segment_type": segment_col,
                "segment": str(seg),
                "n_series": int(d.groupby(["store_id", "item_id"], observed=True).ngroups),
                "n_rows": int(len(d)),
                "mae_naive": pm_tw["mae_naive"],
                "mae_tweedie_clip": pm_tw["mae"],
                "wape_tweedie_clip": pm_tw["wape"],
                "rel_mae_tweedie_vs_naive": pm_tw["rel_mae_vs_naive"],
                "bias_tweedie_clip": pm_tw["bias_mean_pred_minus_y"],
                "mae_q50_clip": pm_q["mae"],
                "rel_mae_q50_vs_naive": pm_q["rel_mae_vs_naive"],
                "bias_q50_clip": pm_q["bias_mean_pred_minus_y"],
                "pinball_q50_clip": pinball(y, q50, 0.5),
                "pinball_q90_clip": pinball(y, q90, 0.9),
                "coverage_q50_le": float(np.mean(y <= q50)),
                "coverage_q90_le": float(np.mean(y <= q90)),
            }
        )
    return rows


def make_plots(df: pd.DataFrame, metrics: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1) Point comparison on test (clip)
    test_m = metrics["test"]["point"]
    labels = ["naive", "seasonal_naive", "tweedie_clip", "q50_clip"]
    maes = [test_m[k]["mae"] for k in labels]
    plt.figure(figsize=(7, 4))
    plt.bar(labels, maes, color=["#777", "#999", "#2a6", "#26a"])
    plt.ylabel("MAE")
    plt.title("M1 test MAE (common support, clipped where noted)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(out_dir / "point_mae_test.png")
    plt.close()

    # 2) RelMAE by volume
    seg = pd.DataFrame(metrics["segments_test_volume"])
    if len(seg):
        plt.figure(figsize=(6, 4))
        x = np.arange(len(seg))
        plt.bar(x - 0.15, seg["rel_mae_tweedie_vs_naive"], width=0.3, label="tweedie")
        plt.bar(x + 0.15, seg["rel_mae_q50_vs_naive"], width=0.3, label="q50")
        plt.axhline(1.0, color="k", ls="--", lw=1)
        plt.xticks(x, seg["segment"])
        plt.ylabel("RelMAE vs naïve")
        plt.title("Test RelMAE by train volume tercile")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "rel_mae_by_volume_test.png")
        plt.close()

    # 3) Coverage by intermittency
    segz = pd.DataFrame(metrics["segments_test_zero"])
    if len(segz):
        plt.figure(figsize=(6, 4))
        x = np.arange(len(segz))
        plt.bar(x - 0.15, segz["coverage_q50_le"], width=0.3, label="P50 cov ≤")
        plt.bar(x + 0.15, segz["coverage_q90_le"], width=0.3, label="P90 cov ≤")
        plt.axhline(0.5, color="gray", ls="--", lw=1)
        plt.axhline(0.9, color="gray", ls=":", lw=1)
        plt.xticks(x, segz["segment"])
        plt.ylabel("Empirical coverage")
        plt.title("Test quantile coverage by zero-share tercile")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "coverage_by_zero_test.png")
        plt.close()

    # 4) Example series: one from high-dense, one from low-sparse if present
    rng = np.random.default_rng(SEED)
    examples = []
    for vb, zb in [("high", "dense"), ("low", "sparse"), ("mid", "mixed")]:
        cand = df[(df["vol_bin"].astype(str) == vb) & (df["zero_bin"].astype(str) == zb)][
            ["store_id", "item_id"]
        ].drop_duplicates()
        if len(cand):
            examples.append(cand.iloc[int(rng.integers(0, len(cand)))])
    plot_df = df[df["_eval_split"].isin(["val_es", "val_eval_hold", "test"])]
    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 3.2 * max(1, len(examples))), sharex=False)
    if len(examples) == 1:
        axes = [axes]
    for ax, row in zip(axes, examples):
        s = plot_df[(plot_df["store_id"] == row["store_id"]) & (plot_df["item_id"] == row["item_id"])].sort_values(
            "target_date"
        )
        ax.plot(s["target_date"], s["target_h4"], label="actual", color="black")
        ax.plot(s["target_date"], s["pred_tweedie_clip"], label="tweedie", alpha=0.8)
        ax.fill_between(s["target_date"], s["pred_q50_clip"], s["pred_q90_clip"], alpha=0.2, label="q50–q90")
        ax.set_title(f"{row['store_id']} × {row['item_id']}")
        ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "example_series.png")
    plt.close()


def main() -> None:
    t0 = time.time()
    parquet_path = "data/processed/m5_weekly.parquet"
    reports = _reports_dir()
    models = _models_dir()
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    print("Loading id panel for sampling...")
    panel = load_id_panel(parquet_path)
    selected, sample_meta = stratified_sample(panel, TRAIN_END)
    selected_path = reports / "series_manifest.parquet"
    selected.to_parquet(selected_path, index=False)
    (reports / "sampling_meta.json").write_text(json.dumps(sample_meta, indent=2), encoding="utf-8")
    print(f"Sampled {sample_meta['n_series_sampled']} series across {len(sample_meta['strata'])} strata")

    print("Loading full columns for selected series...")
    df = load_series_frame(parquet_path, selected)
    print(f"Subset frame: {df.shape}")

    print("Building supervised targets (calendar +28d)...")
    df = build_supervised(df, HORIZON_WEEKS)
    df, bounds = assign_splits(df)
    df = add_baselines(df)

    # Feature matrix columns from a train row sample
    X_probe, feature_cols = select_feature_matrix(df.iloc[:5])
    assert_msgs = run_assertions(df, bounds, feature_cols)
    for m in assert_msgs:
        print(m)

    train_df = df[df["split"] == "train"].copy()
    val_es_df = df[df["split"] == "val_es"].copy()
    print(
        f"Rows train={len(train_df)} val_es={len(val_es_df)} "
        f"val_all={bounds.n_val_eval_rows} test={bounds.n_test_rows}"
    )

    X_train, feature_cols = select_feature_matrix(train_df)
    y_train = train_df["target_h4"]
    X_val, _ = select_feature_matrix(val_es_df)
    y_val = val_es_df["target_h4"]
    # Align columns
    X_val = X_val[feature_cols]

    # Persist config
    config_snapshot = {
        "protocol_id": PROTOCOL_ID,
        "horizon_weeks": HORIZON_WEEKS,
        "seed": SEED,
        "train_end": str(TRAIN_END.date()),
        "feature_cols": feature_cols,
        "excluded_features": ["cat_month_avg", "weekly_sales"],
        "excluded_reason": {
            "cat_month_avg": "Fitted on full panel including future/val/test sales",
            "weekly_sales": "Excluded as target_col consistent with historical LightGBM trainer",
        },
        "operational_assumption": (
            "Forecasts issued after end of origin week t; same-week store/dept aggregates retained."
        ),
        "lgbm_params": LGBM_PARAMS,
        "split_bounds": asdict(bounds),
        "sampling": sample_meta,
        "assertions": assert_msgs,
    }
    (reports / "experiment_config.json").write_text(json.dumps(config_snapshot, indent=2), encoding="utf-8")

    timings = {}

    print("Training Tweedie...")
    t1 = time.time()
    params_tw = {**LGBM_PARAMS, "objective": "tweedie", "tweedie_variance_power": 1.2}
    model_tw = train_lgbm(X_train, y_train, X_val, y_val, params_tw)
    timings["train_tweedie_sec"] = time.time() - t1
    joblib.dump(model_tw, models / "lightgbm_tweedie.pkl")

    print("Training quantile 0.5...")
    t1 = time.time()
    params_q50 = {**LGBM_PARAMS, "objective": "quantile", "alpha": 0.5}
    model_q50 = train_lgbm(X_train, y_train, X_val, y_val, params_q50)
    timings["train_q50_sec"] = time.time() - t1
    joblib.dump(model_q50, models / "lightgbm_q50.pkl")

    print("Training quantile 0.9...")
    t1 = time.time()
    params_q90 = {**LGBM_PARAMS, "objective": "quantile", "alpha": 0.9}
    model_q90 = train_lgbm(X_train, y_train, X_val, y_val, params_q90)
    timings["train_q90_sec"] = time.time() - t1
    joblib.dump(model_q90, models / "lightgbm_q90.pkl")

    # Predict on all rows with targets in val/test (+ hold)
    pred_df = df[df["split"].isin(["val_es", "val_eval_hold", "test"])].copy()
    X_pred, _ = select_feature_matrix(pred_df)
    X_pred = X_pred[feature_cols]
    pred_df["pred_tweedie"] = model_tw.predict(X_pred, num_iteration=model_tw.best_iteration_)
    pred_df["pred_q50"] = model_q50.predict(X_pred, num_iteration=model_q50.best_iteration_)
    pred_df["pred_q90"] = model_q90.predict(X_pred, num_iteration=model_q90.best_iteration_)
    for c in ["pred_tweedie", "pred_q50", "pred_q90"]:
        pred_df[f"{c}_clip"] = np.maximum(pred_df[c], 0.0)

    # Assign eval split labels for metrics
    pred_df["_eval_split"] = pred_df["split"].map(
        {"val_es": "val_es", "val_eval_hold": "val_eval_hold", "test": "test"}
    )
    # Combined val for reporting
    pred_val = pred_df[pred_df["split"].isin(["val_es", "val_eval_hold"])].copy()
    pred_val["_eval_split"] = "val"

    metrics = {
        "protocol_id": PROTOCOL_ID,
        "model_best_iterations": {
            "tweedie": int(model_tw.best_iteration_ or model_tw.n_estimators),
            "q50": int(model_q50.best_iteration_ or model_q50.n_estimators),
            "q90": int(model_q90.best_iteration_ or model_q90.n_estimators),
        },
        "val_es": evaluate_split(pred_df, "val_es"),
        "val": evaluate_split(pred_val, "val"),
        "test": evaluate_split(pred_df, "test"),
        "segments_test_volume": segment_eval(pred_df, "test", "vol_bin"),
        "segments_test_zero": segment_eval(pred_df, "test", "zero_bin"),
        "segments_val_volume": segment_eval(pred_val, "val", "vol_bin"),
        "segments_val_zero": segment_eval(pred_val, "val", "zero_bin"),
        "legacy_reference": {
            "note": "Legacy full-panel protocol with known leakage; not directly comparable",
            "rel_mae_p50_vs_naive": 0.879,
            "coverage_p50": 0.566,
            "coverage_p90": 0.893,
            "crossing": 0.0091,
            "mase": 3.87,
        },
    }

    # Save predictions (compact columns)
    keep_cols = [
        "store_id",
        "item_id",
        "week_start_date",
        "target_date",
        "weekly_sales",
        "target_h4",
        "vol_bin",
        "zero_bin",
        "split",
        "pred_naive",
        "pred_seasonal_naive",
        "pred_tweedie",
        "pred_q50",
        "pred_q90",
        "pred_tweedie_clip",
        "pred_q50_clip",
        "pred_q90_clip",
    ]
    pred_path = reports / "predictions.parquet"
    pred_df[keep_cols].to_parquet(pred_path, index=False)

    pd.DataFrame(metrics["segments_test_volume"]).to_csv(reports / "segments_test_volume.csv", index=False)
    pd.DataFrame(metrics["segments_test_zero"]).to_csv(reports / "segments_test_zero.csv", index=False)

    make_plots(pred_df.assign(**{c: pred_df[c] for c in keep_cols if c in pred_df}), metrics, reports / "plots")

    timings["total_sec"] = time.time() - t0
    metrics["timings_sec"] = timings
    metrics["versions"] = {
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "lightgbm": lgb.__version__,
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Human-readable summary table
    summary_rows = []
    for split in ["val", "test"]:
        for model in ["naive", "seasonal_naive", "tweedie_clip", "q50_clip"]:
            pm = metrics[split]["point"][model]
            summary_rows.append({"split": split, "model": model, **pm})
    pd.DataFrame(summary_rows).to_csv(reports / "point_metrics_summary.csv", index=False)

    print(json.dumps({"test_point": metrics["test"]["point"], "timings": timings}, indent=2))
    print(f"Wrote artifacts under {reports} and {models}")


if __name__ == "__main__":
    main()
