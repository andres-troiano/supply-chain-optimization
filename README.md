# Supply Chain Forecasting & Optimization System

End-to-end pipeline to prepare the M5 dataset (Stage 1), then forecast and optimize inventory in later stages.

## Repo layout
```text
supply-chain/
├── config/
│   └── data_config.yaml
│   └── model_config.yaml
├── data/
│   ├── raw/                 # place M5 CSVs here
│   └── processed/           # parquet + schema outputs
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   └── 02_baseline_forecasting.ipynb
│   └── 03_deep_forecasting.ipynb
├── src/
│   ├── data/
│   │   ├── load_m5.py
│   │   └── aggregate_weekly.py
│   ├── features/
│   │   └── build_features.py
│   └── models/
│       ├── train_lightgbm.py
│       └── evaluate_forecast.py
│   └── optimization/
│       ├── data_interface.py
│       ├── newsvendor.py
│       ├── lp_multi_period.py
│       ├── reporting.py
│       └── run_optimize.py
│       └── train_tft.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Quick start

1) Python environment (default stack: data + LightGBM + PuLP; no deep learning)
```bash
uv sync
source .venv/bin/activate
```
Optional Stage 3 deep-learning extras (Torch / Lightning / pytorch-forecasting):
```bash
uv sync --extra deep
```

2) Data
- Download from Kaggle (M5 Accuracy) and place files in `data/raw/`:
  - `calendar.csv`
  - `sell_prices.csv`
  - `sales_train_validation.csv`
  - (optional) `sales_train_evaluation.csv`
- Kaggle CLI alternative:
```bash
kaggle competitions download -c m5-forecasting-accuracy -p data/raw
unzip -o data/raw/m5-forecasting-accuracy.zip -d data/raw
```

3) Build dataset (ETL)
- Base weekly (no engineered features):
```bash
python -m src.data.aggregate_weekly --config config/data_config.yaml
```
- Full features (lags, rolling, calendar, price):
```bash
python -m src.data.aggregate_weekly --config config/data_config.yaml --with-features
```

Outputs:
- `data/processed/m5_weekly_base.parquet`
- `data/processed/m5_weekly.parquet`
- `data/processed/m5_weekly_schema.json`
- `config/encodings.json`
- Optional HTML report: enable `runtime.generate_profile_report` in `config/data_config.yaml`

## Dataset identifiers (M5)

- `cat_id`: top-level product category (e.g., `FOODS`, `HOBBIES`, `HOUSEHOLD`).
- `dept_id`: subcategory within a category (e.g., `FOODS_1`, `HOBBIES_2`). Each department belongs to exactly one category.
- `item_id`: unique SKU identifier (e.g., `FOODS_1_001`). Each item maps to one `dept_id` and `cat_id`.
- `state_id`: state where a store operates (e.g., `CA`, `TX`, `WI`). Used for SNAP flags.
- `store_id`: specific store code (e.g., `CA_1`, `TX_2`), which implies a `state_id`.

Hierarchy:
- Category (`cat_id`) → Department (`dept_id`) → Item (`item_id`)
- State (`state_id`) → Store (`store_id`)

## ETL Process

Stage 1 prepares a clean, weekly, feature-rich dataset from the raw M5 CSVs.

- Load raw files with memory-friendly dtypes (daily `d_*` columns downcast to `int16`).
- Aggregate daily → weekly without creating a huge daily-long table:
  - Use `calendar.csv` to group days by `wm_yr_wk` and sum each week's daily columns per row (store × item).
  - Attach week-level metadata: week start date and SNAP flags; compute a store-state `snap_flag`.
- Merge weekly average price per `store_id × item_id × wm_yr_wk`.
- Feature engineering (when `--with-features`):
  - Lags of target (`weekly_sales`): 1, 2, 4, 8, 12 weeks.
  - Rolling mean/std (windows 4, 12 weeks).
  - Calendar features: weekofyear, year, month, quarter, sine/cosine encoding for weekofyear.
  - Price features: `price_change_rate`, `is_discounted` vs rolling median price.
  - Categorical encodings to integer IDs for `store_id`, `dept_id`, `cat_id`, `item_id` and save `config/encodings.json`.
- Missing handling: price forward-fill within series, fill missing `weekly_sales` with 0, fill missing event fields with `none`.
- Exports: final parquet + JSON schema; optional profiling HTML report.
- Logging: progress printed at INFO by default; control with `--log-level`.

## Engineered features (Stage 1)

- Lags and rolling stats
  - Target lags: `lag_1`, `lag_2`, `lag_4`, `lag_8`, `lag_12`, `lag_26`, `lag_52`
  - Rolling means/stds: `rolling_mean_{4,12,26,52}`, `rolling_std_{4,12,26,52}`
- Calendar/seasonality
  - `weekofyear`, `year`, `month`, `quarter`, `week_sin`, `week_cos`, `is_weekend`
- Price/promotion
  - `avg_price`, `price_change_rate`, `is_discounted`
  - Interactions: `lag_1_x_price`, `is_discounted_x_lag1`
- Demand activity indicators
  - `is_active` (after first non‑zero), `zero_run_length` (consecutive zeros), `active_ratio_12`
- Group context
  - Department/store rolling means: `dept_roll_mean_{4,12,26,52}`, `store_roll_mean_{4,12,26,52}`
- SNAP and events
  - `snap_flag`, `snap_flag_lag1`, `snap_rolling_4`
  - Event proximity: `is_event_week`, `weeks_since_event`, `weeks_until_event`
- Normalization and cross-series signals
  - Normalized lags: `lag_{k}_norm_{w}` = `lag_k / rolling_mean_w`
  - Cross‑category seasonality: `cat_month_avg` (category×month average sales)
- Encodings
  - Integer IDs saved in `config/encodings.json` for `store_id`, `dept_id`, `cat_id`, `item_id`


## Stage 2 - Baseline forecasting (LightGBM)

Train baseline and quantile models:
```bash
python -m src.models.train_lightgbm --config config/model_config.yaml --log-level INFO
```

Artifacts:
- Models: `models/lightgbm_baseline.pkl`, `models/lightgbm_p50.pkl`, `models/lightgbm_p90.pkl`
- Reports: `reports/metrics_baseline.json`, `reports/feature_importance.png`, `reports/forecast_baseline.png`

## Config
- `config/data_config.yaml` for dataset and split basics.
- `config/model_config.yaml` for horizon, features, and model params.

## Stage 3 - Deep forecasting (TFT)

Train a Temporal Fusion Transformer over all series:
```bash
python -m src.models.train_tft --config config/deep_model_config.yaml --log-level INFO
```

Artifacts:
- Model checkpoint: `models/tft_model.ckpt` (managed by trainer)
- Reports: `reports/metrics_deep.json`, `reports/forecast_deep.png`

Generate plots (evaluation):
```bash
python -m src.models.evaluate_tft --config config/deep_model_config.yaml --log-level INFO
```
Saves to `reports/`: `forecast_deep_pf_*.png`, `forecast_deep_dates_*.png`, `loss_curves_*.png`, `residuals_hist_*.png`.

## Stage 3b - Deep forecasting (DeepAR)

Train a probabilistic DeepAR model over the same dataset/splits used by TFT.
```bash
python -m src.models.train_deepar --config config/deepar_config.yaml --log-level INFO
```

Artifacts:
- Models: `models/<run>/deepar_model-*.ckpt` (best/last) and `models/<run>/deepar_model.pt`
- Logs: `reports/deepar/<run>/metrics.csv`
- Reports: `reports/metrics_deepar.json`, `reports/forecast_deepar.png` (or suffixed with run label)

Evaluate and plot a sample forecast:
```bash
python -m src.models.evaluate_deepar --config config/deepar_config.yaml --log-level INFO
```

Notes:
- Uses the same `TimeSeriesDataSet` construction as TFT for consistent splits and features.
- Produces calibrated quantiles (e.g., P10/P50/P90) for downstream inventory optimization.

## Stage 4 - Inventory Optimization

Prepare config in `config/optimization_config.yaml`, then run:
```bash
# Newsvendor (per-SKU)
python -m src.optimization.run_optimize --mode newsvendor --config config/optimization_config.yaml

# Multi-period LP (capacity/service constraints)
python -m src.optimization.run_optimize --mode lp --config config/optimization_config.yaml
```
What we optimize
- Minimize expected total cost over the horizon: holding cost + shortage (lost-sales) penalty + ordering cost.
- Decision variables are weekly order quantities per `store × item` that drive inventory via balance equations with lead times.

Key constraints
- Inventory balance each period with item-specific lead times (lost-sales or backorder variant).
- Service target: proxy via safety stock from quantiles (e.g., P90−P50) or a fill-rate target.
- Capacity/budget per week (e.g., total purchase spend ≤ budget) and nonnegativity.

Modes
- Newsvendor (single-period): per-SKU order-up-to level chosen by the cost-optimal quantile; quick baseline using forecast quantiles (P50/P90). CLI: `--mode newsvendor`.
- Multi-period LP: deterministic linear program over weeks with order quantities, inventory, and lost sales; uses P50 demand with safety stock from P90−P50 and weekly budget constraints. CLI: `--mode lp`.
- Scenario-based SP (optional): stochastic program using multiple demand scenarios to minimize expected cost under uncertainty. Not enabled by default in the CLI but supported by the design.

Outputs:
- `reports/optimization_summary.json`, `reports/optimization_kpis.csv`
- `reports/cost_vs_service.png`, `reports/optimized_vs_naive.png` (if generated)

## Notes
- Large artifacts and raw data are ignored via `.gitignore`.

## Results - Baseline Model (LightGBM)

A global LightGBM regressor was trained over all `store × item` series using lag, rolling, calendar, and price-based features generated in Stage 1.
Additional advanced features (e.g., activity indicators, price–sales interactions, and event proximity measures) were later introduced to evaluate their impact.

| Metric               | Validation |   Test | Notes                                        |
| :------------------- | ---------: | -----: | :------------------------------------------- |
| RMSE                 |      11.76 |  10.39 | Average deviation ≈ 10–12 units per SKU-week |
| sMAPE (overall)      |     96.6 % | 92.4 % | Inflated by zero-demand weeks                |
| sMAPE (active weeks) |     47.3 % | 46.9 % | Realistic measure of forecast accuracy       |
| Weighted sMAPE       |     40.8 % | 40.2 % | Sales-weighted performance indicator         |
| MASE                 |       3.87 |   3.87 | ≈ 4× naive lag-1 benchmark                   |
| MASE (active)        |       4.08 |   3.92 | Comparable for active SKUs                   |

### Key Findings

* The LightGBM baseline achieves stable generalization across validation and test sets, no signs of overfitting.
* Weighted sMAPE ≈ 40 % and MASE ≈ 4 indicate that the model captures short-term dynamics but leaves room for improvement in long-range and event-driven patterns.
* Feature engineering enhancements (long-term lags, activity ratios, price interactions, event/SNAP proximity) slightly improved MASE (≈ –3 %) and weighted sMAPE (≈ –0.3 pp), confirming robustness but showing the baseline is already feature-saturated.
* Performance plateaus suggest that further gains will require temporal deep-learning models (Stage 3 - Temporal Fusion Transformer / N-BEATS) to capture nonlinear cross-series dependencies and long-term seasonality.

### Next Steps

- Train TFT end-to-end on GPU (full dataset) and verify artifacts: loss curves, sample forecasts, and best/last checkpoints recorded in `reports/metrics_deep.json` (with `run_label`).
- Stabilize and train DeepAR: keep fixed encoder lengths, set `drop_last=True`, handle irregular weekly series (ffill numerics only), tune batch size if needed; export `reports/metrics_deepar.json` and forecast plots.
- Wire forecasts into Stage 4: use P50/P90 from LightGBM/TFT/DeepAR in Newsvendor and LP runs; produce `optimization_kpis.csv` and cost–service plots.
 
### Dataset usage
- This project references the M5 Forecasting (Accuracy) dataset hosted on Kaggle. You must accept the competition terms on Kaggle and comply with their license and usage policies. Do not redistribute the raw data in this repository. Place the CSVs locally under `data/raw/` for personal or authorized use only.
