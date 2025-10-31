# Supply Chain Forecasting & Optimization System

End-to-end pipeline to prepare the M5 dataset (Stage 1), then forecast and optimize inventory in later stages.

## Quick start

1) Python environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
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

## Dataset identifiers (M5)

- `cat_id`: top-level product category (e.g., `FOODS`, `HOBBIES`, `HOUSEHOLD`).
- `dept_id`: subcategory within a category (e.g., `FOODS_1`, `HOBBIES_2`). Each department belongs to exactly one category.
- `item_id`: unique SKU identifier (e.g., `FOODS_1_001`). Each item maps to one `dept_id` and `cat_id`.
- `state_id`: state where a store operates (e.g., `CA`, `TX`, `WI`). Used for SNAP flags.
- `store_id`: specific store code (e.g., `CA_1`, `TX_2`), which implies a `state_id`.

Hierarchy:
- Category (`cat_id`) → Department (`dept_id`) → Item (`item_id`)
- State (`state_id`) → Store (`store_id`)

## Stage 2 - Baseline forecasting (LightGBM)

Train baseline and quantile models:
```bash
python -m src.models.train_lightgbm --config config/model_config.yaml
```

Artifacts:
- Models: `models/lightgbm_baseline.pkl`, `models/lightgbm_p50.pkl`, `models/lightgbm_p90.pkl`
- Reports: `reports/metrics_baseline.json`, `reports/feature_importance.png`, `reports/forecast_baseline.png`

## Config
- `config/data_config.yaml` for dataset and split basics.
- `config/model_config.yaml` for horizon, features, and model params.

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
├── src/
│   ├── data/
│   │   ├── load_m5.py
│   │   └── aggregate_weekly.py
│   ├── features/
│   │   └── build_features.py
│   └── models/
│       ├── train_lightgbm.py
│       └── evaluate_forecast.py
├── requirements.txt
└── README.md
```

## Notes
- Large artifacts and raw data are ignored via `.gitignore`.
 
### Dataset usage
- This project references the M5 Forecasting (Accuracy) dataset hosted on Kaggle. You must accept the competition terms on Kaggle and comply with their license and usage policies. Do not redistribute the raw data in this repository. Place the CSVs locally under `data/raw/` for personal or authorized use only.
