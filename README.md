# Supply Chain Forecasting & Optimization System

End-to-end pipeline to prepare the M5 dataset (Stage 1), then forecast and optimize inventory in later stages.

## Quick start

1) Python environment
```bash
actiondir="/home/andres/Documents/supply-chain"
cd "$actiondir"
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

3) Build dataset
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

## Config
Edit `config/data_config.yaml` to adjust paths, lag windows, and split settings.

## Repo layout
```text
supply-chain/
├── config/
│   └── data_config.yaml
├── data/
│   ├── raw/                 # place M5 CSVs here
│   └── processed/           # parquet + schema outputs
├── notebooks/
│   └── 01_data_preparation.ipynb
├── src/
│   ├── data/
│   │   ├── load_m5.py
│   │   └── aggregate_weekly.py
│   └── features/
│       └── build_features.py
├── requirements.txt
└── README.md
```

## Notes
- Large artifacts and raw data are ignored via `.gitignore`.
 
### Dataset usage
- This project references the M5 Forecasting (Accuracy) dataset hosted on Kaggle. You must accept the competition terms on Kaggle and comply with their license and usage policies. Do not redistribute the raw data in this repository. Place the CSVs locally under `data/raw/` for personal or authorized use only.
