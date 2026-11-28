# Supply Chain Forecasting & Optimization

Retail demand forecasting and inventory optimization on the [M5 Walmart dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy). Global LightGBM models produce point and quantile forecasts that feed two decision layers:

1. **Single-period probabilistic decisions** — P50/P90 forecasts evaluated in a newsvendor model against observed sales.
2. **Multi-period replenishment planning** — conditional-mean forecasts drive deterministic LP and MILP inventory programs with lead times, budgets, case packs, and fixed ordering costs.

### Technical contributions

- Weekly panel construction for **30,490** item–store series (**~8.35M** observations).
- Global LightGBM forecasting (Tweedie mean; P50/P90 quantiles) with leakage-controlled temporal validation.
- Feature-availability and objective-aligned early-stopping diagnosis, with a reserved later holdout.
- Forecast-to-decision newsvendor evaluation under asymmetric inventory costs.
- Multi-period lost-sales LP and MILP with case packs, order activation, and fixed charges.
- Certainty-equivalent forecast → LP/MILP planning on a frozen 24-series example.

### Selected results

| Result | Scope |
|--------|-------|
| 30,490 series, 8.35M weekly observations | Full processed panel |
| **9.4%** lower Q50 MAE than persistence | Later holdout (1,200 series) |
| **13.6%** / **3.8%** lower synthetic newsvendor cost than historical empirical P90 | Original test / later holdout |
| LP/MILP planning solved to optimality | 24 series × 4 weeks |

Forecasting and newsvendor metrics below refer to a stratified **1,200-series** benchmark unless noted. Synthetic decision costs are experimental objective values, not retailer savings.

---

## Dataset and feature engineering

### Source data

[M5 Forecasting — Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy). Accept the competition terms on Kaggle; do not redistribute the raw files through this repository.

Required under `data/raw/`: `calendar.csv`, `sell_prices.csv`, `sales_train_validation.csv`.

```bash
kaggle competitions download -c m5-forecasting-accuracy -p data/raw
unzip -o data/raw/m5-forecasting-accuracy.zip -d data/raw
```

### Processed weekly panel

| Property | Value |
|----------|------:|
| Item–store series | 30,490 |
| Weekly observations | 8,354,260 |
| Weeks per series | 274 |
| Zero-sales share | ~40% |
| Feature columns | 76 |

Observed weekly sales serve as a **proxy for demand**; latent demand during stockouts is not reconstructed.

Features include calendar and SNAP indicators, prices, categorical identifiers, lagged sales, rolling statistics, intermittency indicators (`zero_run_length`, `active_ratio_12`), and department/store aggregates. Forecasting models exclude `cat_month_avg` (full-panel target leakage).

| Scope | Size | Role |
|-------|-----:|------|
| Full processed panel | 30,490 series | Feature store |
| Forecasting / newsvendor benchmark | 1,200 stratified series | Model evaluation |
| Integrated planning | 24 series × 4 weeks | LP/MILP demo |

---

## System architecture

```mermaid
flowchart TD
  M5[M5 retail sales data] --> ETL[Weekly aggregation and feature engineering]
  ETL --> LGBM[Global LightGBM forecasting]

  LGBM --> QF[Quantile forecasts P50 / P90, h = 4]
  QF --> NV[Newsvendor decisions]
  NV --> ECO[Retrospective economic evaluation]

  LGBM --> MF[Conditional mean forecasts h = 1,2,3,4]
  MF --> OPT[Deterministic multi-period LP / MILP]
  SYN[Synthetic operational parameters] --> OPT
  OPT --> PLAN[Replenishment plans]
```

---

## Demand forecasting

Global LightGBM models trained across item–store series:

- **Tweedie** objective for conditional means; **quantile regression** for P50 and P90.
- **Direct multi-horizon** targets: at origin \(t\), predict \(y(t+h)\) for \(h \in \{1,2,3,4\}\) via calendar offsets.
- Features available at the forecast origin only, with temporal validation under label-availability constraints (train / early-stopping / test embargoes).
- Baselines: **persistence** \(\hat y(t+h)=y(t)\) and **seasonal naïve**, with evaluation by volume and intermittency strata.

TFT and DeepAR were explored experimentally; the benchmark and planning pipeline use LightGBM.

### Feature availability and early stopping

A controlled sensitivity experiment compared the base protocol to variants that:

1. Include **sales at the forecast origin** \(y(t)\) under the end-of-week information assumption.
2. Use **objective-aligned early stopping** for quantile models (pinball metric only).

The original test window became exploratory after this design; a later holdout (origins after the last original test target) was reserved for subsequent evaluation.

| Metric | Original test (exploratory) | Later holdout |
|--------|----------------------------:|--------------:|
| Q50 RelMAE vs persistence | 0.961 (−3.9% MAE) | 0.906 (**−9.4%** MAE) |
| Q90 pinball vs base protocol | −31.3% | −23.3% |
| P90 coverage (≤) | 0.882 | 0.891 |

Accuracy and calibration vary across demand segments.

### Multi-horizon Tweedie

Four direct Tweedie models produce \(E[y(t+h)\mid t]\) for planning. RelMAE is versus horizon-matched persistence.

| \(h\) | MAE (test) | RelMAE (test) | MAE (holdout) | RelMAE (holdout) |
|------:|-----------:|--------------:|--------------:|-----------------:|
| 1 | 3.88 | 0.891 | 3.90 | 0.900 |
| 2 | 4.49 | 0.911 | 4.41 | 0.878 |
| 3 | 4.93 | 0.963 | 4.67 | 0.897 |
| 4 | 5.35 | 1.016 | 5.00 | 0.954 |

Error grows with horizon; h=4 on the original test window does not beat persistence.

---

## Single-period forecast-to-decision evaluation

For each series and origin, choose stocking quantity \(Q\) for demand in week \(t+4\):

$$
C(Q,D)=c_o\max(Q-D,0)+c_u\max(D-Q,0)
$$

Critical fractile:

$$
\tau=\frac{c_u}{c_u+c_o}
$$

| Parameter | Value |
|-----------|------:|
| Overage \(c_o\) | 1 |
| Underage \(c_u\) | 9 |
| \(\tau\) | 0.9 → **P90** |

Costs are synthetic. Decisions are independent across origins (no inventory carryover). Demand is proxied by observed weekly sales.

Under these cost assumptions, the newsvendor objective equals ten times the P90 pinball loss, directly connecting probabilistic forecast quality to the decision objective.

### Results (19,200 observations)

| Policy | Mean cost (test) | Mean cost (holdout) | Fill rate (test) | Fill rate (holdout) |
|--------|-----------------:|--------------------:|-----------------:|--------------------:|
| Persistence | 27.13 | 24.40 | 0.750 | 0.761 |
| Historical empirical P90 | 17.32 | 14.50 | 0.916 | 0.944 |
| LightGBM P50 | 31.81 | 27.08 | 0.695 | 0.721 |
| **LightGBM P90** | **14.96** | **13.94** | 0.926 | 0.936 |

LightGBM P90 reduces synthetic decision cost by **44.9%** / **42.8%** versus persistence and by **13.6%** / **3.8%** versus empirical P90 (test / holdout). Empirical P90 remains a strong economically aligned baseline; under \(\tau=0.9\), P50 is worse than persistence.

---

## Multi-period inventory optimization

### Lost-sales LP

Multi-SKU finite-horizon LP with inventory balance (lost sales, not backorders), item-specific lead times, initial inventory and pipeline receipts, shared purchasing budgets, and prohibition of orders that cannot arrive within the horizon.

$$
\min \sum_{i,t}\big(c_i q_{i,t}+h_i I_{i,t}+p_i L_{i,t}\big)
$$

$$
I_{i,t}=I_{i,t-1}+A_{i,t}-D_{i,t}+L_{i,t},\qquad 0\le L_{i,t}\le D_{i,t}
$$

$$
\sum_i c_i q_{i,t}\le B_t
$$

\(A_{i,t}\) aggregates arrivals from current/previous orders and pipeline receipts under lead time \(\ell_i\). Fill-rate metrics are descriptive post-solve outputs under deterministic demand.

### MILP with case packs and fixed charges

Integer case counts \(n_{i,t}\in\mathbb{Z}_{\ge 0}\) and binary activations \(z_{i,t}\in\{0,1\}\):

$$
\min \sum_{i,t}\big(c_i q_{i,t}+K_i z_{i,t}+h_i I_{i,t}+p_i L_{i,t}\big)
$$

$$
q_{i,t}=b_i\,n_{i,t}
$$

$$
z_{i,t}\le n_{i,t}\le U_{i,t}\,z_{i,t},\qquad U_{i,t}=\Big\lfloor\frac{B_t}{c_i b_i}\Big\rfloor
$$

The purchasing budget constrains variable purchasing expenditure \(\sum_i c_i q_{i,t}\); fixed ordering costs \(K_i z_{i,t}\) enter the objective only. An explicit continuous relaxation uses the same integer-derived bounds \(U_{i,t}\). Naive rounding of an LP plan can violate budgets; case packs and fixed charges also create consolidation incentives absent from the continuous model.

The relaxation provides a lower bound on the MILP objective. Integer procurement constraints restrict the feasible decision space, so a higher MILP objective reflects a tighter operational model rather than weaker optimization. The original LP (no packs or fixed charges) has a different cost structure and is not an integrality-gap baseline.

---

## Integrated forecast-to-planning

Four direct Tweedie models issue forecasts from a common origin (`2014-09-20`) for **24** stratified item–store series over **four** weekly periods. Synthetic parameters supply heterogeneous case packs and lead times, costs, initial inventory, pipeline receipts, and shared budgets. Planning is certainty-equivalent: predicted conditional means are treated as deterministic demand.

All three formulations solved to **optimality** on the reported instance:

| Metric | Original LP | MILP relaxation | MILP |
|--------|------------:|----------------:|-----:|
| Objective | 1625.69 | 1636.06 | 1757.68 |
| Planned fill rate | 87.3% | 87.5% | 85.3% |
| Solve runtime (s) | 0.06 | 0.03 | 97.5 |

Relative integrality gap (relaxation vs MILP):

$$
\frac{\mathrm{obj}(\mathrm{MILP})-\mathrm{obj}(\mathrm{relaxation})}{\mathrm{obj}(\mathrm{MILP})}\approx 6.9\%
$$

Planning KPIs are forecast-conditional under synthetic operational inputs.

---

## Reproducibility

**Environment:** Python 3.11, [uv](https://github.com/astral-sh/uv) with `uv.lock`.

```bash
uv sync
uv sync --extra dev          # pytest
# uv sync --extra deep       # optional Torch / TFT stack
```

### Repository structure

```text
supply-chain-optimization/
├── config/
├── data/                 # gitignored: raw + processed
├── notebooks/
├── scripts/              # LP/MILP examples + integrated planning
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── optimization/
├── tests/
├── models/               # gitignored
├── reports/              # gitignored
├── pyproject.toml
├── uv.lock
└── README.md
```

`data/`, `models/`, and `reports/` are gitignored; a fresh clone needs the M5 download and the pipeline stages below.

### Reproduction commands

Stages depend on prior artifacts.

```bash
# 1. Weekly panel
uv run --locked python -m src.data.aggregate_weekly --config config/data_config.yaml
uv run --locked python -m src.data.aggregate_weekly --config config/data_config.yaml --with-features

# 2. Forecasting benchmark + sensitivity
uv run --locked python -m src.models.run_m1_benchmark
uv run --locked python -m src.models.run_m1_1_sensitivity

# 3. Newsvendor evaluation
uv run --locked python src/optimization/run_m3_newsvendor_backtest.py

# 4. LP / MILP illustrative examples
uv run --locked python scripts/run_m2_illustrative_example.py
uv run --locked python scripts/run_m4_1_discrete_inventory_example.py

# 5. Multi-horizon forecasts + integrated planning
uv run --locked python -m src.models.run_m4_2_multi_horizon
uv run --locked python scripts/run_m4_2_forecast_planning.py

# 6. Tests (42: LP + MILP + forecast→planning)
uv run --locked --extra dev pytest \
  tests/test_lp_lost_sales.py \
  tests/test_milp_discrete_inventory.py \
  tests/test_m4_2_forecast_planning.py -q
```

---

## Limitations and future directions

- Observed sales are an imperfect proxy for latent demand under stockouts.
- Forecasting evaluation uses a stratified subset of the full panel; accuracy and calibration vary by segment.
- Operational inventory parameters are synthetic.
- Multi-period planning is certainty-equivalent; KPIs are forecast-conditional.

Natural extensions include rolling-horizon policy evaluation on realized demand, scenario-based stochastic optimization, hierarchical forecasting with reconciliation, and constrained demand allocation.
