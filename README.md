# f1_vwap Returns — EDA Dashboard

Interactive exploratory data analysis dashboard for modelling `f1ret_vwap` (forward 1-day VWAP return) in a cross-sectional equity panel.

## Project structure

```
returns_eda_dashboard/
├── raw_data/               # Raw zip of daily parquet files (not tracked in git)
├── dashboard_data/         # Preprocessed data for the dashboard (not tracked in git)
├── scripts/
│   └── preprocess.py       # One-time data pipeline — generates dashboard_data/
├── dashboard/
│   └── app.py              # Streamlit dashboard
├── EDA_PLAN.md             # Full EDA plan with metric definitions
├── requirements.txt
├── run_preprocess.sh
└── run_dashboard.sh
```

## Setup

```bash
# 1. Clone
git clone https://github.com/xyz256/returns-eda-dashboard.git
cd returns-eda-dashboard

# 2. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Add raw data
# Place FilteredVwaps.zip into raw_data/

# 4. Preprocess (~15–25 min, run once)
python scripts/preprocess.py

# 5. Launch dashboard
streamlit run dashboard/app.py
```

## Dashboard tabs

| Tab | What it shows |
|---|---|
| **Overview** | IC ranking bar chart and summary table across all features |
| **Target Analysis** | Distribution, quantile bands, winsorisation analysis of f1ret_vwap |
| **IC Analysis** | Spearman vs Pearson IC, IC time series, feature × year heatmap |
| **Feature Analysis** | Per-feature distributions, scatter vs target, correlation matrix |
| **Temporal Stability** | Rolling IC, pre/post-2020 regime comparison, annual IC box plots |
| **Market Decomposition** | Equal-weight cumulative return, cross-sectional dispersion, vol regimes |

## Data

- **Source:** `FilteredVwaps.zip` — ~4,840 daily parquet files (2006–2025)
- **Target:** `f1ret_vwap` — forward 1-day VWAP return
- **Features:** historical returns at multiple horizons, volatility, volume, dollar volume, lag-1 VWAP

Raw data and preprocessed dashboard data are excluded from version control (see `.gitignore`).

## EDA Plan

See [`EDA_PLAN.md`](EDA_PLAN.md) for the full analysis plan including metric definitions and equations.
