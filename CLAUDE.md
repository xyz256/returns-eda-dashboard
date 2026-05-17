# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Setup (once)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Preprocess raw data (~15–25 min, run once after adding raw_data/FilteredVwaps.zip)
./run_preprocess.sh
# or: source .venv/bin/activate && python scripts/preprocess.py

# Launch dashboard
./run_dashboard.sh
# or: source .venv/bin/activate && streamlit run dashboard/app.py
```

There are no tests or a linter configured.

## Architecture

### Data flow

```
raw_data/FilteredVwaps.zip          (not tracked in git)
        │
        ▼
scripts/preprocess.py               (one-time pipeline, ~15–25 min)
        │
        ▼
dashboard_data/*.parquet + metadata.json   (tracked in git so Streamlit Cloud
        │                                   can serve without re-preprocessing)
        ▼
dashboard/app.py                    (Streamlit app, reads only from dashboard_data/)
```

`dashboard_data/` is committed to git so the dashboard works on Streamlit Cloud without the raw ZIP.

### preprocess.py

Reads ~4,840 daily parquet files from the ZIP using Polars (`read_zip`), then runs eight independent `step_*` functions, each writing one output file to `dashboard_data/`:

| Output file | What it contains |
|---|---|
| `daily_ic.parquet` | Daily cross-sectional Spearman rank IC per feature |
| `daily_pearson_ic.parquet` | Same but Pearson (linear) IC |
| `daily_target_stats.parquet` | Daily mean/std/quantiles/skew/kurt of the target |
| `market_returns.parquet` | Daily equal-weight market return and cross-sectional std |
| `panel_coverage.parquet` | Stocks per day + null counts per column per day |
| `sample_dist.parquet` | 100k-row random sample for distribution plots |
| `feature_corr.parquet` | Pearson correlation matrix on 5% sample |
| `winsor_analysis.parquet` | Outlier fraction at multiple σ thresholds |
| `metadata.json` | Row count, date range, feature list |

IC steps convert from Polars to Pandas because they rely on `groupby` + `np.corrcoef` in a tight loop.

### dashboard/app.py

Pure read-only Streamlit app. All data loading is done via `@st.cache_data` loaders at the top of the file. The `main()` function builds the sidebar date filter and dispatches to six tab renderer functions:

- `tab_overview` — IC ranking bar chart + summary table
- `tab_target` — target distribution, quantile bands, winsorisation
- `tab_ic` — Spearman vs Pearson IC, IC time series, feature×year heatmap
- `tab_features` — feature distributions, scatter vs target, correlation matrix
- `tab_temporal` — rolling IC stability, pre/post-2020 regime comparison, annual IC box plots
- `tab_decomposition` — market return, cross-sectional dispersion, volatility regime table

Most tab functions accept a `dr` (date range tuple) from the sidebar; `tab_features` does not because the sample and correlation data are precomputed globally.

### Key constants

Both `preprocess.py` and `app.py` define the same `FEATURES` list and `TARGET = "f1ret_vwap"`. If features are added or renamed, update both files. `app.py` additionally defines a `LABELS` dict mapping feature keys to human-readable names.

## Data dictionary

Source field names (parquet columns, used throughout `preprocess.py` and all `dashboard_data/` files) mapped to their display labels (`LABELS` dict in `dashboard/app.py`).

| Source field | Display label | Description |
|---|---|---|
| `hret_l252_to_l127` | Hist Ret 252–127d | Historical return 252–127 trading days ago (long-term momentum) |
| `hret_l126_to_l22` | Hist Ret 126–22d | Historical return 126–22 trading days ago (medium momentum) |
| `hret_l21_to_l6` | Hist Ret 21–6d | Historical return 21–6 trading days ago (short momentum) |
| `hret_l5` | Hist Ret 5d | 5-day historical return (short-term reversal signal) |
| `hret_l4` | Hist Ret 4d | 4-day historical return |
| `hret_l3` | Hist Ret 3d | 3-day historical return |
| `hret_l2` | Hist Ret 2d | 2-day historical return |
| `hret_l1` | Hist Ret 1d | 1-day historical return (strongest reversal signal) |
| `hvol` | Hist Volatility | Historical volatility |
| `vol` | Volume | Share volume (right-skewed; consider log transform) |
| `dvol` | Dollar Volume | Dollar volume (right-skewed; consider log transform) |
| `l1vwap` | Lag-1 VWAP | Prior-day VWAP price level |
| `f1ret_vwap` | Fwd 1d VWAP Return | **Target** — forward 1-day VWAP return |

The `lbl()` helper in `app.py` wraps `LABELS.get(f, f)` so any field not in the dict falls back to its raw name.

## Domain context

- **Target:** `f1ret_vwap` — forward 1-day VWAP return for a US equity cross-section (2006–2025, ~4,840 trading days, ~5,000 stocks/day, 23M rows total)
- **IC (Information Coefficient):** Daily Spearman rank correlation of a feature with the next-day return, cross-sectionally. Mean IC, IC std, t-stat, and IR (mean/std) are the primary signal quality metrics.
- **Winsorisation:** Clipping returns at ±kσ to reduce the influence of extreme observations on RMSE-based modelling.
- **Cross-sectional normalisation:** Ranking features within each day to [−0.5, +0.5] removes log-normal skew in volume features and cross-stock scale differences.
