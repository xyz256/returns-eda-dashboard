# EDA Plan — `f1ret_vwap` Return Modelling

**Target:** `f1ret_vwap` — forward 1-day VWAP return  
**Data:** ~4,840 daily parquet files, ~5,000 stocks/day, columns include historical returns, volume, volatility, and price-level features.  
**Current model:** XGBoost trained on 2022–2024, tested Jan–Apr 2025. R² ≈ 0 (−0.01 to +0.003).

---

## 1. Target Characterisation
**Goal:** Understand what you're predicting before touching features.

- Distribution: histogram + Q-Q plot of `f1ret_vwap` — check skewness, kurtosis, fat tails
- Winsorisation threshold: what % of rows are outside ±3σ / ±5σ? (extreme returns dominate RMSE and obscure real signal)
- Cross-sectional mean return per day (plot over time) — captures market drift / beta contamination
- Cross-sectional std per day — is volatility clustering present?
- Autocorrelation of `f1ret_vwap` at lag 1, 5, 21 — how much serial predictability exists at all?

---

## 2. Panel Balance & Data Quality
**Goal:** Catch structural issues early.

- Stocks per trading day — is coverage stable or sparse in early years (2006–2012)?
- Days per stock (`permno`) — how many stocks have full vs. short history?
- Missing value heatmap across all columns by year
- Verify no `f1ret_vwap` is computable for the last trading day (look-ahead check)
- Check `f1date` vs `date` alignment — confirm the forward date join is correct

---

## 3. Feature Signal Quality — IC Analysis
**Goal:** Rank features by actual predictive value before modelling.

For each feature in `FEATURES_BASE`, compute daily cross-sectional **rank IC** (Spearman correlation with `f1ret_vwap`):

| Metric | What it tells you |
|---|---|
| Mean IC | Average signal strength |
| IC std | Consistency |
| IC t-stat = mean/std × √T | Statistical significance |
| IC IR = mean IC / std IC | Risk-adjusted signal quality |

- Plot IC time series per feature — look for regime breaks (pre/post 2020?)
- Identify which `hret_lN` lags carry the most signal and which are noise
- Check if `dvol` / `vol` / `l1vwap` have IC or are just noise proxies

---

## 4. Feature Distributions & Outlier Analysis
**Goal:** Determine if raw features need transformation before modelling.

- Distribution plots for each feature — are `dvol`, `vol`, `l1vwap` log-normal? (they likely are)
- Fraction of extreme values per feature (|z| > 3, > 5)
- Correlation matrix of all features — check multicollinearity between `hret_lN` lags
- Cross-feature scatter vs target for top-IC features

---

## 5. Cross-Sectional Normalisation Experiment
**Goal:** Test if ranking features cross-sectionally improves signal quality (common in equity factor models).

- Compare Pearson IC (raw linear correlation) vs Spearman IC (rank correlation) per feature
- If Spearman >> Pearson: relationship is real but contaminated by outliers
- Rank-normalise features to [−0.5, +0.5] per date and compare model IC vs raw features
- This also corrects the log-normal skew in `dvol`/`vol` automatically

---

## 6. Temporal Stability Analysis
**Goal:** Check if the signal is consistent across regimes.

- Rolling 63-day IC for top features — identify periods of signal decay
- Year-by-year IC breakdown (2006 → 2025) — the model trained on 2022–2024 may be in a different regime
- Pre-2020 vs post-2020 mean IC comparison per feature
- IC box plots by year for key features

---

## 7. Target Decomposition
**Goal:** Understand how much of `f1ret_vwap` is market-level vs idiosyncratic.

- Cross-sectional mean return per day = equal-weight market return
- Plot cumulative market return over full history
- Cross-sectional std = dispersion (opportunity set for stock-picking)
- High-dispersion periods = more predictability potential

---

## 8. Feature Engineering Candidates (informed by EDA)
Surface these after steps 1–7 confirm what is missing:

| Candidate | Motivation |
|---|---|
| `log(dvol)`, `log(vol)` | Corrects right skew of volume features |
| Cross-sectional rank of each `hret_lN` | Removes cross-stock scale differences |
| `hret_l1 × hvol` | Short-term reversals amplified by high vol |
| `dvol / advol` ratio | Relative volume vs average (volume surprise) |
| `vwap / c` ratio | VWAP vs close — intraday price pressure |

---

## Priority Order (Given Current R² ≈ 0)

1. **IC analysis** (§3) — confirm whether any feature has real signal at all
2. **Target outlier analysis** (§1) — extreme returns may dominate RMSE without adding signal
3. **Cross-sectional normalisation** (§5) — often a free 20–30% IC improvement in equity panels
4. **Temporal stability** (§6) — the 2022–2024 training window may have a different signal regime than Jan–Apr 2025

---

## Feature Reference

| Feature | Description |
|---|---|
| `hret_l252_to_l127` | Historical return, 252–127 days ago (long-term momentum) |
| `hret_l126_to_l22` | Historical return, 126–22 days ago (medium momentum) |
| `hret_l21_to_l6` | Historical return, 21–6 days ago (short momentum) |
| `hret_l5` … `hret_l1` | 5-day to 1-day historical returns (reversal signals) |
| `hvol` | Historical volatility |
| `vol` | Share volume |
| `dvol` | Dollar volume |
| `l1vwap` | Lag-1 VWAP price level |
| `f1ret_vwap` | **TARGET** — forward 1-day VWAP return |
