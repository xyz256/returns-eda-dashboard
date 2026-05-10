#!/usr/bin/env python3
"""
Preprocess raw VWAP data from ZIP into dashboard-ready parquet files.
Run once before launching the dashboard (~15-25 min for full dataset):

    cd returns_eda_dashboard
    source .venv/bin/activate
    python scripts/preprocess.py
"""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
RAW_ZIP = ROOT / "raw_data" / "FilteredVwaps.zip"
OUT = ROOT / "dashboard_data"
OUT.mkdir(exist_ok=True)

FEATURES = [
    "hret_l252_to_l127", "hret_l126_to_l22", "hret_l21_to_l6",
    "hret_l5", "hret_l4", "hret_l3", "hret_l2", "hret_l1",
    "hvol", "vol", "dvol", "l1vwap",
]
TARGET = "f1ret_vwap"
COLS = ["date"] + FEATURES + [TARGET]


# ── Data loading ───────────────────────────────────────────────────────────────

def read_zip(zip_path: Path) -> pl.DataFrame:
    dfs = []
    with zipfile.ZipFile(zip_path) as zf:
        pq_files = sorted(f for f in zf.namelist() if f.endswith(".parquet"))
        print(f"Found {len(pq_files)} parquet files in zip")
        for i, name in enumerate(pq_files):
            with zf.open(name) as fh:
                df = pd.read_parquet(io.BytesIO(fh.read()), columns=COLS)
                dfs.append(pl.from_pandas(df))
            if (i + 1) % 500 == 0:
                print(f"  read {i+1}/{len(pq_files)}")
    print("Concatenating...")
    combined = pl.concat(dfs, how="vertical_relaxed")
    return combined.with_columns(pl.col("date").cast(pl.Date))


# ── Preprocessing steps ────────────────────────────────────────────────────────

def step_target_stats(df: pl.DataFrame) -> None:
    print("→ daily target stats")
    out = (
        df.lazy()
        .group_by("date")
        .agg([
            pl.len().alias("n_stocks"),
            pl.col(TARGET).mean().alias("mean"),
            pl.col(TARGET).std().alias("std"),
            pl.col(TARGET).quantile(0.01).alias("p1"),
            pl.col(TARGET).quantile(0.05).alias("p5"),
            pl.col(TARGET).quantile(0.25).alias("p25"),
            pl.col(TARGET).median().alias("p50"),
            pl.col(TARGET).quantile(0.75).alias("p75"),
            pl.col(TARGET).quantile(0.95).alias("p95"),
            pl.col(TARGET).quantile(0.99).alias("p99"),
            pl.col(TARGET).skew().alias("skew"),
            pl.col(TARGET).kurtosis().alias("kurt"),
        ])
        .sort("date")
        .collect()
    )
    out.write_parquet(OUT / "daily_target_stats.parquet")
    print(f"   {len(out)} rows saved")


def _pearson_corr_manual(g: pd.DataFrame, col_a: str, col_b: str) -> float:
    a, b = g[col_a].values, g[col_b].values
    if len(a) < 5:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def step_daily_ic(pdf: pd.DataFrame) -> None:
    """Spearman IC = Pearson corr of within-date ranks."""
    print("→ daily Spearman IC")
    ic_dict = {"date": []}
    for f in FEATURES:
        ic_dict[f] = []

    for date, grp in pdf.groupby("date"):
        ic_dict["date"].append(date)
        valid_target = grp[TARGET].notna()
        for f in FEATURES:
            sub = grp.loc[valid_target & grp[f].notna(), [f, TARGET]]
            if len(sub) < 10:
                ic_dict[f].append(np.nan)
                continue
            rf = sub[f].rank(method="average").values
            rt = sub[TARGET].rank(method="average").values
            ic_dict[f].append(float(np.corrcoef(rf, rt)[0, 1]))

    ic_df = pd.DataFrame(ic_dict).sort_values("date").reset_index(drop=True)
    pl.from_pandas(ic_df).write_parquet(OUT / "daily_ic.parquet")
    print(f"   {len(ic_df)} rows saved")


def step_pearson_ic(pdf: pd.DataFrame) -> None:
    """Raw Pearson IC — sensitive to outliers; compare with Spearman."""
    print("→ daily Pearson IC")
    ic_dict = {"date": []}
    for f in FEATURES:
        ic_dict[f] = []

    for date, grp in pdf.groupby("date"):
        ic_dict["date"].append(date)
        valid_target = grp[TARGET].notna()
        for f in FEATURES:
            sub = grp.loc[valid_target & grp[f].notna(), [f, TARGET]]
            if len(sub) < 10:
                ic_dict[f].append(np.nan)
                continue
            ic_dict[f].append(float(np.corrcoef(sub[f].values, sub[TARGET].values)[0, 1]))

    ic_df = pd.DataFrame(ic_dict).sort_values("date").reset_index(drop=True)
    pl.from_pandas(ic_df).write_parquet(OUT / "daily_pearson_ic.parquet")
    print(f"   {len(ic_df)} rows saved")


def step_feature_corr(df: pl.DataFrame) -> None:
    print("→ feature correlation matrix (5% sample)")
    sample = df.sample(fraction=0.05, seed=42).select(FEATURES + [TARGET]).to_pandas()
    corr = sample.corr()
    pl.from_pandas(corr.reset_index(names="feature")).write_parquet(OUT / "feature_corr.parquet")
    print("   saved")


def step_coverage(df: pl.DataFrame) -> None:
    print("→ panel coverage")
    cov = (
        df.lazy()
        .with_columns(pl.col("date").dt.year().alias("year"))
        .group_by(["date", "year"])
        .agg([
            pl.len().alias("n_stocks"),
            *[pl.col(c).null_count().alias(f"null_{c}") for c in FEATURES + [TARGET]],
        ])
        .sort("date")
        .collect()
    )
    cov.write_parquet(OUT / "panel_coverage.parquet")
    print(f"   {len(cov)} rows saved")


def step_sample(df: pl.DataFrame) -> None:
    print("→ distribution sample (100k rows)")
    s = df.sample(n=min(100_000, len(df)), seed=42).select(FEATURES + [TARGET, "date"])
    s.write_parquet(OUT / "sample_dist.parquet")
    print(f"   {len(s)} rows saved")


def step_winsor(df: pl.DataFrame) -> None:
    print("→ winsorisation analysis")
    vals = df.select(TARGET).drop_nulls().to_series().to_numpy()
    mu, sigma = vals.mean(), vals.std()
    rows = []
    for k in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]:
        lo, hi = mu - k * sigma, mu + k * sigma
        rows.append({
            "sigma": k,
            "frac_outliers": float(((vals < lo) | (vals > hi)).mean()),
            "lo": lo, "hi": hi,
        })
    pd.DataFrame(rows).to_parquet(OUT / "winsor_analysis.parquet", index=False)
    print("   saved")


def step_market(df: pl.DataFrame) -> None:
    print("→ market returns")
    mkt = (
        df.lazy()
        .group_by("date")
        .agg([
            pl.col(TARGET).mean().alias("market_return"),
            pl.col(TARGET).std().alias("cs_std"),
        ])
        .sort("date")
        .collect()
    )
    mkt.write_parquet(OUT / "market_returns.parquet")
    print(f"   {len(mkt)} rows saved")


def step_metadata(df: pl.DataFrame) -> None:
    print("→ metadata")
    dates = df.select("date").to_series()
    meta = {
        "n_rows": len(df),
        "n_dates": df.select("date").n_unique(),
        "date_start": str(dates.min()),
        "date_end": str(dates.max()),
        "features": FEATURES,
        "target": TARGET,
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("   saved")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"Reading: {RAW_ZIP}\n")
    df = read_zip(RAW_ZIP)
    print(f"Total rows: {len(df):,}\n")

    step_target_stats(df)
    step_feature_corr(df)
    step_coverage(df)
    step_sample(df)
    step_winsor(df)
    step_market(df)
    step_metadata(df)

    # IC steps use pandas for compatibility
    print("Converting to pandas for IC computation...")
    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])

    step_daily_ic(pdf)
    step_pearson_ic(pdf)

    print("\n✓ Preprocessing complete!")
    print(f"  Output: {OUT}/")
    print("\nNow launch the dashboard:")
    print("  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
