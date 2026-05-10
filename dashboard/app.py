"""
f1_vwap Returns — Interactive EDA Dashboard
Run: streamlit run dashboard/app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Config ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="f1_vwap EDA",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dashboard_data"

FEATURES = [
    "hret_l252_to_l127", "hret_l126_to_l22", "hret_l21_to_l6",
    "hret_l5", "hret_l4", "hret_l3", "hret_l2", "hret_l1",
    "hvol", "vol", "dvol", "l1vwap",
]
LABELS = {
    "hret_l252_to_l127": "Hist Ret 252–127d",
    "hret_l126_to_l22":  "Hist Ret 126–22d",
    "hret_l21_to_l6":    "Hist Ret 21–6d",
    "hret_l5":           "Hist Ret 5d",
    "hret_l4":           "Hist Ret 4d",
    "hret_l3":           "Hist Ret 3d",
    "hret_l2":           "Hist Ret 2d",
    "hret_l1":           "Hist Ret 1d",
    "hvol":              "Hist Volatility",
    "vol":               "Volume",
    "dvol":              "Dollar Volume",
    "l1vwap":            "Lag-1 VWAP",
    "f1ret_vwap":        "Fwd 1d VWAP Return",
}
TARGET = "f1ret_vwap"

REQUIRED_FILES = [
    "metadata.json", "daily_target_stats.parquet", "daily_ic.parquet",
    "daily_pearson_ic.parquet", "sample_dist.parquet", "panel_coverage.parquet",
    "feature_corr.parquet", "winsor_analysis.parquet", "market_returns.parquet",
]


# ── Data loaders (cached) ──────────────────────────────────────────────────────

@st.cache_data
def load_meta() -> dict:
    p = DATA / "metadata.json"
    return json.loads(p.read_text()) if p.exists() else {}

@st.cache_data
def load_target_stats() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "daily_target_stats.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data
def load_ic(pearson: bool = False) -> pd.DataFrame:
    fname = "daily_pearson_ic.parquet" if pearson else "daily_ic.parquet"
    df = pd.read_parquet(DATA / fname)
    df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data
def load_sample() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "sample_dist.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data
def load_coverage() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "panel_coverage.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data
def load_corr() -> pd.DataFrame:
    return pd.read_parquet(DATA / "feature_corr.parquet")

@st.cache_data
def load_winsor() -> pd.DataFrame:
    return pd.read_parquet(DATA / "winsor_analysis.parquet")

@st.cache_data
def load_market() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "market_returns.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


# ── Helpers ────────────────────────────────────────────────────────────────────

def lbl(f: str) -> str:
    return LABELS.get(f, f)

def date_filter(df: pd.DataFrame, date_range) -> pd.DataFrame:
    lo = pd.Timestamp(date_range[0])
    hi = pd.Timestamp(date_range[1])
    return df[(df["date"] >= lo) & (df["date"] <= hi)].copy()

def ic_summary(ic_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FEATURES:
        col = ic_df[f].dropna()
        mu = col.mean()
        sd = col.std()
        n  = len(col)
        rows.append({
            "Feature":    lbl(f),
            "Mean IC":    round(mu, 4),
            "IC Std":     round(sd, 4),
            "t-stat":     round(mu / (sd / n**0.5), 2) if sd > 0 else 0,
            "IR":         round(mu / sd, 3) if sd > 0 else 0,
            "% Positive": round((col > 0).mean() * 100, 1),
        })
    return (
        pd.DataFrame(rows)
        .assign(abs_ic=lambda d: d["Mean IC"].abs())
        .sort_values("abs_ic", ascending=False)
        .drop(columns="abs_ic")
    )

def desc(text: str, eq: str = None) -> None:
    """Render a small chart description with an optional collapsible formula."""
    st.caption(text)
    if eq:
        with st.expander("📐 Formula", expanded=False):
            st.latex(eq)


# ── Tab renderers ──────────────────────────────────────────────────────────────

def tab_overview(meta: dict, ic_df: pd.DataFrame, dr) -> None:
    filtered_ic    = date_filter(ic_df, dr)
    filtered_stats = date_filter(load_target_stats(), dr)
    n_days         = len(filtered_ic)
    n_rows         = int(filtered_stats["n_stocks"].sum())
    start          = pd.Timestamp(dr[0]).strftime("%Y-%m-%d")
    end            = pd.Timestamp(dr[1]).strftime("%Y-%m-%d")

    cols = st.columns(5)
    cols[0].metric(
        "Trading Days (filtered)", f"{n_days:,}",
        help="Number of unique trading dates within the selected date range.",
    )
    cols[1].metric(
        "Total Rows (filtered)", f"{n_rows / 1e6:.2f}M",
        help="Sum of stock-day observations across all filtered dates: Σ n_stocks(t).",
    )
    cols[2].metric(
        "Features", len(FEATURES),
        help="Number of input features available for cross-sectional modelling.",
    )
    cols[3].metric(
        "Date Start", start,
        help="Start of the active date filter.",
    )
    cols[4].metric(
        "Date End", end,
        help="End of the active date filter.",
    )

    st.markdown("---")
    summary = ic_summary(filtered_ic)
    sorted_asc = summary.sort_values("Mean IC", key=abs, ascending=True)

    desc(
        "Each bar is the mean daily Spearman rank IC of a feature against **f1ret_vwap**, "
        "averaged over all trading days in the selected range. "
        "Error bars show ±1 standard deviation of the daily IC distribution. "
        "Features are sorted by absolute mean IC — larger bars (in either direction) indicate stronger signal.",
        r"\bar{IC}_f = \frac{1}{T}\sum_{t=1}^{T} IC_{f,t}, "
        r"\quad IC_{f,t} = \rho_s\!\left(\,\mathrm{rank}(X_{f,t}),\; \mathrm{rank}(y_t)\right)",
    )
    fig = px.bar(
        sorted_asc, x="Mean IC", y="Feature", orientation="h",
        color="Mean IC", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
        title=f"Feature Signal Ranking — Mean Daily Spearman IC ({start} → {end})",
        error_x="IC Std",
    )
    fig.update_layout(height=420, coloraxis_showscale=False, margin=dict(l=0))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("IC Summary Table")
    desc(
        "Statistics derived from the full daily IC time series for the selected period. "
        "**Mean IC**: average signal strength. "
        "**IC Std**: day-to-day consistency (lower = more stable). "
        "**t-stat**: tests H₀: mean IC = 0, assuming iid daily ICs. "
        "**IR**: signal strength per unit of IC noise (analogous to a Sharpe ratio for the signal). "
        "**% Positive**: fraction of days where the feature predicted the correct return direction.",
        r"t\text{-stat} = \frac{\bar{IC}}{\hat{\sigma}_{IC}/\sqrt{T}}, "
        r"\qquad IR = \frac{\bar{IC}}{\hat{\sigma}_{IC}}",
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)


def tab_target(dr) -> None:
    stats  = date_filter(load_target_stats(), dr)
    sample = load_sample()

    # ── Time series of cross-sectional stats
    st.subheader("Cross-sectional Statistics Over Time")
    desc(
        "Each point is the cross-sectional statistic of **f1ret_vwap** computed across all N stocks "
        "on that trading day, then passed through a W-day rolling mean to reduce noise. "
        "**mean** = equal-weight average return; **std** = return spread across stocks; "
        "**skew** = asymmetry of the cross-sectional distribution; "
        "**kurt** = tail heaviness relative to a normal distribution (excess kurtosis, so 0 = normal); "
        "**p50/p5/p95** = cross-sectional quantiles.",
        r"\hat{m}_t^{(W)} = \frac{1}{W}\sum_{s=t-W+1}^{t} m_s, "
        r"\quad m_t \in \left\{\bar{r}_t,\;\sigma_t,\;\mathrm{skew}_t,\;\mathrm{kurt}_t,\ldots\right\}",
    )
    c1, c2 = st.columns([3, 1])
    with c2:
        metric = st.selectbox("Metric", ["mean", "std", "skew", "kurt", "p50", "p95", "p5"])
        smooth = st.slider("Smoothing (days)", 1, 63, 21, key="ts_smooth")
    with c1:
        y = stats[metric].rolling(smooth).mean()
        fig = go.Figure(go.Scatter(x=stats["date"], y=y, mode="lines", name=metric))
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.4)
        fig.update_layout(height=330, title=f"Daily {metric} of {lbl(TARGET)} ({smooth}d smoothed)",
                          yaxis_title=metric, xaxis_title="Date")
        st.plotly_chart(fig, use_container_width=True)

    # ── Quantile bands
    st.subheader("Return Quantile Bands")
    desc(
        "For each trading day, cross-sectional quantiles of **f1ret_vwap** are computed across "
        "all stocks in the universe. The shaded outer band spans p5–p95; the inner band p25–p75; "
        "the centre line is the daily median. "
        "Wider bands on a given day indicate higher cross-sectional return dispersion — "
        "a larger opportunity set for stock selection."
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stats["date"], y=stats["p95"], mode="lines",
                              name="p95", line_color="lightblue", showlegend=True))
    fig.add_trace(go.Scatter(x=stats["date"], y=stats["p5"], mode="lines",
                              name="p5", line_color="lightblue", fill="tonexty",
                              fillcolor="rgba(173,216,230,0.25)"))
    fig.add_trace(go.Scatter(x=stats["date"], y=stats["p75"], mode="lines",
                              name="p75", line_color="steelblue"))
    fig.add_trace(go.Scatter(x=stats["date"], y=stats["p25"], mode="lines",
                              name="p25", line_color="steelblue", fill="tonexty",
                              fillcolor="rgba(70,130,180,0.25)"))
    fig.add_trace(go.Scatter(x=stats["date"], y=stats["p50"], mode="lines",
                              name="median", line=dict(color="navy", width=2)))
    fig.update_layout(height=350, xaxis_title="Date", yaxis_title="Return")
    st.plotly_chart(fig, use_container_width=True)

    # ── Distribution + winsorisation
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Return Distribution (sample)")
        desc(
            "Histogram of **f1ret_vwap** drawn from a 100k-row random sample of the full dataset. "
            "Values outside ±k×σ (where σ is the full-sample standard deviation) are excluded "
            "to reveal the shape of the bulk distribution. Increase k to expose the tails."
        )
        clip = st.slider("Clip at ±k×σ", 1.0, 10.0, 5.0, step=0.5, key="clip_sigma")
        bins = st.slider("Bins", 50, 300, 120, key="hist_bins")
        y_vals = sample[TARGET].dropna().values
        sd = y_vals.std()
        y_clip = y_vals[(y_vals > -clip * sd) & (y_vals < clip * sd)]
        fig = px.histogram(x=y_clip, nbins=bins,
                            title=f"f1ret_vwap — clipped at ±{clip}σ",
                            labels={"x": "Return"})
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Winsorisation — Outlier Fraction")
        desc(
            "Fraction of return observations that fall more than k standard deviations "
            "from the sample mean. A high fraction at small k confirms fat tails "
            "(positive excess kurtosis). This guides the choice of winsorisation threshold "
            "before model training.",
            r"\mathrm{Frac}(k) = \frac{1}{N}"
            r"\left|\left\{i \;:\; |r_i - \hat{\mu}| > k\,\hat{\sigma}\right\}\right|",
        )
        w = load_winsor()
        fig = px.bar(w, x="sigma", y="frac_outliers",
                      labels={"sigma": "k (std devs)", "frac_outliers": "Fraction clipped"},
                      title="Rows outside ±k×σ", text_auto=".2%")
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)


def tab_ic(dr) -> None:
    ic_type = st.radio("IC Type", ["Spearman (rank)", "Pearson (linear)"],
                        horizontal=True, key="ic_type")
    desc(
        "**Spearman IC** uses rank correlation — robust to outliers and the standard metric "
        "in equity factor research. **Pearson IC** uses raw linear correlation — sensitive to "
        "extreme return observations. A large gap between the two for a given feature means "
        "outlier stocks are distorting the apparent linear relationship."
    )
    ic_df = date_filter(load_ic(pearson=(ic_type == "Pearson (linear)")), dr)
    summary = ic_summary(ic_df)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("IC Ranking")
        desc(
            "Features ranked by absolute mean IC over the selected period. "
            "Error bars show ±1 std dev of the daily IC distribution — "
            "a wide bar means the signal is unstable day-to-day.",
            r"\bar{IC}_f = \frac{1}{T}\sum_{t=1}^{T} \rho_s\!\left(\mathrm{rank}(X_{f,t}),\;\mathrm{rank}(y_t)\right)",
        )
        sorted_asc = summary.sort_values("Mean IC", key=abs, ascending=True)
        fig = px.bar(sorted_asc, x="Mean IC", y="Feature", orientation="h",
                      color="Mean IC", color_continuous_scale="RdYlGn",
                      color_continuous_midpoint=0, error_x="IC Std")
        fig.update_layout(height=420, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("IC Statistics")
        desc(
            "**Mean IC**: average daily signal strength. "
            "**IC Std**: volatility of the daily IC — lower means more consistent signal. "
            "**t-stat**: tests H₀: mean IC = 0, treating each day's IC as an independent observation. "
            "**IR** (Information Ratio): mean IC divided by IC std — analogous to a Sharpe ratio for the signal; "
            "values > 0.5 are generally considered strong. "
            "**% Positive**: fraction of days the feature correctly ranked the direction of returns.",
            r"t\text{-stat} = \frac{\bar{IC}}{\hat{\sigma}_{IC}/\sqrt{T}}, "
            r"\qquad IR = \frac{\bar{IC}}{\hat{\sigma}_{IC}}",
        )
        st.dataframe(summary.set_index("Feature"), use_container_width=True)

    # ── IC time series
    st.markdown("---")
    st.subheader("IC Time Series")
    desc(
        "W-day rolling mean of the daily Spearman IC for selected features. "
        "Sustained positive values indicate a persistent cross-sectional signal. "
        "Crossings of zero suggest the feature's predictive direction reversed. "
        "High-frequency oscillations around zero indicate the signal is mostly noise.",
        r"\widehat{IC}_{f,t}^{(W)} = \frac{1}{W}\sum_{s=t-W+1}^{t} IC_{f,s}",
    )
    feats = st.multiselect("Features", FEATURES, default=["hret_l1", "hret_l5", "hvol"],
                            format_func=lbl, key="ic_ts_feats")
    smooth = st.slider("Smoothing (days)", 1, 63, 21, key="ic_smooth")
    if feats:
        fig = go.Figure()
        for f in feats:
            y = ic_df[f].rolling(smooth).mean()
            fig.add_trace(go.Scatter(x=ic_df["date"], y=y, name=lbl(f), mode="lines"))
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig.update_layout(height=380, yaxis_title="IC", xaxis_title="Date",
                           title=f"{smooth}-day rolling mean IC")
        st.plotly_chart(fig, use_container_width=True)

    # ── Year heatmap
    st.markdown("---")
    st.subheader("IC Heatmap — Feature × Year")
    desc(
        "Mean daily Spearman IC aggregated by calendar year for each feature. "
        "Green = feature positively predicted returns on average that year; "
        "red = negative on average; white ≈ no signal. "
        "Useful for detecting which features degraded, flipped, or emerged over time."
    )
    ic_copy = ic_df.copy()
    ic_copy["year"] = ic_copy["date"].dt.year
    yearly = ic_copy.groupby("year")[FEATURES].mean().T
    yearly.index = [lbl(f) for f in yearly.index]
    fig = px.imshow(yearly, color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                     title="Mean Annual IC per Feature", aspect="auto", text_auto=".3f")
    fig.update_layout(height=460)
    st.plotly_chart(fig, use_container_width=True)


def tab_features() -> None:
    sample  = load_sample()
    corr_df = load_corr()

    # ── Feature distribution
    st.subheader("Feature Distribution")
    desc(
        "Histogram of raw feature values drawn from a 100k-row random sample, "
        "clipped to the 1st–99th percentile to remove extreme outliers. "
        "Use the log scale toggle for right-skewed features such as **vol** and **dvol**, "
        "which are typically log-normally distributed."
    )
    c1, c2 = st.columns([1, 3])
    with c1:
        feat  = st.selectbox("Feature", FEATURES, format_func=lbl, key="fd_feat")
        log_x = st.checkbox("Log scale", key="fd_log")
        bins  = st.slider("Bins", 30, 250, 100, key="fd_bins")
    with c2:
        x = sample[feat].dropna().values
        if log_x and (x > 0).all():
            x = np.log1p(x)
            title = f"log(1 + {lbl(feat)})"
        else:
            p1, p99 = np.percentile(x, 1), np.percentile(x, 99)
            x = x[(x >= p1) & (x <= p99)]
            title = f"{lbl(feat)} (1–99th pct)"
        fig = px.histogram(x=x, nbins=bins, title=title, labels={"x": lbl(feat)})
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)

    # ── Scatter vs target
    st.markdown("---")
    st.subheader("Scatter vs Target")
    desc(
        "5,000-point random sample of a feature vs **f1ret_vwap**, "
        "with symmetric percentile clipping applied to both axes. "
        "The red line is an OLS regression fit. The slope (β₁) is shown in the legend — "
        "a non-zero slope with low scatter indicates a linear relationship, "
        "while a near-zero slope suggests the feature's predictive power, "
        "if any, is purely rank-based rather than linear.",
        r"\hat{y} = \hat{\beta}_1 x + \hat{\beta}_0, "
        r"\quad \hat{\beta}_1 = \frac{\sum_i(x_i - \bar{x})(y_i - \bar{y})}{\sum_i(x_i - \bar{x})^2}",
    )
    c1, c2 = st.columns([1, 3])
    with c1:
        feat2 = st.selectbox("Feature", FEATURES, format_func=lbl, key="sc_feat")
        clip  = st.slider("Clip outliers (%)", 0, 10, 2, key="sc_clip")
    with c2:
        sub = sample[[feat2, TARGET]].dropna()
        if clip > 0:
            for col in [feat2, TARGET]:
                lo, hi = np.percentile(sub[col], clip), np.percentile(sub[col], 100 - clip)
                sub = sub[(sub[col] >= lo) & (sub[col] <= hi)]
        if len(sub) > 5000:
            sub = sub.sample(5000, random_state=42)
        z = np.polyfit(sub[feat2].values, sub[TARGET].values, 1)
        xline = np.linspace(sub[feat2].min(), sub[feat2].max(), 200)
        yline = np.polyval(z, xline)
        fig = px.scatter(sub, x=feat2, y=TARGET, opacity=0.3,
                          labels={feat2: lbl(feat2), TARGET: lbl(TARGET)},
                          title=f"{lbl(feat2)} vs {lbl(TARGET)}")
        fig.add_trace(go.Scatter(x=xline, y=yline, mode="lines",
                                  name=f"slope={z[0]:.4f}", line=dict(color="red", width=2)))
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    # ── Correlation matrix
    st.markdown("---")
    st.subheader("Feature Correlation Matrix")
    desc(
        "Pearson correlation of all features and the target, computed on a 5% random sample. "
        "High off-diagonal values between two features indicate multicollinearity — "
        "they carry redundant information, and their individual importances in tree models "
        "will be split and underestimated. Values near zero between a feature and the target "
        "do not rule out a rank-based (Spearman) relationship.",
        r"\rho(X, Y) = \frac{\mathrm{Cov}(X,Y)}{\sigma_X\,\sigma_Y} "
        r"= \frac{\sum_i(x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum_i(x_i-\bar{x})^2\;\sum_i(y_i-\bar{y})^2}}",
    )
    all_cols = FEATURES + [TARGET]
    cm = corr_df.set_index("feature")
    cm = cm[[c for c in all_cols if c in cm.columns]]
    cm = cm.loc[[c for c in all_cols if c in cm.index]]
    cm_labels = [lbl(c) for c in cm.index]
    fig = px.imshow(cm.values, x=cm_labels, y=cm_labels,
                     color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                     zmin=-1, zmax=1, text_auto=".2f",
                     title="Pearson Correlation (5% sample)")
    fig.update_layout(height=520)
    st.plotly_chart(fig, use_container_width=True)


def tab_temporal(dr) -> None:
    ic_df = date_filter(load_ic(), dr)

    st.subheader("Rolling IC Stability")
    desc(
        "W-day rolling mean of the daily Spearman IC for selected features. "
        "Periods where the line stays consistently above zero are when the feature "
        "is adding cross-sectional predictive value. "
        "Sudden drops or sign flips often correspond to market regime changes "
        "(e.g. volatility spikes, macro shocks).",
        r"\widehat{IC}_{f,t}^{(W)} = \frac{1}{W}\sum_{s=t-W+1}^{t} IC_{f,s}",
    )
    c1, c2 = st.columns([1, 3])
    with c1:
        window = st.select_slider("Rolling window (days)", [21, 42, 63, 126, 252],
                                   value=63, key="roll_w")
        feats  = st.multiselect("Features", FEATURES,
                                 default=["hret_l1", "hret_l5", "hret_l21_to_l6"],
                                 format_func=lbl, key="roll_feats")
    with c2:
        if feats:
            fig = go.Figure()
            for f in feats:
                fig.add_trace(go.Scatter(x=ic_df["date"],
                                          y=ic_df[f].rolling(window).mean(),
                                          name=lbl(f), mode="lines"))
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            fig.update_layout(height=380, title=f"{window}-day Rolling Spearman IC",
                               yaxis_title="IC", xaxis_title="Date")
            st.plotly_chart(fig, use_container_width=True)

    # ── Pre vs post 2020
    st.markdown("---")
    st.subheader("Regime Comparison — Pre vs Post 2020")
    desc(
        "Mean IC for each feature computed separately over the pre-2020 and post-2020 subperiods. "
        "A large difference between the two panels for a feature suggests its predictive "
        "relationship with returns changed structurally around the COVID-era market break. "
        "Features with stable IC across both periods are more robust to regime shifts."
    )
    ic_long = ic_df.melt(id_vars="date", value_vars=FEATURES, var_name="f", value_name="ic")
    ic_long["Feature"] = ic_long["f"].map(lbl)

    c1, c2 = st.columns(2)
    for col, label, mask in [
        (c1, "Pre-2020",  ic_long["date"] < "2020-01-01"),
        (c2, "Post-2020", ic_long["date"] >= "2020-01-01"),
    ]:
        sub = ic_long[mask].groupby("Feature")["ic"].mean().reset_index()
        sub.columns = ["Feature", "Mean IC"]
        fig = px.bar(sub.sort_values("Mean IC"), x="Mean IC", y="Feature",
                      orientation="h", color="Mean IC",
                      color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                      title=f"Mean IC — {label}")
        fig.update_layout(height=400, coloraxis_showscale=False)
        col.plotly_chart(fig, use_container_width=True)

    # ── IC box by year
    st.markdown("---")
    st.subheader("IC Distribution by Year")
    desc(
        "Distribution of daily IC values for the selected feature, grouped by calendar year. "
        "The box spans the IQR (Q1–Q3), the centre line is the median, "
        "and whiskers extend to ±1.5×IQR. "
        "Years where the entire box sits above zero had consistently positive cross-sectional signal. "
        "Wide boxes indicate high day-to-day IC variability in that year."
    )
    feat_box = st.selectbox("Feature", FEATURES, format_func=lbl, key="box_f")
    ic_long_f = ic_long[ic_long["f"] == feat_box].copy()
    ic_long_f["year"] = ic_long_f["date"].dt.year
    fig = px.box(ic_long_f, x="year", y="ic",
                  title=f"Annual IC Distribution — {lbl(feat_box)}",
                  labels={"year": "Year", "ic": "Daily IC"})
    fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)


def tab_decomposition(dr) -> None:
    mkt   = date_filter(load_market(), dr)
    stats = date_filter(load_target_stats(), dr)
    cov   = date_filter(load_coverage(), dr)

    st.subheader("Equal-weight Market Return")
    desc(
        "Each day all stocks are weighted equally and the cross-sectional mean return is compounded. "
        "This is the return you would earn by holding the universe without any stock selection. "
        "It captures market-level drift (beta) that contaminates the target — "
        "high cumulative market return periods inflate the raw mean of f1ret_vwap.",
        r"R_{\mathrm{cum},T} = \prod_{t=1}^{T}\!\left(1 + \bar{r}_t\right) - 1, "
        r"\quad \bar{r}_t = \frac{1}{N_t}\sum_{i=1}^{N_t} r_{i,t}",
    )
    smooth = st.slider("Smoothing (days)", 1, 63, 21, key="mkt_smooth")
    cum_ret = (1 + mkt["market_return"].fillna(0)).cumprod() - 1

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         subplot_titles=["Cumulative Equal-weight Return",
                                         f"Daily Market Return ({smooth}d smoothed)"],
                         row_heights=[0.6, 0.4])
    fig.add_trace(go.Scatter(x=mkt["date"], y=cum_ret, name="Cum Ret",
                              fill="tozeroy", line_color="steelblue"), row=1, col=1)
    fig.add_trace(go.Scatter(x=mkt["date"],
                              y=mkt["market_return"].rolling(smooth).mean(),
                              name="Daily Ret", line_color="royalblue"), row=2, col=1)
    fig.update_layout(height=480, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # ── Cross-sectional dispersion + universe size
    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Return Dispersion (Cross-sect. Std)")
        desc(
            "Cross-sectional standard deviation of **f1ret_vwap** on each day. "
            "High dispersion = large spread of returns across stocks = "
            "larger opportunity set for stock-picking strategies. "
            "Low-dispersion periods reduce the value of any predictive signal "
            "because even perfect ranking yields small return differences.",
            r"\sigma_t^{\mathrm{CS}} = \sqrt{\frac{1}{N_t}\sum_{i=1}^{N_t}"
            r"\!\left(r_{i,t} - \bar{r}_t\right)^{\!2}}",
        )
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mkt["date"], y=mkt["cs_std"],
                                  name="Daily cs_std", opacity=0.4, mode="lines",
                                  line=dict(color="steelblue", width=1)))
        fig.add_trace(go.Scatter(x=mkt["date"],
                                  y=mkt["cs_std"].rolling(smooth).mean(),
                                  name=f"{smooth}d avg", mode="lines",
                                  line=dict(color="navy", width=2)))
        fig.update_layout(height=320, xaxis_title="Date", yaxis_title="CS Std")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Universe Size (Stocks per Day)")
        desc(
            "Number of stocks present in the cross-section on each trading day. "
            "Sharp drops indicate data gaps or universe-filtering events. "
            "A growing universe over time can inflate IC denominators — "
            "normalise when comparing IC across decades with very different universe sizes."
        )
        fig = px.line(stats, x="date", y="n_stocks",
                       labels={"date": "Date", "n_stocks": "# Stocks"})
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)

    # ── Volatility regime table
    st.markdown("---")
    st.subheader("High vs Low Volatility Regimes")
    desc(
        "Trading days are split into High/Low volatility regimes based on whether the "
        "63-day rolling mean of the daily cross-sectional std is above or below its median "
        "over the selected period. "
        "Comparing mean return and return std across regimes shows whether the market "
        "behaves differently in turbulent vs calm periods — which informs whether "
        "a volatility-regime feature could add value to the model."
    )
    mkt2 = mkt.copy()
    mkt2["rolling_vol"] = mkt2["cs_std"].rolling(63).mean()
    median_vol = mkt2["rolling_vol"].median()
    mkt2["regime"] = mkt2["rolling_vol"].apply(
        lambda v: "High Vol" if v > median_vol else "Low Vol"
    )
    reg = (
        mkt2.groupby("regime")["market_return"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )
    reg.columns = ["Regime", "Mean Daily Return", "Return Std", "Days"]
    st.dataframe(reg, use_container_width=True, hide_index=True)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.title("📈  f1_vwap Returns — EDA Dashboard")

    missing = [f for f in REQUIRED_FILES if not (DATA / f).exists()]
    if missing:
        st.error("Dashboard data not found. Run preprocessing first:")
        st.code(
            "cd returns_eda_dashboard\n"
            "source .venv/bin/activate\n"
            "python scripts/preprocess.py",
            language="bash",
        )
        st.caption(f"Missing: {', '.join(missing)}")
        return

    meta         = load_meta()
    target_stats = load_target_stats()
    ic_df        = load_ic()

    with st.sidebar:
        st.header("Global Date Filter")
        min_d = target_stats["date"].min().date()
        max_d = target_stats["date"].max().date()
        dr = st.date_input("Date range", value=(min_d, max_d),
                            min_value=min_d, max_value=max_d)
        if len(dr) < 2:
            dr = (min_d, max_d)

        st.markdown("---")
        st.markdown(f"**{meta.get('date_start')} → {meta.get('date_end')}**")
        st.markdown(f"{meta.get('n_dates', 0):,} trading days  |  "
                    f"{meta.get('n_rows', 0)/1e6:.1f}M rows")
        st.markdown("---")
        st.caption("Preprocess once, explore forever.")

    tabs = st.tabs([
        "Overview", "Target Analysis", "IC Analysis",
        "Feature Analysis", "Temporal Stability", "Market Decomposition",
    ])
    with tabs[0]: tab_overview(meta, ic_df, dr)
    with tabs[1]: tab_target(dr)
    with tabs[2]: tab_ic(dr)
    with tabs[3]: tab_features()
    with tabs[4]: tab_temporal(dr)
    with tabs[5]: tab_decomposition(dr)


if __name__ == "__main__":
    main()
