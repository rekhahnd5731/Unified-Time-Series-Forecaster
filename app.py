"""
Streamlit Dashboard — Time Series Forecasting
Run: streamlit run app.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Energy Forecast Dashboard",
    layout="wide",
    page_icon="⚡",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background-color: #0d1117; color: #e6edf3; }

    .stApp { background: linear-gradient(135deg, #0d1117 0%, #161b22 100%); }

    .metric-card {
        background: linear-gradient(135deg, #161b22, #21262d);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.5rem;
    }

    .metric-card h3 {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #8b949e;
        margin: 0 0 0.3rem 0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .metric-card .value {
        font-family: 'Space Mono', monospace;
        font-size: 1.6rem;
        font-weight: 700;
        color: #58a6ff;
        margin: 0;
    }

    .metric-card .sub {
        font-size: 0.75rem;
        color: #6e7681;
        margin-top: 0.2rem;
    }

    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.8rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 2px;
        border-bottom: 1px solid #21262d;
        padding-bottom: 0.5rem;
        margin: 1.5rem 0 1rem 0;
    }

    .best-badge {
        background: linear-gradient(135deg, #238636, #2ea043);
        color: white;
        padding: 0.6rem 1.2rem;
        border-radius: 8px;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        display: inline-block;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'Space Mono', monospace;
        color: #58a6ff !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #238636, #2ea043) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important;
        font-weight: 700 !important;
        letter-spacing: 1px !important;
        padding: 0.6rem 2rem !important;
        transition: all 0.2s !important;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 20px rgba(35, 134, 54, 0.4) !important;
    }

    .sidebar .sidebar-content { background: #161b22; }

    .stSlider > div > div > div { background: #238636 !important; }

    .stMultiSelect > div { background: #21262d !important; border-color: #30363d !important; }

    [data-testid="stDataFrameResizable"] { border: 1px solid #30363d !important; border-radius: 8px; }

    h1 { font-family: 'Space Mono', monospace !important; color: #e6edf3 !important; }
    h2, h3 { font-family: 'Inter', sans-serif !important; color: #c9d1d9 !important; }
</style>
""", unsafe_allow_html=True)

# ── Imports (lazy, with feedback) ─────────────────────────────────────────────
from generate_data import generate_energy_data
from preprocess import load_data, add_features, train_test_split_ts, get_feature_cols
from models import evaluate, MODEL_REGISTRY

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 1rem 0 0.5rem 0;">
    <h1 style="font-size:2rem; margin:0;">⚡ Energy Forecast Dashboard</h1>
    <p style="color:#8b949e; font-family:'Space Mono',monospace; font-size:0.8rem; margin-top:0.3rem;">
        LINEAR REGRESSION · XGBOOST · SARIMA — NO EXTERNAL COMPILERS REQUIRED
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    test_days = st.slider("Test Set Size (days)", 30, 180, 90, 10)
    st.divider()
    selected_models = st.multiselect(
        "Models to Train",
        options=list(MODEL_REGISTRY.keys()),
        default=list(MODEL_REGISTRY.keys()),
    )
    st.divider()
    train_btn = st.button("🚀 Train Models", type="primary", use_container_width=True)
    st.divider()
    seasonal_btn = st.button("📅 Show Seasonal Patterns", use_container_width=True)
    st.markdown("""
    <div style="margin-top:2rem; padding:1rem; background:#161b22; border-radius:8px; border:1px solid #30363d;">
        <p style="font-family:'Space Mono',monospace; font-size:0.65rem; color:#6e7681; margin:0;">
        MODELS<br>
        ▸ Linear Regression — fast baseline<br>
        ▸ XGBoost — gradient boosted trees<br>
        ▸ SARIMA — seasonal ARIMA (statsmodels)<br><br>
        No Prophet / no compiler needed.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ── Load / Generate Data ──────────────────────────────────────────────────────
@st.cache_data
def get_data():
    if not os.path.exists("energy_data.csv"):
        generate_energy_data()
    return load_data()

df_raw = get_data()

# ── Data Overview ─────────────────────────────────────────────────────────────
st.markdown('<p class="section-header">Data Overview</p>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Total Records", f"{len(df_raw):,}")
with c2:
    st.metric("Mean Consumption", f"{df_raw['consumption_MWh'].mean():,.0f} MWh")
with c3:
    st.metric("Min / Max", f"{df_raw['consumption_MWh'].min():,.0f} / {df_raw['consumption_MWh'].max():,.0f}")
with c4:
    date_range = f"{df_raw['date'].min().year}–{df_raw['date'].max().year}"
    st.metric("Date Range", date_range)

# Raw time series chart (always visible)
fig_raw = go.Figure()
fig_raw.add_trace(go.Scatter(
    x=df_raw["date"], y=df_raw["consumption_MWh"],
    mode="lines",
    line=dict(color="#58a6ff", width=1),
    fill="tozeroy",
    fillcolor="rgba(88,166,255,0.07)",
    name="Consumption",
))
fig_raw.update_layout(
    height=260,
    margin=dict(l=0, r=0, t=10, b=0),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#21262d", color="#8b949e"),
    yaxis=dict(gridcolor="#21262d", color="#8b949e", title="MWh"),
    showlegend=False,
    font=dict(family="Space Mono, monospace", color="#8b949e"),
)
st.plotly_chart(fig_raw, use_container_width=True)

with st.expander("🔍 View Raw Data Table"):
    st.dataframe(df_raw, use_container_width=True, height=300)

# ── Feature Engineering ───────────────────────────────────────────────────────
df_feat = add_features(df_raw)
train, test = train_test_split_ts(df_feat, test_days=test_days)
feature_cols = get_feature_cols(df_feat)

# ── Seasonal Patterns ─────────────────────────────────────────────────────────
if seasonal_btn:
    st.markdown('<p class="section-header">Seasonal Patterns</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        agg = df_raw.copy()
        agg["month"] = agg["date"].dt.month
        monthly = agg.groupby("month")["consumption_MWh"].agg(["mean", "std"]).reset_index()
        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

        fig_m = go.Figure()
        fig_m.add_trace(go.Bar(
            x=month_names, y=monthly["mean"],
            marker_color="#58a6ff",
            error_y=dict(type="data", array=monthly["std"], visible=True, color="#8b949e"),
            name="Monthly Avg",
        ))
        fig_m.update_layout(
            title="Monthly Average Consumption",
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="#21262d", color="#8b949e"),
            yaxis=dict(gridcolor="#21262d", color="#8b949e", title="MWh"),
            font=dict(family="Space Mono, monospace", color="#8b949e"),
        )
        st.plotly_chart(fig_m, use_container_width=True)

    with col2:
        agg["dow"] = agg["date"].dt.dayofweek
        weekly = agg.groupby("dow")["consumption_MWh"].mean().reset_index()
        day_names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

        fig_w = go.Figure()
        fig_w.add_trace(go.Bar(
            x=day_names, y=weekly["consumption_MWh"],
            marker_color=["#58a6ff"]*5 + ["#f78166", "#f78166"],
            name="Daily Avg",
        ))
        fig_w.update_layout(
            title="Day-of-Week Average Consumption",
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="#21262d", color="#8b949e"),
            yaxis=dict(gridcolor="#21262d", color="#8b949e", title="MWh"),
            font=dict(family="Space Mono, monospace", color="#8b949e"),
        )
        st.plotly_chart(fig_w, use_container_width=True)

# ── Train Models ──────────────────────────────────────────────────────────────
if train_btn:
    if not selected_models:
        st.warning("Please select at least one model.")
    else:
        st.markdown('<p class="section-header">Training Progress</p>', unsafe_allow_html=True)

        progress_bar = st.progress(0)
        status_text  = st.empty()

        results   = []
        all_preds = {}

        COLORS = {
            "Linear Regression": "#f78166",
            "XGBoost":           "#ffa657",
            "SARIMA":            "#a371f7",
        }

        for idx, name in enumerate(selected_models):
            status_text.markdown(f"⏳ Training **{name}**...")
            ModelClass = MODEL_REGISTRY[name]
            try:
                model = ModelClass()
                model.fit(train, feature_cols)
                preds = model.predict(test, feature_cols)

                min_len = min(len(test), len(preds))
                y_true  = test["consumption_MWh"].values[:min_len]
                y_pred  = np.array(preds[:min_len])

                mask   = ~np.isnan(y_pred)
                y_true_clean = y_true[mask]
                y_pred_clean = y_pred[mask]
                dates_clean  = test["date"].values[:min_len][mask]

                metrics          = evaluate(y_true_clean, y_pred_clean)
                metrics["Model"] = name
                results.append(metrics)
                all_preds[name]  = (dates_clean, y_pred_clean, y_true_clean)

                # Save predictions
                os.makedirs("results", exist_ok=True)
                pd.DataFrame({
                    "date": dates_clean, "actual": y_true_clean,
                    "predicted": np.round(y_pred_clean, 2), "model": name,
                }).to_csv(f"results/predictions_{name.lower().replace(' ','_')}.csv", index=False)

            except Exception as exc:
                st.error(f"❌ {name} failed: {exc}")

            progress_bar.progress((idx + 1) / len(selected_models))

        status_text.markdown("✅ All models trained!")

        if not results:
            st.error("No models trained successfully.")
            st.stop()

        metrics_df = pd.DataFrame(results)
        metrics_df.to_csv("results/metrics_summary.csv", index=False)

        # ── Metrics Row ───────────────────────────────────────────────────────
        st.markdown('<p class="section-header">Model Metrics</p>', unsafe_allow_html=True)
        mcols = st.columns(len(results))
        for i, row in enumerate(results):
            with mcols[i]:
                color = COLORS.get(row["Model"], "#58a6ff")
                st.markdown(f"""
                <div class="metric-card" style="border-left: 3px solid {color};">
                    <h3>{row['Model']}</h3>
                    <p class="value">{row['MAPE(%)']}%</p>
                    <p class="sub">MAPE &nbsp;|&nbsp; MAE: {row['MAE']:,} &nbsp;|&nbsp; RMSE: {row['RMSE']:,}</p>
                </div>
                """, unsafe_allow_html=True)

        # ── Best Model Badge ──────────────────────────────────────────────────
        best = metrics_df.loc[metrics_df["MAPE(%)"].idxmin()]
        st.markdown(f"""
        <div style="margin: 1rem 0;">
            <span class="best-badge">🏆 Best: {best['Model']} — MAPE {best['MAPE(%)']}%</span>
        </div>
        """, unsafe_allow_html=True)

        # ── Forecast vs Actual Chart ───────────────────────────────────────────
        st.markdown('<p class="section-header">Forecast vs Actual</p>', unsafe_allow_html=True)

        fig = go.Figure()

        # Actual line (use first model's y_true)
        first_dates, _, y_true_ref = list(all_preds.values())[0]
        fig.add_trace(go.Scatter(
            x=first_dates, y=y_true_ref,
            mode="lines", name="Actual",
            line=dict(color="#e6edf3", width=2),
        ))

        for name, (dates, y_pred, _) in all_preds.items():
            row = next(r for r in results if r["Model"] == name)
            fig.add_trace(go.Scatter(
                x=dates, y=y_pred,
                mode="lines",
                name=f"{name} (MAPE: {row['MAPE(%)']}%)",
                line=dict(color=COLORS.get(name, "#58a6ff"), width=1.8, dash="dash"),
            ))

        fig.update_layout(
            height=450,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,17,23,0.8)",
            xaxis=dict(gridcolor="#21262d", color="#8b949e", title="Date"),
            yaxis=dict(gridcolor="#21262d", color="#8b949e", title="Energy Consumption (MWh)"),
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                bgcolor="rgba(22,27,34,0.8)", bordercolor="#30363d", borderwidth=1,
                font=dict(color="#c9d1d9"),
            ),
            font=dict(family="Space Mono, monospace", color="#8b949e"),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Residuals ─────────────────────────────────────────────────────────
        st.markdown('<p class="section-header">Residual Analysis</p>', unsafe_allow_html=True)

        fig_err = go.Figure()
        for name, (dates, y_pred, y_true) in all_preds.items():
            errors = y_pred - y_true
            fig_err.add_trace(go.Histogram(
                x=errors, nbinsx=35,
                name=name,
                opacity=0.75,
                marker_color=COLORS.get(name, "#58a6ff"),
            ))

        fig_err.update_layout(
            barmode="overlay",
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,17,23,0.8)",
            xaxis=dict(gridcolor="#21262d", color="#8b949e", title="Error (Predicted − Actual)"),
            yaxis=dict(gridcolor="#21262d", color="#8b949e", title="Count"),
            legend=dict(
                bgcolor="rgba(22,27,34,0.8)", bordercolor="#30363d", borderwidth=1,
                font=dict(color="#c9d1d9"),
            ),
            font=dict(family="Space Mono, monospace", color="#8b949e"),
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_err, use_container_width=True)

        # ── Scatter: Actual vs Predicted ──────────────────────────────────────
        st.markdown('<p class="section-header">Actual vs Predicted Scatter</p>', unsafe_allow_html=True)

        ncols = min(len(all_preds), 3)
        scatter_cols = st.columns(ncols)

        for i, (name, (_, y_pred, y_true)) in enumerate(all_preds.items()):
            with scatter_cols[i % ncols]:
                fig_s = go.Figure()
                mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
                fig_s.add_trace(go.Scatter(
                    x=[mn, mx], y=[mn, mx],
                    mode="lines", name="Perfect",
                    line=dict(color="#30363d", dash="dot", width=1),
                    showlegend=False,
                ))
                fig_s.add_trace(go.Scatter(
                    x=y_true, y=y_pred, mode="markers",
                    marker=dict(color=COLORS.get(name, "#58a6ff"), size=4, opacity=0.6),
                    name=name,
                ))
                row = next(r for r in results if r["Model"] == name)
                fig_s.update_layout(
                    title=dict(text=f"{name}<br><sup>MAPE {row['MAPE(%)']}%</sup>",
                               font=dict(color="#c9d1d9", size=13)),
                    height=320,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(13,17,23,0.8)",
                    xaxis=dict(gridcolor="#21262d", color="#8b949e", title="Actual"),
                    yaxis=dict(gridcolor="#21262d", color="#8b949e", title="Predicted"),
                    showlegend=False,
                    font=dict(family="Space Mono, monospace", color="#8b949e"),
                    margin=dict(l=0, r=0, t=50, b=0),
                )
                st.plotly_chart(fig_s, use_container_width=True)

        # ── Metrics Table + Download ───────────────────────────────────────────
        st.markdown('<p class="section-header">Full Metrics Table</p>', unsafe_allow_html=True)
        st.dataframe(
            metrics_df.style.highlight_min(subset=["MAPE(%)","MAE","RMSE"], color="#1f3a2b"),
            use_container_width=True,
        )

        csv_bytes = metrics_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️  Download Metrics CSV",
            data=csv_bytes,
            file_name="metrics_summary.csv",
            mime="text/csv",
        )
