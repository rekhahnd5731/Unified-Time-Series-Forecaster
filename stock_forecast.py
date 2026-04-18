"""
Stock Price Forecasting — fetches real data via yfinance, trains an LSTM,
and launches a Streamlit dashboard.

Run: streamlit run stock_forecast.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Stock Forecast", layout="wide", page_icon="📈")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0d1117 0%, #161b22 100%); }
    h1 { font-family: 'Space Mono', monospace !important; color: #e6edf3 !important; }
    .stButton > button {
        background: linear-gradient(135deg, #238636, #2ea043) !important;
        color: white !important; border: none !important;
        border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important;
    }
    div[data-testid="stMetricValue"] { font-family: 'Space Mono', monospace; color: #58a6ff !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("## 📈 Stock Price Forecasting (LSTM)")
st.caption("Fetches real market data via yfinance · Trains an LSTM neural network")

# ── Check yfinance ────────────────────────────────────────────────────────────
try:
    import yfinance as yf
except ImportError:
    st.error("yfinance not installed. Run: `pip install yfinance` then restart.")
    st.stop()

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    tf.get_logger().setLevel("ERROR")
except ImportError:
    st.error("TensorFlow not installed. Run: `pip install tensorflow` then restart.")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    ticker        = st.text_input("Stock Ticker", value="AAPL")
    start_date    = st.date_input("Start Date",   value=pd.Timestamp("2020-01-01"))
    end_date      = st.date_input("End Date",     value=pd.Timestamp("2025-01-01"))
    seq_len       = st.slider("LSTM Lookback (days)", 10, 120, 60)
    epochs        = st.slider("LSTM Epochs",      10,  100,  30)
    forecast_days = st.slider("Future Forecast (days)", 7, 60, 30)
    run_btn       = st.button("🚀 Run Forecast", type="primary", use_container_width=True)

# ── Fetch Data ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_stock(ticker, start, end):
    df = yf.download(ticker, start=str(start), end=str(end), progress=False)
    if df.empty:
        return None
    df = df.reset_index()[["Date", "Close"]].copy()
    df.columns = ["date", "price"]
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    return df

with st.spinner("Fetching stock data..."):
    data = fetch_stock(ticker, start_date, end_date)

if data is None or data.empty:
    st.error(f"No data found for ticker '{ticker}'. Check the symbol and date range.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Ticker",   ticker.upper())
c2.metric("Records",  f"{len(data):,}")
c3.metric("Min Price", f"${data['price'].min():.2f}")
c4.metric("Max Price", f"${data['price'].max():.2f}")

# Quick chart
fig_raw = go.Figure(go.Scatter(
    x=data["date"], y=data["price"],
    mode="lines", line=dict(color="#58a6ff", width=1.5),
    fill="tozeroy", fillcolor="rgba(88,166,255,0.07)",
))
fig_raw.update_layout(
    height=220, margin=dict(l=0,r=0,t=10,b=0),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#21262d", color="#8b949e"),
    yaxis=dict(gridcolor="#21262d", color="#8b949e"),
    showlegend=False,
)
st.plotly_chart(fig_raw, use_container_width=True)

# ── Feature Engineering ───────────────────────────────────────────────────────
def add_features(df):
    df = df.copy()
    for lag in [1, 2, 3, 7, 14, 30]:
        df[f"lag_{lag}"] = df["price"].shift(lag)
    for w in [7, 14, 30]:
        df[f"roll_mean_{w}"] = df["price"].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"]  = df["price"].shift(1).rolling(w).std()
    df["returns"]    = df["price"].pct_change()
    df["returns_3d"] = df["price"].pct_change(3)
    df["returns_7d"] = df["price"].pct_change(7)
    return df.dropna().reset_index(drop=True)

# ── Training ──────────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner("Engineering features and training LSTM..."):
        feat         = add_features(data)
        feature_cols = [c for c in feat.columns if c not in ["date", "price"]]

        # ── FIXED: correct train/test split ──────────────────────────────────
        test_size = max(int(len(feat) * 0.2), seq_len + 1)
        train     = feat.iloc[:-test_size].copy()
        test      = feat.iloc[-test_size:].copy()   # ← was feat.iloc[test_size:] (bug)

        # ── Scale ─────────────────────────────────────────────────────────────
        feat_scaler  = MinMaxScaler()
        price_scaler = MinMaxScaler()

        train_scaled = train.copy()
        test_scaled  = test.copy()

        train_scaled[feature_cols] = feat_scaler.fit_transform(train[feature_cols])
        test_scaled[feature_cols]  = feat_scaler.transform(test[feature_cols])

        price_scaler.fit(train[["price"]])
        train_scaled["price"] = price_scaler.transform(train[["price"]])
        test_scaled["price"]  = price_scaler.transform(test[["price"]])

        # ── Build sequences ────────────────────────────────────────────────────
        seq = seq_len

        def make_sequences(df_scaled, feature_cols, seq):
            X, y = [], []
            vals = df_scaled[feature_cols].values
            tgt  = df_scaled["price"].values
            for i in range(seq, len(df_scaled)):
                X.append(vals[i-seq:i])
                y.append(tgt[i])
            return np.array(X), np.array(y)

        X_train, y_train = make_sequences(train_scaled, feature_cols, seq)

        # ── LSTM Model ────────────────────────────────────────────────────────
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(seq, len(feature_cols))),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse")
        es = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
        model.fit(X_train, y_train, epochs=epochs, batch_size=32,
                  callbacks=[es], verbose=0)

        # ── Predict on test ────────────────────────────────────────────────────
        X_test, y_test_scaled = make_sequences(test_scaled, feature_cols, seq)
        preds_scaled = model.predict(X_test, verbose=0)
        preds  = price_scaler.inverse_transform(preds_scaled).flatten()
        y_true = price_scaler.inverse_transform(y_test_scaled.reshape(-1,1)).flatten()

        test_dates = test["date"].values[seq:]
        min_len    = min(len(test_dates), len(preds))
        test_dates, y_true, preds = test_dates[:min_len], y_true[:min_len], preds[:min_len]

        mae  = mean_absolute_error(y_true, preds)
        rmse = np.sqrt(mean_squared_error(y_true, preds))
        mape = np.mean(np.abs((y_true - preds) / np.where(y_true == 0, 1, y_true))) * 100
        dir_acc = np.mean(np.sign(np.diff(preds)) == np.sign(np.diff(y_true))) * 100

    # ── Metrics ───────────────────────────────────────────────────────────────
    st.markdown("### Model Performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE",      f"${mae:.2f}")
    c2.metric("RMSE",     f"${rmse:.2f}")
    c3.metric("MAPE",     f"{mape:.2f}%")
    c4.metric("Direction Accuracy", f"{dir_acc:.1f}%")

    # ── Forecast Chart ────────────────────────────────────────────────────────
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=test_dates, y=y_true, mode="lines", name="Actual",
        line=dict(color="#e6edf3", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=test_dates, y=preds, mode="lines", name="LSTM Predicted",
        line=dict(color="#f78166", width=1.8, dash="dash"),
    ))
    fig.update_layout(
        title=f"{ticker.upper()} — Actual vs LSTM Prediction",
        height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)",
        xaxis=dict(gridcolor="#21262d", color="#8b949e", title="Date"),
        yaxis=dict(gridcolor="#21262d", color="#8b949e", title="Price (USD)"),
        legend=dict(bgcolor="rgba(22,27,34,0.8)", bordercolor="#30363d", borderwidth=1,
                    font=dict(color="#c9d1d9"), orientation="h", y=-0.15),
        font=dict(family="Space Mono, monospace", color="#8b949e"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Future Forecast ────────────────────────────────────────────────────────
    st.markdown(f"### {forecast_days}-Day Future Forecast")

    history_scaled = pd.concat([train_scaled, test_scaled]).reset_index(drop=True)
    last_seq       = history_scaled[feature_cols].values[-seq:].copy()
    future_preds   = []

    for _ in range(forecast_days):
        inp         = last_seq.reshape(1, seq, len(feature_cols))
        pred_s      = model.predict(inp, verbose=0)[0, 0]
        future_preds.append(pred_s)
        last_seq    = np.roll(last_seq, -1, axis=0)
        last_seq[-1] = last_seq[-2]   # ← FIXED: carry forward last known features

    future_dates  = pd.date_range(
        start=pd.Timestamp(test_dates[-1]) + pd.Timedelta(days=1),
        periods=forecast_days, freq="B"
    )
    future_prices = price_scaler.inverse_transform(
        np.array(future_preds).reshape(-1, 1)
    ).flatten()

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=test_dates[-60:], y=y_true[-60:], mode="lines", name="Recent Actual",
        line=dict(color="#e6edf3", width=2),
    ))
    fig2.add_trace(go.Scatter(
        x=future_dates, y=future_prices, mode="lines+markers", name="Forecast",
        line=dict(color="#2ea043", width=2, dash="dot"),
        marker=dict(size=5),
    ))
    # ±3% confidence band
    fig2.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates[::-1]),
        y=list(future_prices * 1.03) + list(future_prices * 0.97)[::-1],
        fill="toself", fillcolor="rgba(46,160,67,0.12)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=False, name="Band",
    ))
    fig2.update_layout(
        title=f"{ticker.upper()} — {forecast_days}-Day Forecast",
        height=400, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)",
        xaxis=dict(gridcolor="#21262d", color="#8b949e", title="Date"),
        yaxis=dict(gridcolor="#21262d", color="#8b949e", title="Price (USD)"),
        legend=dict(bgcolor="rgba(22,27,34,0.8)", bordercolor="#30363d", borderwidth=1,
                    font=dict(color="#c9d1d9"), orientation="h", y=-0.15),
        font=dict(family="Space Mono, monospace", color="#8b949e"),
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ── Save & Download ────────────────────────────────────────────────────────
    fc_df = pd.DataFrame({
        "date":            future_dates,
        "predicted_price": np.round(future_prices, 2),
    })
    fc_df.to_csv(f"{ticker}_forecast.csv", index=False)

    st.download_button(
        "⬇️  Download Forecast CSV",
        data=fc_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{ticker}_forecast.csv",
        mime="text/csv",
    )
    st.success(f"✅ Forecast saved → {ticker}_forecast.csv")
