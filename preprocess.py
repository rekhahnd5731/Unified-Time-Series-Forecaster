"""
Data preprocessing utilities:
- Feature engineering (lags, rolling stats, date features, cyclical encoding)
- Train/test split (time-series aware)
"""

import numpy as np
import pandas as pd


def load_data(path="energy_data.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based, lag, and rolling features."""
    df = df.copy()
    d = df["date"]

    # ── Date features ────────────────────────────────────────────────────────
    df["day_of_week"] = d.dt.dayofweek
    df["day_of_year"] = d.dt.dayofyear
    df["month"]       = d.dt.month
    df["quarter"]     = d.dt.quarter
    df["year"]        = d.dt.year
    df["is_weekend"]  = (d.dt.dayofweek >= 5).astype(int)

    # ── Cyclical encoding ────────────────────────────────────────────────────
    df["dow_sin"]   = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["doy_sin"]   = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"]   = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # ── Lag features ─────────────────────────────────────────────────────────
    for lag in [1, 2, 3, 7, 14, 30, 365]:
        df[f"lag_{lag}"] = df["consumption_MWh"].shift(lag)

    # ── Rolling statistics ────────────────────────────────────────────────────
    for window in [7, 14, 30]:
        df[f"roll_mean_{window}"] = df["consumption_MWh"].shift(1).rolling(window=window).mean()
        df[f"roll_std_{window}"]  = df["consumption_MWh"].shift(1).rolling(window=window).std()

    # ── Day-of-week rolling mean ──────────────────────────────────────────────
    df["dow_mean"] = df.groupby("day_of_week")["consumption_MWh"].transform(
        lambda x: x.shift(1).rolling(52, min_periods=1).mean()
    )

    df = df.dropna().reset_index(drop=True)
    return df


def train_test_split_ts(df: pd.DataFrame, test_days: int = 90):
    """Time-series aware split: last N days go to test."""
    cutoff = df["date"].max() - pd.Timedelta(days=test_days)
    train = df[df["date"] <= cutoff].copy()
    test  = df[df["date"] >  cutoff].copy()
    print(f"Train: {len(train)} rows  ({train['date'].min().date()} → {train['date'].max().date()})")
    print(f"Test : {len(test)} rows  ({test['date'].min().date()} → {test['date'].max().date()})")
    return train, test


def get_feature_cols(df: pd.DataFrame):
    return [c for c in df.columns if c not in ["date", "consumption_MWh"]]


if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} rows")
    df_feat = add_features(df)
    print(f"Features: {len(get_feature_cols(df_feat))} columns")
    train, test = train_test_split_ts(df_feat)
