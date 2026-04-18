"""
Generates synthetic daily energy consumption data with realistic patterns:
- Yearly seasonality (higher in summer/winter)
- Weekly seasonality (lower on weekends)
- Upward trend
- Random noise
"""

import numpy as np
import pandas as pd


def generate_energy_data(start_date="2020-01-01", end_date="2024-12-31", seed=42):
    np.random.seed(seed)

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)

    # Base load
    base = 5000

    # Yearly seasonality (higher in summer/winter peaks)
    day_of_year = np.array([d.dayofyear for d in dates])
    yearly = (1500 * np.cos(2 * np.pi * (day_of_year - 15) / 365.25)
              + 800 * np.sin(2 * np.pi * (day_of_year - 50) / 365.25))

    # Weekly seasonality (lower on weekends)
    day_of_week = np.array([d.dayofweek for d in dates])
    weekly_map = {0: 1.0, 1: 1.02, 2: 1.04, 3: 1.03, 4: 1.01, 5: 0.75, 6: 0.70}
    weekly = np.array([weekly_map[d] for d in day_of_week]) * 800

    # Upward trend (~2% per year)
    t = np.arange(n) / 365.25
    trend = 100 * t

    # Random noise
    noise = np.random.normal(0, 200, n)

    consumption = base + yearly + weekly + trend + noise
    consumption = np.maximum(consumption, 1000)

    df = pd.DataFrame({
        "date": dates,
        "consumption_MWh": np.round(consumption, 2)
    })

    csv_path = "energy_data.csv"
    df.to_csv(csv_path, index=False)
    print(f"✓ Generated {len(df)} rows → {csv_path}")
    print(f"  Date range : {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"  MWh range  : {df['consumption_MWh'].min():.1f} – {df['consumption_MWh'].max():.1f}")
    return df


if __name__ == "__main__":
    generate_energy_data()
