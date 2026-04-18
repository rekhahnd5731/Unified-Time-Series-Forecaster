"""
Train and evaluate all forecasting models. Saves predictions and metrics to results/.

Usage:
    python train.py
    python train.py --test-days 60
"""

import os
import argparse
import numpy as np
import pandas as pd

from generate_data import generate_energy_data
from preprocess import load_data, add_features, train_test_split_ts, get_feature_cols
from models import evaluate, MODEL_REGISTRY


def train_all(test_days: int = 90):
    # ── Ensure data exists ────────────────────────────────────────────────────
    if not os.path.exists("energy_data.csv"):
        print("Data not found — generating...")
        generate_energy_data()

    df      = load_data()
    df_feat = add_features(df)
    train, test = train_test_split_ts(df_feat, test_days=test_days)
    feature_cols = get_feature_cols(df_feat)

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    results = []

    for name, ModelClass in MODEL_REGISTRY.items():
        print(f"\n{'='*60}")
        print(f"  Training: {name}")
        print(f"{'='*60}")
        try:
            model = ModelClass()
            model.fit(train, feature_cols)
            preds = model.predict(test, feature_cols)

            min_len = min(len(test), len(preds))
            y_true  = test["consumption_MWh"].values[:min_len]
            y_pred  = np.array(preds[:min_len])

            # Guard against NaN predictions
            mask   = ~np.isnan(y_pred)
            y_true = y_true[mask]
            y_pred = y_pred[mask]
            dates  = test["date"].values[:min_len][mask]

            metrics         = evaluate(y_true, y_pred)
            metrics["Model"] = name
            results.append(metrics)

            # Save predictions CSV
            pred_df = pd.DataFrame({
                "date":      dates,
                "actual":    y_true,
                "predicted": np.round(y_pred, 2),
                "model":     name,
            })
            fname = os.path.join(out_dir, f"predictions_{name.lower().replace(' ', '_')}.csv")
            pred_df.to_csv(fname, index=False)

            print(f"  MAE={metrics['MAE']}  RMSE={metrics['RMSE']}  MAPE={metrics['MAPE(%)']}%")
            print(f"  Saved → {fname}")

        except Exception as exc:
            print(f"  ERROR training {name}: {exc}")

    if results:
        summary = pd.DataFrame(results)
        summary_path = os.path.join(out_dir, "metrics_summary.csv")
        summary.to_csv(summary_path, index=False)

        print(f"\n{'='*60}")
        print("  METRICS SUMMARY")
        print(f"{'='*60}")
        print(summary.to_string(index=False))

        best = summary.loc[summary["MAPE(%)"].idxmin()]
        print(f"\n  Best model: {best['Model']}  (MAPE = {best['MAPE(%)']}%)")
        print(f"\n  All results saved to ./{out_dir}/")
        return summary
    else:
        print("\nNo models trained successfully.")
        return pd.DataFrame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train time series forecasting models")
    parser.add_argument("--test-days", type=int, default=90, help="Number of days in test set")
    args = parser.parse_args()
    train_all(test_days=args.test_days)
