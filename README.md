# Time Series Forecasting Dashboard


## Quick Start 

If you want to launch the project without touching the terminal:

1.  **First Time:** Double-click `setup_and_run.bat`. This creates the virtual environment, installs dependencies, and generates the initial dataset.
2.  **Every day after:** Double-click `run.bat` to jump straight into the dashboard.

---

## Manual Setup

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows


# Install dependencies
pip install -r requirements.txt

# Generate data
python generate_data.py

# Launch dashboard
streamlit run app.py
```

---

## Projects

### Project A — Energy Consumption Forecasting
Synthetic daily energy data (2020–2024) with realistic seasonality, trend, and noise.

**Models:**
| Model | Library | Notes |
|---|---|---|
| Linear Regression | scikit-learn | Fast baseline |
| XGBoost | xgboost | Gradient boosted trees |
| SARIMA | statsmodels | Seasonal ARIMA — replaces Prophet, no compiler needed |


### Project B — Stock Price Forecasting
Real market data via `yfinance`, LSTM neural network.

**Additional dependency:**
```bash
pip install yfinance tensorflow
streamlit run stock_forecast.py
```
---

## Project Structure

```
time_series_forecast/
├── setup_and_run.bat     ← First-time setup + launch (Windows)
├── run.bat               ← Quick launch after setup
├── requirements.txt      ← All dependencies (no compiler required)
│
├── generate_data.py      ← Synthetic energy data generator
├── preprocess.py         ← Feature engineering & train/test split
├── models.py             ← LR, XGBoost, SARIMA model classes
├── train.py              ← CLI training script
├── app.py                ← Energy dashboard (Streamlit)
├── stock_forecast.py     ← Stock forecaster (Streamlit)
│
├── energy_data.csv       ← Auto-generated on first run
└── results/              ← Predictions & metrics (auto-created)
    ├── predictions_linear_regression.csv
    ├── predictions_xgboost.csv
    ├── predictions_sarima.csv
    └── metrics_summary.csv
```

