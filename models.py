"""
Forecasting models — all pure-Python, no C++ compiler required:
  - Linear Regression  (scikit-learn)
  - XGBoost            (xgboost)
  - SARIMA             (statsmodels — replaces Prophet, no compiler needed)

Consistent interface: fit(train, feature_cols) / predict(df, feature_cols)
"""

import warnings
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import xgboost as xgb

warnings.filterwarnings("ignore")


# ── Metrics ───────────────────────────────────────────────────────────────────

def evaluate(y_true, y_pred):
    """Return MAE, RMSE, MAPE as a dict."""
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    return {
        "MAE":     round(mae,  2),
        "RMSE":    round(rmse, 2),
        "MAPE(%)": round(mape, 2),
    }


# ── Linear Regression ─────────────────────────────────────────────────────────

class LRModel:
    def __init__(self):
        self.model = LinearRegression()

    def fit(self, train, feature_cols):
        self.model.fit(train[feature_cols].values, train["consumption_MWh"].values)

    def predict(self, df, feature_cols):
        return self.model.predict(df[feature_cols].values)

    def name(self):
        return "Linear Regression"


# ── XGBoost ───────────────────────────────────────────────────────────────────

class XGBoostModel:
    def __init__(self, n_estimators=300, max_depth=6, lr=0.05):
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=lr,
            random_state=42,
            verbosity=0,
        )

    def fit(self, train, feature_cols):
        self.model.fit(train[feature_cols].values, train["consumption_MWh"].values)

    def predict(self, df, feature_cols):
        return self.model.predict(df[feature_cols].values)

    def name(self):
        return "XGBoost"


# ── SARIMA ────────────────────────────────────────────────────────────────────

class SARIMAModel:
    """
    Seasonal ARIMA with exogenous cyclical features via statsmodels.
    Captures weekly seasonality (s=7) — pure Python, no compiler needed.
    """

    def __init__(self, order=(2, 1, 2), seasonal_order=(1, 1, 1, 7)):
        self.order          = order
        self.seasonal_order = seasonal_order
        self._result        = None
        self._exog_cols     = ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend"]
        self._used_exog     = []

    def _get_exog(self, df):
        self._used_exog = [c for c in self._exog_cols if c in df.columns]
        return df[self._used_exog].values if self._used_exog else None

    def fit(self, train, feature_cols=None):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        series = train.set_index("date")["consumption_MWh"].asfreq("D")
        exog   = self._get_exog(train)
        model  = SARIMAX(
            series,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self._result = model.fit(disp=False, maxiter=300)

    def predict(self, df, feature_cols=None):
        if self._result is None:
            raise RuntimeError("Call fit() before predict()")
        exog  = df[self._used_exog].values if self._used_exog else None
        start = df["date"].min()
        end   = df["date"].max()
        pred  = self._result.predict(start=start, end=end, exog=exog)
        pred  = pred.reindex(df["date"].values)
        return pred.ffill().bfill().values

    def name(self):
        return "SARIMA"


# ── Model Registry ────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "Linear Regression": LRModel,
    "XGBoost":           XGBoostModel,
    "SARIMA":            SARIMAModel,
}
