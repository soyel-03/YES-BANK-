"""Standalone leak-free YES Bank closing price predictor and artifact verifier.

Loads `models/yes_bank_best_elasticnet_model.joblib` (trained with scikit-learn
1.8.0) and falls back cleanly to the version-independent JSON parameters in
`models/yes_bank_best_elasticnet_params.json` if executed under a different
scikit-learn release.

Usage:
    python predict.py
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data_YesBank_StockPrices.csv"
JOBLIB_PATH = BASE_DIR / "models" / "yes_bank_best_elasticnet_model.joblib"
PARAMS_JSON_PATH = BASE_DIR / "models" / "yes_bank_best_elasticnet_params.json"

FEATURE_COLUMNS = [
    "Log_Open",
    "Open_Gap_Pct",
    "Prev_Range_Pct",
    "Open_vs_MA3",
    "Vol_3M_Pct",
    "Close_Position_Lag1",
    "Month_Sin",
    "Month_Cos",
]


class PortableElasticNetModel:
    """Pure NumPy inference wrapper reconstructed from JSON parameters."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.features: list[str] = list(params["features"])
        self.mean_ = np.asarray(params["scaler_mean"], dtype=float)
        self.scale_ = np.asarray(params["scaler_scale"], dtype=float)
        self.coef_ = np.asarray(params["coef"], dtype=float)
        self.intercept_ = float(params["intercept"])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict closing price in INR from start-of-month feature matrix."""
        if isinstance(X, pd.DataFrame):
            arr = X[self.features].to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
        z = (arr - self.mean_) / self.scale_
        return np.exp(self.intercept_ + z @ self.coef_)


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free start-of-month features from sorted OHLC history."""
    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%b-%y")
    df = df.sort_values("Date").reset_index(drop=True)

    close_lag1 = df["Close"].shift(1)
    high_lag1 = df["High"].shift(1)
    low_lag1 = df["Low"].shift(1)
    ma_3m = df["Close"].shift(1).rolling(3).mean()
    vol_3m_pct = df["Close"].pct_change().shift(1).rolling(3).std()

    df["Log_Open"] = np.log(df["Open"])
    df["Open_Gap_Pct"] = (df["Open"] - close_lag1) / close_lag1
    df["Prev_Range_Pct"] = (high_lag1 - low_lag1) / close_lag1
    df["Open_vs_MA3"] = (df["Open"] - ma_3m) / ma_3m
    df["Vol_3M_Pct"] = vol_3m_pct
    df["Close_Position_Lag1"] = (close_lag1 - low_lag1) / (high_lag1 - low_lag1).replace(0, np.nan)
    df["Month_Sin"] = np.sin(2 * np.pi * df["Date"].dt.month / 12.0)
    df["Month_Cos"] = np.cos(2 * np.pi * df["Date"].dt.month / 12.0)

    return df.dropna(
        subset=["Open_Gap_Pct", "Prev_Range_Pct", "Open_vs_MA3", "Vol_3M_Pct", "Close_Position_Lag1"]
    ).reset_index(drop=True)


def load_model(
    joblib_path: Path = JOBLIB_PATH,
    params_path: Path = PARAMS_JSON_PATH,
    strict_sklearn: bool = False,
) -> tuple[Any, dict[str, Any], str]:
    """Load the saved model, using JSON reconstruction if sklearn version differs."""
    with open(params_path, encoding="utf-8") as fh:
        params = json.load(fh)

    if joblib_path.exists():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                artifact = joblib.load(joblib_path)
            except Exception:
                artifact = None
        version_warnings = [w for w in caught if "InconsistentVersionWarning" in type(w.message).__name__]
        if artifact is not None and (not version_warnings or strict_sklearn):
            return artifact["model"], params, "joblib"

    return PortableElasticNetModel(params), params, "json_portable"


def predict_close(
    open_price: float,
    prev_close: float,
    prev_high: float,
    prev_low: float,
    ma_3m: float,
    vol_3m_pct: float,
    month: int,
) -> float:
    """Predict current month-end closing price (INR) using only month-start data."""
    if min(open_price, prev_close, prev_high, prev_low, ma_3m) <= 0:
        raise ValueError("Price inputs and moving average must be strictly positive.")
    if prev_high <= prev_low:
        raise ValueError("prev_high must exceed prev_low.")
    if not 1 <= month <= 12:
        raise ValueError("month must be an integer between 1 and 12.")

    row = pd.DataFrame(
        [
            {
                "Log_Open": math.log(open_price),
                "Open_Gap_Pct": (open_price - prev_close) / prev_close,
                "Prev_Range_Pct": (prev_high - prev_low) / prev_close,
                "Open_vs_MA3": (open_price - ma_3m) / ma_3m,
                "Vol_3M_Pct": float(vol_3m_pct),
                "Close_Position_Lag1": (prev_close - prev_low) / (prev_high - prev_low),
                "Month_Sin": math.sin(2.0 * math.pi * month / 12.0),
                "Month_Cos": math.cos(2.0 * math.pi * month / 12.0),
            }
        ]
    )
    model, _, _ = load_model()
    return float(model.predict(row[FEATURE_COLUMNS])[0])


def run_self_check() -> None:
    """Verify artifact compatibility, JSON parity, and held-out test metrics."""
    raw_df = pd.read_csv(DATA_PATH)
    ml_df = engineer_features(raw_df)
    split_idx = int(len(ml_df) * 0.80)
    test_df = ml_df.iloc[split_idx:].copy()

    model_jl, params, backend = load_model()
    portable = PortableElasticNetModel(params)

    preds_active = np.asarray(model_jl.predict(test_df[FEATURE_COLUMNS]), dtype=float)
    preds_json = np.asarray(portable.predict(test_df[FEATURE_COLUMNS]), dtype=float)
    max_diff = float(np.max(np.abs(preds_active - preds_json)))
    assert max_diff < 1e-12, f"Parity check failed: max_diff={max_diff}"

    y_true = test_df["Close"].to_numpy(dtype=float)
    mae = float(np.mean(np.abs(y_true - preds_active)))
    mse = float(np.mean((y_true - preds_active) ** 2))
    rmse = float(np.sqrt(mse))
    r2 = float(1.0 - np.sum((y_true - preds_active) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))

    print(f"Backend: {backend} | Model built with sklearn: {params['versions']['sklearn']}")
    print(f"Max numerical diff (active vs portable JSON): {max_diff:.2e}")
    print(f"Held-Out Test Metrics (n={len(test_df)}): MAE=Rs.{mae:.2f} | MSE={mse:.2f} | RMSE=Rs.{rmse:.2f} | R2={r2:.4f}")
    tail = test_df[["Date", "Open", "Close"]].tail(3).copy()
    tail["Predicted_Close"] = preds_active[-3:]
    print("\nLatest 3 Held-Out Month Predictions:")
    for _, r in tail.iterrows():
        print(
            f"  {r['Date'].strftime('%b-%Y')}: Open=Rs.{r['Open']:.2f} | "
            f"Actual=Rs.{r['Close']:.2f} | Predicted=Rs.{r['Predicted_Close']:.2f}"
        )


if __name__ == "__main__":
    run_self_check()
