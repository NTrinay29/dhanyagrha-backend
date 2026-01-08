# api.py - FastAPI backend with market summary (gainers/losers/advisory) and predict endpoint
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.preprocessing import MinMaxScaler
from typing import List, Dict, Any, Optional

# Import the crop metadata and helper functions from your uploaded Streamlit ui.py
# Make sure ui.py is in the same directory or in PYTHONPATH.
from ui import crop_info, wpi_dicts, load_crop_data, wpi_table_to_df, calculate_accuracy_metrics

app = FastAPI(title="Dhanyagrha API (market + predict)")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Response models
class PredictResponse(BaseModel):
    months: List[str]
    forecast: List[Optional[float]]
    accuracy: Optional[Dict[str, Any]] = None

class MarketSummaryResponse(BaseModel):
    forecast_months: List[str]
    forecasts: Dict[str, List[Optional[float]]]  # crop -> list of prices
    gainers_losers: Dict[str, Dict[str, List[Dict[str, Any]]]]  # month -> {'gainers': [...], 'losers': [...]}
    recommendations: Dict[str, List[str]]  # crop -> list of recs per month
    accuracy: Dict[str, Optional[Dict[str, Any]]]

# Helper: fix forecast date start (Option A)
def make_forecast_months(start_year: int = 2025, start_month: int = 12, months: int = 6):
    start_date = pd.Timestamp(year=start_year, month=start_month, day=1)
    return [(start_date + pd.DateOffset(months=i)).strftime("%Y-%m") for i in range(months)]

# Core forecasting function for a single crop (returns hybrid forecast array and accuracy)
def forecast_for_crop(crop: str, months: int = 6):
    # Validate crop
    if crop not in crop_info:
        raise ValueError("Unknown crop")

    # Load price data
    price_df = load_crop_data(crop_info[crop]["file"])
    if price_df.empty:
        return [None]*months, None

    # WPI
    wpi_df = wpi_table_to_df(wpi_dicts[crop])

    # merge on month
    price_df["Month"] = price_df["Date"].dt.to_period("M").dt.to_timestamp()
    merged_df = pd.merge(price_df, wpi_df, left_on="Month", right_on="Date", how="left")
    merged_df.drop(columns=["Month", "Date_y"], inplace=True, errors="ignore")
    merged_df.rename(columns={"Date_x": "Date"}, inplace=True)
    merged_df.dropna(inplace=True)
    if merged_df.empty:
        return [None]*months, None

    # Ensure numeric and enough rows
    merged_df = merged_df.reset_index(drop=True)
    merged_df[["Price", "WPI"]] = merged_df[["Price", "WPI"]].apply(pd.to_numeric, errors="coerce")
    merged_df.dropna(inplace=True)
    if len(merged_df) < 5:
        return [None]*months, None

    # Scale
    scaler = MinMaxScaler()
    merged_df[["Price", "WPI"]] = scaler.fit_transform(merged_df[["Price", "WPI"]])

    # Create lag features
    def create_features(data, n_lags=3):
        df_feat = data.copy()
        for lag in range(1, n_lags+1):
            df_feat[f"Price_lag_{lag}"] = df_feat["Price"].shift(lag)
            df_feat[f"WPI_lag_{lag}"] = df_feat["WPI"].shift(lag)
        df_feat = df_feat.dropna().reset_index(drop=True)
        return df_feat

    df_features = create_features(merged_df, 3)
    if df_features.empty or len(df_features) < 10:
        return [None]*months, None

    # Train/test split and model
    train_size = int(len(df_features)*0.85)
    train, test = df_features[:train_size], df_features[train_size:]
    feature_cols = [f"Price_lag_{i}" for i in range(1,4)] + [f"WPI_lag_{i}" for i in range(1,4)]
    X_train, y_train = train[feature_cols], train["Price"]
    X_test, y_test = test[feature_cols], test["Price"]

    model = XGBRegressor(objective="reg:squarederror", n_estimators=120, random_state=42, learning_rate=0.09)
    model.fit(X_train, y_train)

    # accuracy
    accuracy_metrics = None
    try:
        test_pred_scaled = model.predict(X_test)
        test_pred = scaler.inverse_transform(
            np.hstack([test_pred_scaled.reshape(-1,1), np.zeros_like(test_pred_scaled.reshape(-1,1))])
        )[:,0]
        actual_prices = scaler.inverse_transform(
            np.hstack([y_test.values.reshape(-1,1), np.zeros_like(y_test.values.reshape(-1,1))])
        )[:,0]
        accuracy_metrics = calculate_accuracy_metrics(actual_prices, test_pred)
    except Exception:
        accuracy_metrics = None

    # Holt-Winters on unscaled
    hw_forecast = np.zeros(months)
    try:
        hw_series = merged_df.copy()
        hw_series["Price_unscaled"] = scaler.inverse_transform(merged_df[["Price","WPI"]])[:,0]
        hw_model = ExponentialSmoothing(hw_series["Price_unscaled"], trend="add", seasonal="add", seasonal_periods=12).fit()
        hw_forecast = hw_model.forecast(months)
    except Exception:
        hw_forecast = np.zeros(months)

    # recursive xgb forecast (in scaled space)
    last_row = df_features.iloc[-1:].copy()
    xgb_forecast_scaled = []
    current = last_row.copy()

    for i in range(months):
        vals = []
        # price lags and wpi lags interleaved, following your existing feature layout
        for lag in (1,2,3):
            if lag == 1:
                vals.append(current["Price"].values[0])
            else:
                idx = -lag + 1
                if len(xgb_forecast_scaled) >= abs(idx):
                    vals.append(xgb_forecast_scaled[idx])
                else:
                    vals.append(current[f"Price_lag_{lag}"].values[0])

            # wpi lag: use last known wpi (safe fallback)
            wpi_val = current["WPI"].values[0] if "WPI" in current.columns else (wpi_df["WPI"].values[-1] if len(wpi_df)>0 else 0)
            vals.append(wpi_val)

        pred_df = pd.DataFrame([vals], columns=feature_cols)
        try:
            pred_scaled = float(model.predict(pred_df)[0])
        except Exception:
            pred_scaled = 0.0
        xgb_forecast_scaled.append(pred_scaled)

        # update current row for next iteration
        current = pd.DataFrame([{
            "Price": pred_scaled,
            "WPI": wpi_val,
            "Price_lag_1": pred_scaled,
            "Price_lag_2": current["Price_lag_1"].values[0] if "Price_lag_1" in current.columns else pred_scaled,
            "Price_lag_3": current["Price_lag_2"].values[0] if "Price_lag_2" in current.columns else pred_scaled,
            "WPI_lag_1": wpi_val,
            "WPI_lag_2": wpi_val,
            "WPI_lag_3": wpi_val
        }])

    # inverse scale xgb forecast
    try:
        dummy_wpi = np.zeros((months,1))
        xgb_forecast = scaler.inverse_transform(
            np.hstack([np.array(xgb_forecast_scaled).reshape(-1,1), dummy_wpi])
        )[:,0]
    except Exception:
        xgb_forecast = np.zeros(months)

    hybrid_forecast = (np.array(xgb_forecast) + np.array(hw_forecast)) / 2.0
    hybrid_forecast = [float(round(x,2)) for x in hybrid_forecast]

    return hybrid_forecast, accuracy_metrics

# Endpoint: predict single crop (keeps Option A fixed start date)
@app.get("/predict", response_model=PredictResponse)
def predict(crop: str = Query(...), months: int = Query(6, ge=1, le=36)):
    try:
        forecast, acc = forecast_for_crop(crop, months)
    except ValueError:
        raise HTTPException(status_code=400, detail="Unknown crop")

    months_list = make_forecast_months(months=months)
    return PredictResponse(months=months_list, forecast=forecast, accuracy=acc)

# Endpoint: market summary for all crops (forecasts, gainers/losers, advice)
@app.get("/market", response_model=MarketSummaryResponse)
def market_summary(months: int = Query(6, ge=1, le=36)):
    crops = list(crop_info.keys())
    forecast_months = make_forecast_months(months=months)

    forecasts = {}
    accuracy = {}
    recommendations = {}

    # get forecasts & accuracies
    for crop in crops:
        fct, acc = forecast_for_crop(crop, months)
        forecasts[crop] = fct
        accuracy[crop] = acc

        # recommendations per crop (same rules as your ui.py)
        recs = []
        for i in range(len(fct)):
            if fct[i] is None:
                recs.append("No Data")
                continue
            if i == 0:
                recs.append("Start Planning")
            else:
                prev = fct[i-1] if fct[i-1] is not None else fct[i]
                change = fct[i] - prev if prev is not None else 0
                if change > 300:
                    recs.append("Hold")
                elif change < -300:
                    recs.append("Sell")
                else:
                    recs.append("Stable")
        recommendations[crop] = recs

    # Build DataFrame for gainers/losers calculation (rows=crops, cols=months)
    forecast_df = pd.DataFrame([forecasts[crop] for crop in crops], index=crops, columns=forecast_months)

    gainers_losers = {}

    # for each forecast month from second onwards compute changes vs previous
    for idx in range(1, len(forecast_months)):
        month = forecast_months[idx]
        prev = forecast_months[idx-1]
        # compute change; handle None
        def diff(a,b):
            try:
                if a is None or b is None: return np.nan
                return a - b
            except:
                return np.nan
        changes = forecast_df[month] - forecast_df[prev]
        changes = changes.replace([np.inf, -np.inf], np.nan)
        # sort ignoring nan
        top_gainers = changes.sort_values(ascending=False).dropna().head(3)
        top_losers = changes.sort_values(ascending=True).dropna().head(3)

        gainers_losers[month] = {
            "gainers": [{"crop": c, "change": float(round(int(v),0)) if not np.isnan(v) else None} for c,v in top_gainers.items()],
            "losers": [{"crop": c, "change": float(round(int(v),0)) if not np.isnan(v) else None} for c,v in top_losers.items()]
        }

    return MarketSummaryResponse(
        forecast_months=forecast_months,
        forecasts=forecasts,
        gainers_losers=gainers_losers,
        recommendations=recommendations,
        accuracy=accuracy
    )

# Root
@app.get("/")
def root():
    return {"message": "Dhanyagrha API is running. Use /docs for interactive API."}
