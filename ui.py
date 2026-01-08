# ui.py - minimal helper module for Dhanyagrha
from wpi_data import wpi_dicts
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Minimal crop_info (files must be provided in backend folder)
crop_info = {
    
    "Black Pepper": {"file": "pepper.xls", "image": "pepper.png", "markdown": "Black Pepper info"},
    "Copra": {"file": "copra.xls", "image": "copra.png", "markdown": "Copra info"},
    "Groundnut": {"file": "Groundnut.xls", "image": "grountnut.png", "markdown": "Groundnut info"},
    "Maize": {"file": "maize.xls", "image": "maize.jpg", "markdown": "Maize info"},
    "Mustard": {"file": "Mustard.xls", "image": "mustard.jpg", "markdown": "Mustard info"},
    "Ragi": {"file": "Ragi.xls", "image": "ragi.jpg", "markdown": "Ragi info"},
    "Rice": {"file": "Rice.xls", "image": "rice.jpg", "markdown": "Rice info"},
    "Turmeric": {"file": "Turmeric.xls", "image": "turmeric.jpg", "markdown": "Turmeric info"},
    "Wheat": {"file": "wheat.xls", "image": "wheat.jpg", "markdown": "Wheat info"}
}

# Example small WPI for demonstration


def wpi_table_to_df(wpi_dict):
    records = []
    for year, values in wpi_dict.items():
        for month, wpi in enumerate(values):
            records.append({"Date": pd.Timestamp(year=year, month=month+1, day=1), "WPI": wpi})
    return pd.DataFrame(records)

def load_crop_data(file_path):
    try:
        # Load Excel or HTML
        try:
            df_list = pd.read_html(file_path)
            df = df_list[0]
        except Exception:
            df = pd.read_excel(file_path)

        # Your actual real columns
        date_col = "Price Date"
        price_col = "Modal Price (Rs./Quintal)"

        # Ensure these columns exist
        if date_col not in df.columns or price_col not in df.columns:
            raise ValueError(f"Columns not found in file: {df.columns}")

        df = df[[date_col, price_col]].copy()
        df.columns = ["Date", "Price"]

        # Clean date
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

        # Drop empty rows
        df = df.dropna().sort_values("Date")

        return df.reset_index(drop=True)

    except Exception as e:
        print("load_crop_data ERROR:", e)
        return pd.DataFrame(columns=["Date", "Price"])


def calculate_accuracy_metrics(actual, predicted):
    if len(actual)==0 or len(predicted)==0:
        return None
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)
    mean_actual = np.mean(actual) if len(actual)>0 else 0
    accuracy_percentage = max(0, min(100, (1 - (rmse / mean_actual)) * 100)) if mean_actual!=0 else 0
    return {'MAE': mae, 'RMSE': rmse, 'R²': r2, 'Accuracy %': accuracy_percentage}
