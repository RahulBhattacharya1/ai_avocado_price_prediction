import json
import joblib
import pandas as pd
import streamlit as st
from datetime import date

# -------------------------
# Load model & metadata
# -------------------------
MODEL_PATH = "models/avocado_price_model.pkl"
META_PATH = "models/metadata.json"

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    return model, meta

model, meta = load_assets()

st.title("Avocado Price Predictor")

st.write("Enter inputs and click Predict. "
         "This model uses volumes, bag counts, seasonality, and region/type.")

# -------------------------
# UI controls
# -------------------------
# Numeric inputs
num_defaults = {
    "Total Volume": 1_000_00.0,   # feel free to change defaults
    "4046": 30_000.0,
    "4225": 30_000.0,
    "4770": 2_000.0,
    "Total Bags": 60_000.0,
    "Small Bags": 45_000.0,
    "Large Bags": 14_000.0,
    "XLarge Bags": 1_000.0,
}
col1, col2 = st.columns(2)

with col1:
    total_volume = st.number_input("Total Volume", min_value=0.0, value=float(num_defaults["Total Volume"]), step=1000.0)
    plu_4046 = st.number_input("4046", min_value=0.0, value=float(num_defaults["4046"]), step=100.0)
    plu_4225 = st.number_input("4225", min_value=0.0, value=float(num_defaults["4225"]), step=100.0)
    plu_4770 = st.number_input("4770", min_value=0.0, value=float(num_defaults["4770"]), step=50.0)

with col2:
    total_bags = st.number_input("Total Bags", min_value=0.0, value=float(num_defaults["Total Bags"]), step=1000.0)
    small_bags = st.number_input("Small Bags", min_value=0.0, value=float(num_defaults["Small Bags"]), step=500.0)
    large_bags = st.number_input("Large Bags", min_value=0.0, value=float(num_defaults["Large Bags"]), step=100.0)
    xlarge_bags = st.number_input("XLarge Bags", min_value=0.0, value=float(num_defaults["XLarge Bags"]), step=10.0)

# Date (for seasonality features)
d = st.date_input("Date (for seasonality)", value=date(2017, 6, 15))

# Type & Region
type_choice = st.selectbox("Type", options=meta["types"], index=0)
region_choice = st.selectbox("Region", options=meta["regions"], index=0)

# -------------------------
# Build feature row to match training columns
# -------------------------
def make_feature_row():
    # seasonality numeric features derived from the chosen date
    year_from_date = d.year
    month = d.month
    week = pd.Timestamp(d).isocalendar().week

    base = {
        "Total Volume": total_volume,
        "4046": plu_4046,
        "4225": plu_4225,
        "4770": plu_4770,
        "Total Bags": total_bags,
        "Small Bags": small_bags,
        "Large Bags": large_bags,
        "XLarge Bags": xlarge_bags,
        "year_from_date": year_from_date,
        "month": month,
        "week": int(week),
    }

    # Start a zero row for all expected columns
    row = pd.Series(0.0, index=pd.Index(meta["feature_columns"], name="feature"))

    # Fill numeric inputs
    for k, v in base.items():
        if k in row.index:
            row[k] = float(v)

    # Turn on the correct type & region dummy columns
    type_col_name = f"{meta['type_dummy_prefix']}{type_choice}"
    region_col_name = f"{meta['region_dummy_prefix']}{region_choice}"

    if type_col_name in row.index:
        row[type_col_name] = 1.0
    if region_col_name in row.index:
        row[region_col_name] = 1.0

    # Return as single-row DataFrame with columns in the exact order used in training
    return pd.DataFrame([row.values], columns=row.index)

if st.button("Predict"):
    X_new = make_feature_row()
    pred = float(model.predict(X_new)[0])
    st.success(f"Predicted AveragePrice: ${pred:.2f}")
