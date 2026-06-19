import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import matplotlib.pyplot as plt

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Retail Demand Forecasting",
    page_icon="📈",
    layout="wide"
)

# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/processed_train.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_resource
def load_model():
    return joblib.load("models/xgboost_model.pkl")

df = load_data()
model = load_model()

# ==================================================
# HEADER
# ==================================================

st.title("📈 Retail Demand Forecasting System")
st.markdown(
    "Predict future product demand and receive inventory recommendations."
)

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("Forecast Inputs")

    store = st.selectbox(
        "Select Store",
        sorted(df["store"].unique())
    )

    item = st.selectbox(
        "Select Item",
        sorted(df["item"].unique())
    )

    forecast_date = st.date_input(
        "Forecast Date"
    )

# ==================================================
# FILTER DATA
# ==================================================

filtered_df = df[
    (df["store"] == store) &
    (df["item"] == item)
].copy()

filtered_df = filtered_df.sort_values("date")

# ==================================================
# STORE / ITEM SUMMARY
# ==================================================

col1, col2 = st.columns(2)

with col1:
    st.info(f"🏪 Store: {store}")

with col2:
    st.info(f"📦 Item: {item}")

# ==================================================
# SALES STATISTICS
# ==================================================

st.subheader("Sales Statistics")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Average Sales",
        round(filtered_df["sales"].mean(), 2)
    )

with col2:
    st.metric(
        "Maximum Sales",
        int(filtered_df["sales"].max())
    )

with col3:
    st.metric(
        "Minimum Sales",
        int(filtered_df["sales"].min())
    )

# ==================================================
# HISTORICAL TREND
# ==================================================

st.subheader("Historical Sales Trend")

fig = px.line(
    filtered_df,
    x="date",
    y="sales",
    title=f"Store {store} - Item {item} Sales Trend"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==================================================
# CREATE FEATURES
# ==================================================

sales_series = filtered_df["sales"]

if len(sales_series) < 365:
    st.error("Not enough historical data available.")
    st.stop()

lag_7 = sales_series.iloc[-7]
lag_14 = sales_series.iloc[-14]
lag_28 = sales_series.iloc[-28]
lag_365 = sales_series.iloc[-365]

rolling_mean_7 = sales_series.tail(7).mean()
rolling_mean_14 = sales_series.tail(14).mean()
rolling_mean_28 = sales_series.tail(28).mean()

expanding_mean = sales_series.mean()

# ==================================================
# DATE FEATURES
# ==================================================

forecast_date = pd.to_datetime(forecast_date)

year = forecast_date.year
month = forecast_date.month
quarter = forecast_date.quarter

weekofyear = int(
    forecast_date.isocalendar().week
)

dayofweek = forecast_date.dayofweek
dayofmonth = forecast_date.day
dayofyear = forecast_date.dayofyear

is_weekend = int(dayofweek >= 5)

month_sin = np.sin(
    2 * np.pi * month / 12
)

month_cos = np.cos(
    2 * np.pi * month / 12
)

dow_sin = np.sin(
    2 * np.pi * dayofweek / 7
)

dow_cos = np.cos(
    2 * np.pi * dayofweek / 7
)

# ==================================================
# PREDICT
# ==================================================

if st.button("Predict Demand"):

    input_data = pd.DataFrame({

        "store": [store],
        "item": [item],

        "year": [year],
        "month": [month],
        "quarter": [quarter],
        "weekofyear": [weekofyear],
        "dayofweek": [dayofweek],
        "dayofmonth": [dayofmonth],
        "dayofyear": [dayofyear],

        "is_weekend": [is_weekend],

        "month_sin": [month_sin],
        "month_cos": [month_cos],

        "dow_sin": [dow_sin],
        "dow_cos": [dow_cos],

        "lag_7": [lag_7],
        "lag_14": [lag_14],
        "lag_28": [lag_28],
        "lag_365": [lag_365],

        "rolling_mean_7": [rolling_mean_7],
        "rolling_mean_14": [rolling_mean_14],
        "rolling_mean_28": [rolling_mean_28],

        "expanding_mean": [expanding_mean]
    })

    prediction = model.predict(input_data)[0]

    st.divider()

    st.subheader("Forecast Result")

    st.metric(
        label="Predicted Demand",
        value=f"{prediction:.0f} Units"
    )

    # ==============================================
    # INVENTORY RECOMMENDATION
    # ==============================================

    avg_sales = filtered_df["sales"].mean()

    st.subheader("Inventory Recommendation")

    if prediction > avg_sales * 1.20:

        st.warning(
            "High demand expected. Increase inventory levels."
        )

    elif prediction > avg_sales * 0.80:

        st.info(
            "Demand expected to remain stable. Maintain current inventory."
        )

    else:

        st.error(
            "Low demand expected. Avoid overstocking."
        )

    # ==============================================
    # FEATURE IMPORTANCE
    # ==============================================

    if hasattr(model, "feature_importances_"):

        st.subheader("Feature Importance")

        importance_df = pd.DataFrame({
            "Feature": input_data.columns,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=True
        )

        fig2, ax = plt.subplots(figsize=(8, 6))

        ax.barh(
            importance_df["Feature"],
            importance_df["Importance"]
        )

        ax.set_title("XGBoost Feature Importance")

        st.pyplot(fig2)

# ==================================================
# MODEL INFORMATION
# ==================================================

st.divider()

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("MAE",6.034049)

with col2:
    st.metric("RMSE", 7.839503)

with col3:
    st.metric("R² Score", 	0.938269)

st.divider()

st.subheader("About This Model")

st.write(
    """
This forecasting system uses an XGBoost model trained on historical retail sales data.

Features used:

- Store information
- Item information
- Calendar features
- Lag sales features
- Rolling averages
- Long-term demand trends

The model predicts future sales demand to support inventory planning,
stock optimization, and business decision-making.
"""
)