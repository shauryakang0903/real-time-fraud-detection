import streamlit as st
import pandas as pd
import altair as alt
import os

# Set wide layout and page title
st.set_page_config(page_title="💳 Real-Time Fraud Detection Dashboard", layout="wide")

# Allow large DataFrames to be rendered
pd.set_option("styler.render.max_elements", None)

# Title
st.title("💳 Real-Time Fraud Detection Dashboard")

# Load streamed results
DATA_PATH = "data/streamed_results.csv"

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)

    # Handle possible variations in fraud column name
    fraud_col = None
    for col in df.columns:
        if col.lower() in ["fraud", "is_fraud", "predicted_fraud"]:
            fraud_col = col
            break

    # Display summary metrics
    total = len(df)
    frauds = df[fraud_col].sum() if fraud_col else "N/A"
    st.markdown("### 📊 Summary Metrics")
    col1, col2 = st.columns(2)
    col1.metric("Total Transactions", total)
    col2.metric("Detected Frauds", frauds)

    # Row limit selector
    st.markdown("### 🔍 View Streamed Data")
    max_rows = st.slider("How many rows to display?", min_value=100, max_value=min(total, 10000), value=1000, step=100)
    st.dataframe(df.head(max_rows), use_container_width=True)

    # Chart (Fraud count by step)
    if "step" in df.columns and fraud_col:
        chart = alt.Chart(df).mark_bar().encode(
            x="step:O",
            y=f"{fraud_col}:Q",
            tooltip=["step", fraud_col]
        ).properties(
            title="📈 Fraud Count by Step",
            width=700
        )
        st.altair_chart(chart, use_container_width=True)

else:
    st.warning("⚠️ No streamed results found. Please run the pipeline to generate results.")
