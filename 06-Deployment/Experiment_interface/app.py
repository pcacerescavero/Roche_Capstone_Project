import os
import boto3
import polars as pl
import pandas as pd
import streamlit as st
import plotly.express as px
from datetime import datetime

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Lab Experiment Intelligence Platform",
    page_icon="🧪",
    layout="wide"
)

# --------------------------------------------------
# AWS Configuration
# --------------------------------------------------
s3 = boto3.client("s3")

BUCKET = os.environ["AWS_S3_BUCKET_NAME"]
GOLD_LAYER = os.environ["AWS_S3_GOLD_LAYER"]
DASHBOARD_FOLDER = os.environ["AWS_S3_GOLD_LAYER_DASHBOARD_DATA"]

PREFIX = f"{GOLD_LAYER}/{DASHBOARD_FOLDER}/"

# --------------------------------------------------
# Load Latest Dataset
# --------------------------------------------------
@st.cache_data(ttl=300)
def load_dataset():
    """
    Loads the latest predictions dataset from S3 and returns it as a Polars DataFrame along with the last modified timestamp.
    """
    file_key = f"{PREFIX}latest_predictions.parquet"

    try:
        obj = s3.get_object(Bucket=BUCKET, Key=file_key)
    except s3.exceptions.NoSuchKey:
        st.error("latest_predictions.parquet not found in S3.")
        st.stop()

    df = pl.read_parquet(obj["Body"])

    # Optional: fetch object metadata for last modified timestamp
    metadata = s3.head_object(Bucket=BUCKET, Key=file_key)
    last_modified = metadata["LastModified"]

    return last_modified, df

def clean_column_names(df: pd.DataFrame):
    """
    Standardize column names for easier access and visualization.
    """
    df.columns = (
        df.columns
        .str.strip()
        .str.replace("_", " ", regex=False)
        .str.replace("-", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )
    return df

last_updated, df = load_dataset()
df_pd = df.to_pandas()
df_pd = clean_column_names(df_pd)

# --------------------------------------------------
# Schema Validation
# --------------------------------------------------
required_columns = [
    "Experiment Id",
    "Experiment Type",
    "Priority Level",
    "Experiment At Risk Score",
    "Experiment At Risk",
    "Instrument Type"
]

missing = [col for col in required_columns if col not in df_pd.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.write("Available columns:", df_pd.columns.tolist())
    st.stop()

# Ensure numeric safety
df_pd["Experiment At Risk Score"] = pd.to_numeric(
    df_pd["Experiment At Risk Score"],
    errors="coerce"
)

df_pd["Experiment At Risk"] = pd.to_numeric(
    df_pd["Experiment At Risk"],
    errors="coerce"
)

# --------------------------------------------------
# Sidebar Filters
# --------------------------------------------------
st.sidebar.header("🔎 Filter Experiments")

experiment_types = st.sidebar.multiselect(
    "Experiment Type",
    sorted(df_pd["Experiment Type"].dropna().unique()),
    default=sorted(df_pd["Experiment Type"].dropna().unique())
)

priority_levels = st.sidebar.multiselect(
    "Priority Level",
    sorted(df_pd["Priority Level"].dropna().unique()),
    default=sorted(df_pd["Priority Level"].dropna().unique())
)

risk_range = st.sidebar.slider(
    "Experiment At Risk Score",
    float(df_pd["Experiment At Risk Score"].min()),
    float(df_pd["Experiment At Risk Score"].max()),
    (
        float(df_pd["Experiment At Risk Score"].min()),
        float(df_pd["Experiment At Risk Score"].max())
    )
)

only_at_risk = st.sidebar.checkbox("Show Only At-Risk Experiments")

filtered = df_pd[
    (df_pd["Experiment Type"].isin(experiment_types)) &
    (df_pd["Priority Level"].isin(priority_levels)) &
    (df_pd["Experiment At Risk Score"].between(risk_range[0], risk_range[1]))
]

if only_at_risk:
    filtered = filtered[filtered["Experiment At Risk"] == 1]

# --------------------------------------------------
# Header
# --------------------------------------------------
st.title("🧪 Lab Experiment Risk Intelligence Platform")
st.caption(f"Last Updated: {last_updated.strftime('%Y-%m-%d %H:%M:%S UTC')}")

# --------------------------------------------------
# KPI Section
# --------------------------------------------------
total = len(filtered)
at_risk = len(filtered[filtered["Experiment At Risk"] == 1])
avg_risk = round(filtered["Experiment At Risk Score"].mean(), 2)

k1, k2, k3 = st.columns(3)
k1.metric("Experiments (Filtered)", total)
k2.metric("At Risk", at_risk)
k3.metric("Avg Risk Score", avg_risk)

# --------------------------------------------------
# Tableau Dashboard Embed
# --------------------------------------------------
st.divider()
st.subheader("📊 Advanced Analytics Dashboard")

tableau_html = """
<div class='tableauPlaceholder' id='viz1' style='position: relative'>
    <object class='tableauViz'>
        <param name='host_url' value='https://public.tableau.com/' />
        <param name='name' value='MedicalSupplierAnalysis/Dashboard1' />
        <param name='tabs' value='no' />
        <param name='toolbar' value='yes' />
    </object>
</div>
<script type='text/javascript'>
    var divElement = document.getElementById('viz1');
    var vizElement = divElement.getElementsByTagName('object')[0];
    vizElement.style.width='100%';
    vizElement.style.height='850px';
    var scriptElement = document.createElement('script');
    scriptElement.src = 'https://public.tableau.com/javascripts/api/viz_v1.js';
    vizElement.parentNode.insertBefore(scriptElement, vizElement);
</script>
"""

st.components.v1.html(tableau_html, height=850, scrolling=False)

# --------------------------------------------------
# Risk Intelligence Analysis
# --------------------------------------------------
st.divider()
st.subheader("📊 Risk Intelligence Insights")

col1, col2 = st.columns(2)

# --------------------------------------------------
# Top Risk Drivers (Correlation Analysis)
# --------------------------------------------------
with col1:

    numeric_cols = filtered.select_dtypes(include="number").columns.tolist()

    if "Operational Risk Score" in numeric_cols:
        corr = (
            filtered[numeric_cols]
            .corr()["Operational Risk Score"]
            .drop("Operational Risk Score")
            .abs()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        corr.columns = ["Feature", "Correlation Strength"]

        fig_corr = px.bar(
            corr,
            x="Correlation Strength",
            y="Feature",
            orientation="h",
            title="Top Risk Drivers (Correlation to Risk Score)"
        )

        fig_corr.update_layout(yaxis=dict(autorange="reversed"))

        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("Operational Risk Score not available for correlation analysis.")

# --------------------------------------------------
# Risk by Priority Level
# --------------------------------------------------
with col2:

    risk_by_priority = (
        filtered.groupby("Priority Level")["Operational Risk Score"]
        .mean()
        .reset_index()
        .sort_values("Operational Risk Score", ascending=False)
    )

    fig_priority = px.bar(
        risk_by_priority,
        x="Priority Level",
        y="Operational Risk Score",
        title="Average Risk by Priority Level"
    )

    st.plotly_chart(fig_priority, use_container_width=True)

# --------------------------------------------------
# High Risk Experiments Table
# --------------------------------------------------
st.divider()
st.subheader("🚨 High Risk Experiments")

top_risk = filtered.sort_values(
    "Experiment At Risk Score",
    ascending=False
).head(25)

st.dataframe(top_risk, use_container_width=True)

# --------------------------------------------------
# Drill-Down Section
# --------------------------------------------------
st.divider()
st.subheader("🔬 Experiment Drill-Down")

if len(filtered) > 0:

    selected_id = st.selectbox(
        "Select Experiment",
        sorted(filtered["Experiment Id"].unique())
    )

    selected_exp = filtered[
        filtered["Experiment Id"] == selected_id
    ].iloc[0]

    # --------------------------------------------------
    # Top-Level Risk Metrics
    # --------------------------------------------------
    st.markdown("### 🚨 Risk Overview")

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Operational Risk Score",
        round(selected_exp["Operational Risk Score"], 2)
    )

    r2.metric(
        "At Risk",
        "Yes" if selected_exp["Experiment At Risk"] == 1 else "No"
    )

    r3.metric(
        "Workflow Overrun Ratio",
        round(selected_exp.get("Workflow Overrun Ratio", 0), 2)
    )

    # --------------------------------------------------
    # Timing Metrics
    # --------------------------------------------------
    st.markdown("### ⏱ Timing Analysis")

    t1, t2, t3 = st.columns(3)

    t1.metric(
        "Expected Duration",
        round(selected_exp.get("Total Expected Duration", 0), 2)
    )

    t2.metric(
        "Actual Duration",
        round(selected_exp.get("Total Actual Duration", 0), 2)
    )

    t3.metric(
        "Idle Time (Min)",
        round(selected_exp.get("Total Idle Time Min", 0), 2)
    )

    # --------------------------------------------------
    # Environment Metrics
    # --------------------------------------------------
    st.markdown("### 🌡 Environment Conditions")

    e1, e2, e3 = st.columns(3)

    e1.metric(
        "Avg Temperature (°C)",
        round(selected_exp.get("Avg Temperature C", 0), 2)
    )

    e2.metric(
        "Temperature Range",
        round(selected_exp.get("Temperature Range", 0), 2)
    )

    e3.metric(
        "Avg Humidity (%)",
        round(selected_exp.get("Avg Humidity Pct", 0), 2)
    )

    # --------------------------------------------------
    # Operational Load
    # --------------------------------------------------
    st.markdown("### 🏭 Operational Load")

    o1, o2, o3 = st.columns(3)

    o1.metric(
        "Avg Scientist Workload",
        round(selected_exp.get("Avg Scientist Workload", 0), 2)
    )

    o2.metric(
        "Avg Users Waiting",
        round(selected_exp.get("Avg Users Waiting", 0), 2)
    )

    o3.metric(
        "Error Rate",
        round(selected_exp.get("Error Rate", 0), 4)
    )

    # --------------------------------------------------
    # Expandable Full Raw Record
    # --------------------------------------------------
    with st.expander("View Full Experiment Record"):
        st.dataframe(
            pd.DataFrame(selected_exp).T.rename(columns={0: "Value"}),
            use_container_width=True
        )

else:
    st.info("No experiments match current filters.")

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.divider()
st.caption(
    "Powered by AWS Event-Driven MLOps | MLflow Model Versioning | "
    "Real-Time Operational Risk Intelligence"
)