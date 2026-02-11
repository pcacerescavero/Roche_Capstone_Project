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
# Risk Distribution Analysis
# --------------------------------------------------
st.divider()
st.subheader("📈 Risk Distribution")

col1, col2 = st.columns(2)

with col1:
    fig = px.histogram(
        filtered,
        x="Experiment At Risk Score",
        nbins=30,
        title="Risk Score Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    risk_by_instrument = (
        filtered.groupby("Instrument Type")["Experiment At Risk Score"]
        .mean()
        .reset_index()
    )

    fig2 = px.bar(
        risk_by_instrument,
        x="Instrument Type",
        y="Experiment At Risk Score",
        title="Avg Risk by Instrument"
    )
    st.plotly_chart(fig2, use_container_width=True)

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
        filtered["Experiment Id"].unique()
    )

    selected_exp = filtered[
        filtered["Experiment Id"] == selected_id
    ]

    st.write(selected_exp.T)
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