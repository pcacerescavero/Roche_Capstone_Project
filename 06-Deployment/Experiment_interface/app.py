import os
import boto3
import polars as pl
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Lab Experiment Intelligence Platform",
    page_icon="🧪",
    layout="wide"
)

# --------------------------------------------------
# AWS CONFIG
# --------------------------------------------------
s3 = boto3.client("s3")

BUCKET = os.environ["AWS_S3_BUCKET_NAME"]
GOLD_LAYER = os.environ["AWS_S3_GOLD_LAYER"]
DASHBOARD_FOLDER = os.environ["AWS_S3_GOLD_LAYER_DASHBOARD_DATA"]

PREFIX = f"{GOLD_LAYER}/{DASHBOARD_FOLDER}/"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
@st.cache_data(ttl=300)
def load_dataset():
    response = s3.list_objects_v2(Bucket=BUCKET, Prefix=PREFIX)

    files = [obj for obj in response.get("Contents", [])
             if obj["Key"].endswith("latest_predictions.parquet")]

    if not files:
        st.error("No dashboard dataset found.")
        st.stop()

    latest = files[0]
    obj = s3.get_object(Bucket=BUCKET, Key=latest["Key"])
    df = pl.read_parquet(obj["Body"])
    return latest["LastModified"], df

last_updated, df = load_dataset()
df_pd = df.to_pandas()

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------
st.sidebar.header("🔎 Filter Experiments")

experiment_types = st.sidebar.multiselect(
    "Experiment Type",
    sorted(df_pd["experiment_type"].unique()),
    default=df_pd["experiment_type"].unique()
)

priority_levels = st.sidebar.multiselect(
    "Priority Level",
    sorted(df_pd["priority_level"].unique()),
    default=df_pd["priority_level"].unique()
)

risk_range = st.sidebar.slider(
    "Risk Score Range",
    float(df_pd["experiment_at_risk_score"].min()),
    float(df_pd["experiment_at_risk_score"].max()),
    (float(df_pd["experiment_at_risk_score"].min()),
     float(df_pd["experiment_at_risk_score"].max()))
)

only_at_risk = st.sidebar.checkbox("Show Only At-Risk Experiments")

filtered = df_pd[
    (df_pd["experiment_type"].isin(experiment_types)) &
    (df_pd["priority_level"].isin(priority_levels)) &
    (df_pd["experiment_at_risk_score"].between(risk_range[0], risk_range[1]))
]

if only_at_risk:
    filtered = filtered[filtered["experiment_at_risk"] == 1]

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("🧪 Lab Experiment Risk Intelligence Platform")
st.caption(f"Last Updated: {last_updated.strftime('%Y-%m-%d %H:%M:%S UTC')}")

# --------------------------------------------------
# KPI SECTION
# --------------------------------------------------
total = len(filtered)
at_risk = len(filtered[filtered["experiment_at_risk"] == 1])
avg_risk = round(filtered["experiment_at_risk_score"].mean(), 2)

k1, k2, k3 = st.columns(3)
k1.metric("Experiments (Filtered)", total)
k2.metric("At Risk", at_risk)
k3.metric("Avg Risk Score", avg_risk)

st.divider()

# --------------------------------------------------
# RISK DISTRIBUTION
# --------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    fig = px.histogram(
        filtered,
        x="experiment_at_risk_score",
        nbins=30,
        title="Risk Score Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    risk_by_instrument = (
        filtered.groupby("instrument_type")["experiment_at_risk_score"]
        .mean()
        .reset_index()
    )
    fig2 = px.bar(
        risk_by_instrument,
        x="instrument_type",
        y="experiment_at_risk_score",
        title="Avg Risk by Instrument"
    )
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# --------------------------------------------------
# TOP RISK TABLE
# --------------------------------------------------
st.subheader("🚨 High Risk Experiments")

top_risk = filtered.sort_values(
    "experiment_at_risk_score",
    ascending=False
).head(25)

st.dataframe(top_risk, use_container_width=True)

# --------------------------------------------------
# DRILL-DOWN SECTION
# --------------------------------------------------
st.subheader("🔬 Experiment Drill-Down")

selected_id = st.selectbox(
    "Select Experiment",
    filtered["experiment_id"].unique()
)

selected_exp = filtered[
    filtered["experiment_id"] == selected_id
]

st.write(selected_exp.T)

# --------------------------------------------------
# RISK DRIVER HEATMAP
# --------------------------------------------------
st.subheader("🔥 Risk Driver Heatmap")

driver_cols = [
    "workflow_overrun_ratio",
    "error_rate",
    "avg_predicted_time_to_free_min",
    "any_reagent_issue",
    "frac_critical_priority_in_queue"
]

heatmap_data = filtered[driver_cols].corr()

fig_heat = px.imshow(
    heatmap_data,
    text_auto=True,
    title="Correlation Between Operational Drivers"
)

st.plotly_chart(fig_heat, use_container_width=True)

# --------------------------------------------------
# TABLEAU EMBED (FIXED HEIGHT)
# --------------------------------------------------
st.divider()
st.subheader("📊 Advanced Analytics")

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
    vizElement.style.height='900px';
    var scriptElement = document.createElement('script');
    scriptElement.src = 'https://public.tableau.com/javascripts/api/viz_v1.js';
    vizElement.parentNode.insertBefore(scriptElement, vizElement);
</script>
"""

st.components.v1.html(tableau_html, height=900, scrolling=False)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption(
    "Powered by AWS Event-Driven MLOps | Real-Time Risk Monitoring | MLflow Versioned Models"
)
