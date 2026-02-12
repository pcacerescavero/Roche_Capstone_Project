import os
import boto3
import polars as pl
import pandas as pd
import streamlit as st
import plotly.express as px

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Lab Experiment Intelligence Platform",
    page_icon="🧪",
    layout="wide"
)

# Force full width layout (fix empty space when sidebar collapses)
st.markdown(
    """
    <style>
        .block-container {
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 100% !important;
        }
    </style>
    """,
    unsafe_allow_html=True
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
# Load Dataset
# --------------------------------------------------
@st.cache_data(ttl=300)
def load_dataset():
    file_key = f"{PREFIX}latest_predictions.parquet"
    obj = s3.get_object(Bucket=BUCKET, Key=file_key)
    df = pl.read_parquet(obj["Body"])
    metadata = s3.head_object(Bucket=BUCKET, Key=file_key)
    return metadata["LastModified"], df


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
df_pd = clean_column_names(df.to_pandas())

# Ensure numeric columns
df_pd["Operational Risk Score"] = pd.to_numeric(
    df_pd["Operational Risk Score"], errors="coerce"
)
df_pd["Experiment At Risk"] = pd.to_numeric(
    df_pd["Experiment At Risk"], errors="coerce"
)

# -----------------------------------------------
# Read Query Parameters (Hyperlinking / Deep Linking)
# -----------------------------------------------

query_params = st.query_params  # Only works in Streamlit >= 1.30

selected_from_url = query_params.get("experiment_id", None)

if selected_from_url:
    if selected_from_url in df_pd["Experiment Id"].values:
        st.session_state["deep_link_experiment"] = selected_from_url

# --------------------------------------------------
# Sidebar Filters (Form-Based)
# --------------------------------------------------
with st.sidebar:

    st.header("🔎 Filter Experiments")

    with st.form("filter_form"):

        experiment_types = st.multiselect(
            "Experiment Type",
            sorted(df_pd["Experiment Type"].dropna().unique()),
            default=sorted(df_pd["Experiment Type"].dropna().unique())
        )

        priority_levels = st.multiselect(
            "Priority Level",
            sorted(df_pd["Priority Level"].dropna().unique()),
            default=sorted(df_pd["Priority Level"].dropna().unique())
        )

        instrument_types = st.multiselect(
            "Instrument Type",
            sorted(df_pd["Instrument Type"].dropna().unique()),
            default=sorted(df_pd["Instrument Type"].dropna().unique())
        )

        experience_levels = st.multiselect(
            "Scientist Experience Level",
            sorted(df_pd["Scientist Experience Level"].dropna().unique()),
            default=sorted(df_pd["Scientist Experience Level"].dropna().unique())
        )

        risk_bucket = st.selectbox(
            "Risk Level",
            ["All", "Low (0–0.3)", "Medium (0.3–0.6)", "High (0.6+)"]
        )

        only_at_risk = st.checkbox("Show Only At-Risk Experiments")

        submitted = st.form_submit_button("Apply Filters")

# --------------------------------------------------
# Filtering Logic
# --------------------------------------------------
filtered = df_pd.copy()

if submitted:

    filtered = filtered[
        (filtered["Experiment Type"].isin(experiment_types)) &
        (filtered["Priority Level"].isin(priority_levels)) &
        (filtered["Instrument Type"].isin(instrument_types)) &
        (filtered["Scientist Experience Level"].isin(experience_levels))
    ]

    if risk_bucket == "Low (0–0.3)":
        filtered = filtered[filtered["Operational Risk Score"] < 0.3]
    elif risk_bucket == "Medium (0.3–0.6)":
        filtered = filtered[
            (filtered["Operational Risk Score"] >= 0.3) &
            (filtered["Operational Risk Score"] < 0.6)
        ]
    elif risk_bucket == "High (0.6+)":
        filtered = filtered[filtered["Operational Risk Score"] >= 0.6]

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

if total > 0:
    at_risk = len(filtered[filtered["Experiment At Risk"] == 1])
    avg_risk = round(filtered["Operational Risk Score"].mean(), 2)
else:
    at_risk = 0
    avg_risk = 0

k1, k2, k3 = st.columns(3)
k1.metric("Experiments (Filtered)", total)
k2.metric("At Risk", at_risk)
k3.metric("Avg Risk Score", avg_risk)

# --------------------------------------------------
# Tableau Advanced Analytics Dashboard
# --------------------------------------------------
st.divider()
st.subheader("📊 Advanced Analytics Dashboard")

tableau_html = """
<div class='tableauPlaceholder' id='vizTableau' style='width: 100%;'>
    <noscript>
        <a href='#'>
            <img alt='Dashboard'
                 src='https://public.tableau.com/static/images/Me/MedicalSupplierAnalysis/Dashboard1/1.png'
                 style='border: none' />
        </a>
    </noscript>
    <object class='tableauViz' style='display:none;'>
        <param name='host_url' value='https://public.tableau.com/' />
        <param name='embed_code_version' value='3' />
        <param name='name' value='MedicalSupplierAnalysis/Dashboard1' />
        <param name='tabs' value='no' />
        <param name='toolbar' value='yes' />
    </object>
</div>

<script type='text/javascript'>
    var divElement = document.getElementById('vizTableau');
    var vizElement = divElement.getElementsByTagName('object')[0];

    vizElement.style.width = "100%";
    vizElement.style.height = "850px";

    var scriptElement = document.createElement('script');
    scriptElement.src = "https://public.tableau.com/javascripts/api/viz_v1.js";
    vizElement.parentNode.insertBefore(scriptElement, vizElement);
</script>
"""

st.components.v1.html(tableau_html, height=870, scrolling=False)

# --------------------------------------------------
# Risk Intelligence Section
# --------------------------------------------------
st.divider()
st.subheader("📊 Risk Intelligence Insights")

col1, col2 = st.columns(2)

# Top Risk Drivers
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
            title="Top Risk Drivers"
        )

        fig_corr.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_corr, use_container_width=True)

# Risk by Priority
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
        title="Avg Risk by Priority"
    )

    st.plotly_chart(fig_priority, use_container_width=True)

# --------------------------------------------------
# High Risk Experiments Table
# --------------------------------------------------
st.divider()
st.subheader("🚨 High Risk Experiments")

top_risk = filtered.sort_values(
    "Operational Risk Score",
    ascending=False
).head(25)

st.dataframe(top_risk, use_container_width=True)

# --------------------------------------------------
# Drill-Down Section
# --------------------------------------------------
st.divider()
st.subheader("🔬 Experiment Drill-Down")

if len(filtered) > 0:

    default_index = 0

    if "deep_link_experiment" in st.session_state:
        exp_list = sorted(filtered["Experiment Id"].unique())
        if st.session_state["deep_link_experiment"] in exp_list:
            default_index = exp_list.index(st.session_state["deep_link_experiment"])

    selected_id = st.selectbox(
        "Select Experiment",
        sorted(filtered["Experiment Id"].unique()),
        index=default_index
    )

    selected_exp = filtered[
        filtered["Experiment Id"] == selected_id
    ].iloc[0]

    # -------------------------------
    # Risk Overview
    # -------------------------------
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

    # -------------------------------
    # Timing Analysis
    # -------------------------------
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

    # -------------------------------
    # Operational Load
    # -------------------------------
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

    # -------------------------------
    # Environment Metrics
    # -------------------------------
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

    # -------------------------------
    # Expandable Full Record
    # -------------------------------
    with st.expander("📄 View Full Experiment Record"):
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