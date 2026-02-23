import os
import boto3
import mlflow
import polars as pl
import pandas as pd
import streamlit as st
import plotly.express as px
from mlflow.tracking import MlflowClient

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
# MLFlow Configuration
# --------------------------------------------------
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI")
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow_client = MlflowClient()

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

@st.cache_data(ttl=120)
def get_all_experiments():
    experiments = mlflow_client.search_experiments()
    return sorted(
        [exp.name for exp in experiments if exp.lifecycle_stage == "active"]
    )


@st.cache_data(ttl=120)
def get_latest_run_for_experiment(experiment_name: str):

    experiment = mlflow_client.get_experiment_by_name(experiment_name)

    if experiment is None:
        return None

    runs = mlflow_client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=1
    )

    if not runs:
        return None

    run = runs[0]

    return {
        "run_id": run.info.run_id,
        "metrics": run.data.metrics,
        "params": run.data.params,
        "start_time": run.info.start_time
    }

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

@st.cache_data(ttl=120)
def get_recent_runs(experiment_name: str, limit: int = 5):

    experiment = mlflow_client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return None

    runs = mlflow_client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=limit
    )

    if not runs:
        return None

    rows = []

    for run in runs:
        row = {
            "Run ID": run.info.run_id,
            "Start Time": pd.to_datetime(run.info.start_time, unit="ms"),
        }

        # Add metrics dynamically
        for k, v in run.data.metrics.items():
            row[k] = v

        rows.append(row)

    return pd.DataFrame(rows)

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
<div class='tableauPlaceholder' id='vizTableau' style='width: 100%; position: relative;'>
    <noscript>
        <a href='#'>
            <img alt='Dashboard'
                 src='https://public.tableau.com/static/images/Ro/Roche_G1_Dashboard/Dashboard/1.png'
                 style='border: none' />
        </a>
    </noscript>
    <object class='tableauViz' style='display:none;'>
        <param name='host_url' value='https://public.tableau.com/' />
        <param name='embed_code_version' value='3' />
        <param name='site_root' value='' />
        <param name='name' value='Roche_G1_Dashboard/Dashboard' />
        <param name='tabs' value='no' />
        <param name='toolbar' value='yes' />
        <param name='static_image' value='https://public.tableau.com/static/images/Ro/Roche_G1_Dashboard/Dashboard/1.png' />
        <param name='animate_transition' value='yes' />
        <param name='display_static_image' value='yes' />
        <param name='display_spinner' value='yes' />
        <param name='display_overlay' value='yes' />
        <param name='display_count' value='yes' />
        <param name='language' value='en-US' />
        <param name='filter' value='publish=yes' />
    </object>
</div>

<script type='text/javascript'>
    var divElement = document.getElementById('vizTableau');
    var vizElement = divElement.getElementsByTagName('object')[0];

    if (divElement.offsetWidth > 800) {
        vizElement.style.width = "1200px";
        vizElement.style.height = "827px";
    } else if (divElement.offsetWidth > 500) {
        vizElement.style.width = "1200px";
        vizElement.style.height = "827px";
    } else {
        vizElement.style.width = "100%";
        vizElement.style.height = "2177px";
    }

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
# MLflow Model Performance Section
# --------------------------------------------------

st.divider()
st.subheader("🤖 MLflow Experiment Tracking")

experiments = get_all_experiments()

if experiments:

    # Determine default index
    default_index = 0

    if MLFLOW_EXPERIMENT_NAME and MLFLOW_EXPERIMENT_NAME in experiments:
        default_index = experiments.index(MLFLOW_EXPERIMENT_NAME)

    selected_experiment = st.selectbox(
        "Select MLflow Experiment",
        experiments,
        index=default_index
    )

    model_data = get_latest_run_for_experiment(selected_experiment)

    if model_data:

        metrics = model_data["metrics"]

        st.caption(f"Latest Run ID: {model_data['run_id']}")

        # --- Metric Cards ---
        metric_cols = st.columns(min(len(metrics), 4))

        for i, (metric_name, metric_value) in enumerate(metrics.items()):
            if i < 4:
                metric_cols[i].metric(
                    metric_name.replace("_", " ").title(),
                    round(metric_value, 4)
                )

        # --- Full Metrics Chart ---
        run_limit = st.selectbox(
            "Number of Recent Runs to Display",
            [5, 10],
            index=0
        )

        recent_runs_df = get_recent_runs(selected_experiment, run_limit)

        if recent_runs_df is not None:

            # Sort newest first
            recent_runs_df = recent_runs_df.sort_values(
                "Start Time",
                ascending=False
            )

            st.dataframe(
                recent_runs_df,
                use_container_width=True
            )

        else:
            st.warning("No runs found for this experiment.")

        with st.expander("🔎 Run Parameters & Metadata"):
            st.write(
                "Start Time:",
                pd.to_datetime(model_data["start_time"], unit="ms")
            )
            st.json(model_data["params"])

    else:
        st.warning("No runs found for this experiment.")

else:
    st.warning("No active MLflow experiments found.")

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.divider()
st.caption(
    "Powered by AWS Event-Driven MLOps | MLflow Model Versioning | "
    "Real-Time Operational Risk Intelligence"
)