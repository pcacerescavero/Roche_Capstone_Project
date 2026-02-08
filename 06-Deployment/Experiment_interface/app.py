import os
import boto3
import polars as pl
import pandas as pd
import streamlit as st
from datetime import datetime

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Lab Experiment Risk Dashboard",
    page_icon="🧪",
    layout="wide"
)

# --------------------------------------------------
# AWS / ENV
# --------------------------------------------------
s3 = boto3.client("s3")

BUCKET = os.environ["AWS_S3_BUCKET_NAME"]
GOLD_LAYER = os.environ["AWS_S3_GOLD_LAYER"]
DASHBOARD_FOLDER = os.environ["AWS_S3_GOLD_LAYER_DASHBOARD_DATA"]

PREFIX = f"{GOLD_LAYER}/{DASHBOARD_FOLDER}/"

# --------------------------------------------------
# Helpers
# --------------------------------------------------
@st.cache_data(ttl=300)
def get_latest_dashboard_file():
    """
    Returns (last_modified_datetime, s3_key) for the most recent parquet file
    in the Gold dashboard folder.
    """
    response = s3.list_objects_v2(
        Bucket=BUCKET,
        Prefix=PREFIX
    )

    contents = response.get("Contents", [])
    parquet_files = [
        obj for obj in contents
        if obj["Key"].endswith(".parquet")
    ]

    if not parquet_files:
        st.error("No parquet files found in the Gold dashboard folder.")
        st.stop()

    latest_obj = max(parquet_files, key=lambda x: x["LastModified"])

    return latest_obj["LastModified"], latest_obj["Key"]


@st.cache_data(ttl=300)
def load_data():
    last_modified, key = get_latest_dashboard_file()
    obj = s3.get_object(Bucket=BUCKET, Key=key)
    df = pl.read_parquet(obj["Body"])
    return last_modified, df


def generate_insights(df):
    total = df.height
    at_risk = df.filter(pl.col("experiment_at_risk") == 1).height
    avg_risk = round(df["operational_risk_score"].mean(), 2)

    top_driver = (
        "Device & workflow instability"
        if df["error_rate"].mean() > 0.1
        else "Queue congestion & resource contention"
    )

    return total, at_risk, avg_risk, top_driver


# --------------------------------------------------
# Load data
# --------------------------------------------------
last_updated, df = load_data()

total, at_risk, avg_risk, top_driver = generate_insights(df)

df_pd = df.to_pandas()

top_risk = (
    df_pd[df_pd["experiment_at_risk"] == 1]
    .sort_values("operational_risk_score", ascending=False)
    .head(20)
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("🧪 Lab Experiment Risk Dashboard")
st.caption(
    f"Latest update: **{last_updated.strftime('%Y-%m-%d %H:%M:%S UTC')}**"
)

# --------------------------------------------------
# KPI ROW
# --------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Experiments", total)
col2.metric("At-Risk Experiments", at_risk)
col3.metric("Avg Risk Score", avg_risk)
col4.metric("Primary Risk Driver", top_driver)

st.divider()

# --------------------------------------------------
# MAIN CONTENT
# --------------------------------------------------
left, right = st.columns([2, 1])

with left:
    st.subheader("🚨 Top At-Risk Experiments")

    st.dataframe(
        top_risk[
            [
                "experiment_id",
                "experiment_type",
                "priority_level",
                "operational_risk_score",
                "scientist_experience_level",
                "instrument_type",
            ]
        ],
        use_container_width=True
    )

with right:
    st.subheader("📌 Key Insights")
    st.markdown(
        f"""
        - **{at_risk} experiments** are currently at risk of delay  
        - **High-priority workflows** dominate the risk pool  
        - **Primary driver:** {top_driver}  
        """
    )

    st.subheader("💡 Recommendations")
    st.markdown(
        """
        - Schedule high-risk experiments earlier in the day  
        - Perform preventive instrument checks for critical workflows  
        - Reduce queue congestion on shared instruments  
        - Assign senior staff to complex experiments  
        """
    )

# --------------------------------------------------
# TABLEAU EMBED
# --------------------------------------------------
st.divider()
st.subheader("📊 Interactive Analytics")

tableau_html = """
<div class='tableauPlaceholder' id='viz1770575946837' style='position: relative'>
    <noscript>
        <a href='#'>
            <img alt='Dashboard 1'
                 src='https://public.tableau.com/static/images/Me/MedicalSupplierAnalysis/Dashboard1/1_rss.png'
                 style='border: none' />
        </a>
    </noscript>
    <object class='tableauViz' style='display:none;'>
        <param name='host_url' value='https%3A%2F%2Fpublic.tableau.com%2F' />
        <param name='embed_code_version' value='3' />
        <param name='site_root' value='' />
        <param name='name' value='MedicalSupplierAnalysis/Dashboard1' />
        <param name='tabs' value='no' />
        <param name='toolbar' value='yes' />
        <param name='static_image'
               value='https://public.tableau.com/static/images/Me/MedicalSupplierAnalysis/Dashboard1/1.png' />
        <param name='animate_transition' value='yes' />
        <param name='display_static_image' value='yes' />
        <param name='display_spinner' value='yes' />
        <param name='display_overlay' value='yes' />
        <param name='display_count' value='yes' />
        <param name='language' value='en-US' />
    </object>
</div>

<script type='text/javascript'>
    var divElement = document.getElementById('viz1770575946837');
    var vizElement = divElement.getElementsByTagName('object')[0];
    vizElement.style.width='100%';
    vizElement.style.height='800px';
    var scriptElement = document.createElement('script');
    scriptElement.src = 'https://public.tableau.com/javascripts/api/viz_v1.js';
    vizElement.parentNode.insertBefore(scriptElement, vizElement);
</script>
"""

st.components.v1.html(tableau_html, height=820, scrolling=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption(
    "This dashboard is powered by an event-driven MLOps pipeline on AWS, "
    "combining automated risk prediction with interactive Tableau analytics."
)