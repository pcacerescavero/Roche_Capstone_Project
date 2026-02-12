import os
import re
import json
import boto3
import polars as pl
from datetime import datetime
import sendgrid
from sendgrid.helpers.mail import Mail

# --------------------------------------------------
# Environment and AWS S3 Setup
# --------------------------------------------------
s3 = boto3.client("s3")

BUCKET_NAME = os.environ["AWS_S3_BUCKET_NAME"]
GOLD_LAYER = os.environ["AWS_S3_GOLD_LAYER"]
PREDICTIONS_FOLDER = os.environ["AWS_S3_GOLD_LAYER_PREDICTIONS"]

SENDGRID_API_KEY = os.environ["SENDGRID_API_KEY"]
EMAIL_FROM = os.environ["AWS_EMAIL_FROM"]
EMAIL_TO = os.environ["AWS_EMAIL_TO"].split(",")

DASHBOARD_URL = os.environ["AWS_S3_DASHBOARD_ENDPOINT"]

TMP_DIR = "/tmp"

# --------------------------------------------------
# File Handling and S3 Interaction
# --------------------------------------------------
def list_prediction_files():
    prefix = f"{GOLD_LAYER}/{PREDICTIONS_FOLDER}/"
    response = s3.list_objects_v2(
        Bucket=BUCKET_NAME,
        Prefix=prefix
    )

    pattern = re.compile(r"predictions_(\d{8})\.parquet")
    files = []

    for obj in response.get("Contents", []):
        match = pattern.search(obj["Key"])
        if match:
            date = datetime.strptime(match.group(1), "%Y%m%d")
            files.append((date, obj["Key"]))

    if not files:
        raise RuntimeError("No prediction files found in Gold layer")

    files.sort(reverse=True)
    return files[0]


def download_parquet(key):
    local_path = f"{TMP_DIR}/{os.path.basename(key)}"
    s3.download_file(BUCKET_NAME, key, local_path)
    return local_path


# --------------------------------------------------
# Experiment Risk Extraction
# --------------------------------------------------
def extract_top_risks(df, top_n=15):
    return (
        df.filter(pl.col("experiment_at_risk") == 1)
          .sort("experiment_at_risk_score", descending=True)
          .head(top_n)
    )


# --------------------------------------------------
# Insights Generator
# --------------------------------------------------
def generate_insights(df):

    total = df.height
    at_risk = df.filter(pl.col("experiment_at_risk") == 1).height

    avg_probability = round(df["experiment_at_risk_score"].mean(), 3)
    risk_pct = round((at_risk / total) * 100, 1) if total > 0 else 0

    # Priority breakdown (at-risk only)
    priority_breakdown = (
        df.filter(pl.col("experiment_at_risk") == 1)
        .group_by("priority_level")
        .agg(pl.count().alias("count"))
    )

    # Convert to dictionary for ordering
    priority_dict = {
        row["priority_level"]: row["count"]
        for row in priority_breakdown.iter_rows(named=True)
    }

    priority_order = ["Critical", "High", "Medium", "Low"]

    priority_bullets = []
    for level in priority_order:
        if level in priority_dict:
            priority_bullets.append(
                f"<li><strong>{level}</strong>: {priority_dict[level]} experiments</li>"
            )

    priority_html = "<ul>" + "".join(priority_bullets) + "</ul>"

    # Determine dominant driver
    error_mean = df["error_rate"].mean()
    queue_pressure = df["queue_high_load_fraction"].mean()
    delay_ratio = df["workflow_overrun_ratio"].mean()

    if error_mean > 0.1:
        dominant_driver = "Instrument errors and workflow instability"
    elif queue_pressure > 0.2:
        dominant_driver = "Queue congestion and resource contention"
    elif delay_ratio > 1.2:
        dominant_driver = "Significant workflow overruns"
    else:
        dominant_driver = "Operational variability across workflows"

    # Severity classification
    if risk_pct > 40:
        severity = "High Operational Risk"
        severity_color = "#dc3545"
    elif risk_pct > 20:
        severity = "Moderate Operational Risk"
        severity_color = "#ffc107"
    else:
        severity = "Low Operational Risk"
        severity_color = "#28a745"

    return {
        "total_experiments": total,
        "at_risk": at_risk,
        "avg_probability": avg_probability,
        "risk_pct": risk_pct,
        "dominant_driver": dominant_driver,
        "severity": severity,
        "severity_color": severity_color,
        "priority_summary": priority_html
    }

# --------------------------------------------------
# Email Content Builder
# --------------------------------------------------
def build_html_email(top_df, insights, report_date):

    rows = ""

    for r in top_df.iter_rows(named=True):
        rows += f"""
        <tr>
            <td style="padding:10px; text-align:center;">{r['experiment_id']}</td>
            <td style="padding:10px; text-align:center;">{r['experiment_type']}</td>
            <td style="padding:10px; text-align:center;">{r['instrument_type']}</td>
            <td style="padding:10px; text-align:center;">{r['priority_level']}</td>
            <td style="padding:10px; text-align:center;">
                {round(r['workflow_overrun_ratio'], 2)}
            </td>
            <td style="padding:10px; text-align:center; font-weight:bold;">
                {round(r['experiment_at_risk_score'], 2)}
            </td>
        </tr>
        """

    summary_text = f"""
    Today’s analysis shows that <strong>{insights['at_risk']}</strong> out of 
    <strong>{insights['total_experiments']}</strong> active experiments 
    are likely to experience workflow delays.

    This represents approximately <strong>{insights['risk_pct']}%</strong> 
    of ongoing lab activity.

    The primary contributing factor appears to be 
    <strong>{insights['dominant_driver']}</strong>.
    """

    return f"""
    <html>
    <body style="margin:0; padding:0; font-family:Arial, Helvetica, sans-serif; background:#f4f6f9;">

        <div style="max-width:950px; margin:auto; background:white; padding:30px;">

            <h2 style="color:#003366; margin-top:0;">
                🧪 Roche Lab Experiment Delay Risk Briefing
            </h2>

            <p style="color:#6c757d;">
                Report generated on {report_date}
            </p>

            <!-- Executive Summary -->
            <div style="background:#f8f9fa; padding:22px; border-radius:8px;">
                <h3 style="margin-top:0;">Executive Summary</h3>

                <p style="line-height:1.6;">
                    {summary_text}
                </p>

                <div style="margin-top:15px;">
                    <span style="
                        background:{insights['severity_color']};
                        color:white;
                        padding:8px 14px;
                        border-radius:20px;
                        font-weight:bold;
                        font-size:13px;">
                        {insights['severity']}
                    </span>
                </div>

                <div style="margin-top:15px;">
                    <strong>Priority Impact (At-Risk):</strong>
                    {insights['priority_summary']}
                </div>
            </div>

            <!-- Recommended Actions -->
            <div style="margin-top:25px; padding:22px; background:#eef2f7; border-radius:8px;">
                <h3 style="margin-top:0;">📌 Recommended Operational Actions</h3>

                <p style="line-height:1.6;">
                    Based on current operational patterns, the following actions
                    are recommended to mitigate delay propagation:
                </p>

                <ul style="line-height:1.8;">
                    <li>
                        <strong>Re-sequence high-risk experiments earlier in the day:</strong>
                        Reduce compounding bottlenecks during peak congestion.
                    </li>
                    <li>
                        <strong>Validate instrument readiness for critical workloads:</strong>
                        Confirm calibration stability and absence of recent error events.
                    </li>
                    <li>
                        <strong>Actively manage queue congestion:</strong>
                        Redistribute scheduling load where instrument capacity allows.
                    </li>
                    <li>
                        <strong>Review repeated workflow overruns:</strong>
                        Investigate experiments with elevated overrun ratios.
                    </li>
                </ul>
            </div>

            <!-- Top At-Risk Table -->
            <h3 style="margin-top:30px;">🚨 Experiments Requiring Immediate Attention</h3>

            <table style="border-collapse:collapse; width:100%; margin-top:10px;">
                <thead>
                    <tr style="background:#343a40; color:white; text-align:center;">
                        <th style="padding:10px;">Experiment</th>
                        <th style="padding:10px;">Type</th>
                        <th style="padding:10px;">Instrument</th>
                        <th style="padding:10px;">Priority</th>
                        <th style="padding:10px;">Overrun Ratio</th>
                        <th style="padding:10px;">Delay Probability</th>
                    </tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>

            <!-- CTA -->
            <div style="text-align:center; margin-top:35px;">
                <a href="{DASHBOARD_URL}"
                   style="
                        background:#005eb8;
                        color:white;
                        padding:12px 24px;
                        text-decoration:none;
                        border-radius:6px;
                        font-weight:bold;">
                    🔎 Access Full Experiment Risk Dashboard
                </a>
            </div>

            <p style="margin-top:40px; font-size:12px; color:#6c757d;">
                Experiment at Risk Score represents the ML model-estimated probability 
                of workflow delay. Experiment at Risk reflects classification 
                based on the deployed operational threshold.
            </p>

            <p style="font-size:12px; color:#6c757d;">
                Generated automatically by the Roche Lab Event-Driven MLOps Intelligence Platform.
            </p>

        </div>
    </body>
    </html>
    """

# --------------------------------------------------
# Eemail Sender
# --------------------------------------------------
def send_email(html_content):

    sg = sendgrid.SendGridAPIClient(api_key=SENDGRID_API_KEY)

    message = Mail(
        from_email=EMAIL_FROM,
        to_emails=EMAIL_TO,
        subject="🧪 Experiment Delay Risk Intelligence Alert",
        html_content=html_content
    )

    sg.send(message)


# --------------------------------------------------
# Lambda Handler
# --------------------------------------------------
def lambda_handler(event, context):

    print("Risk email Lambda triggered")
    print("Event:", json.dumps(event))

    report_date, s3_key = list_prediction_files()
    print(f"Using predictions file: {s3_key}")

    local_path = download_parquet(s3_key)
    df = pl.read_parquet(local_path)

    top_risks = extract_top_risks(df)

    if top_risks.height == 0:
        print("No experiments classified as at risk — no email sent")
        return {"status": "no_risk_detected"}

    insights = generate_insights(df)

    html = build_html_email(
        top_risks,
        insights,
        report_date.strftime("%Y-%m-%d")
    )

    send_email(html)

    print("Risk email successfully sent")

    return {
        "status": "email_sent",
        "experiments_at_risk": insights["at_risk"],
        "risk_percentage": insights["risk_pct"]
    }
