import os
import re
import json
import boto3
import polars as pl
from datetime import datetime
import sendgrid
from sendgrid.helpers.mail import Mail

# --------------------------------------------------
# AWS / ENV SETUP
# --------------------------------------------------
s3 = boto3.client("s3")

BUCKET_NAME = os.environ["AWS_S3_BUCKET_NAME"]
GOLD_LAYER = os.environ["AWS_S3_GOLD_LAYER"]
PREDICTIONS_FOLDER = os.environ["AWS_S3_GOLD_LAYER_PREDICTIONS"]

SENDGRID_API_KEY = os.environ["SENDGRID_API_KEY"]
EMAIL_FROM = os.environ["AWS_EMAIL_FROM"]
EMAIL_TO = os.environ["AWS_EMAIL_TO"].split(",")

TMP_DIR = "/tmp"

# --------------------------------------------------
# Helpers
# --------------------------------------------------
def list_prediction_files():
    """
    List prediction files matching predictions_YYYYMMDD.parquet and get the latest one.
    """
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


def extract_top_risks(df, top_n=20):
    return (
        df.filter(pl.col("experiment_at_risk") == 1)
          .sort("operational_risk_score", descending=True)
          .head(top_n)
    )


def generate_insights(df):
    total = df.height
    at_risk = df.filter(pl.col("experiment_at_risk") == 1).height

    avg_risk = round(df["operational_risk_score"].mean(), 2)

    dominant_driver = (
        "Device & workflow instability"
        if df["error_rate"].mean() > 0.1
        else "Queue congestion & resource contention"
    )

    return {
        "total_experiments": total,
        "at_risk": at_risk,
        "avg_risk": avg_risk,
        "dominant_driver": dominant_driver
    }


def build_html_email(top_df, insights, report_date):
    rows = ""

    for r in top_df.iter_rows(named=True):
        rows += f"""
        <tr>
            <td>{r['experiment_id']}</td>
            <td>{r['experiment_type']}</td>
            <td>{r['priority_level']}</td>
            <td>{round(r['operational_risk_score'], 2)}</td>
        </tr>
        """

    return f"""
    <html>
    <body style="font-family: Arial, Helvetica, sans-serif; background-color:#f8f9fa; padding:20px;">
        <div style="max-width:800px; margin:auto; background:white; padding:25px; border-radius:8px;">
            <h2 style="color:#2c3e50;">🧪 Experiment Delay Risk Report</h2>
            <p><strong>Report date:</strong> {report_date}</p>

            <p>
                <strong>{insights['at_risk']}</strong> out of
                <strong>{insights['total_experiments']}</strong>
                experiments are currently at risk of delay.
            </p>

            <ul>
                <li><strong>Average risk score:</strong> {insights['avg_risk']}</li>
                <li><strong>Main risk driver:</strong> {insights['dominant_driver']}</li>
            </ul>

            <h3 style="margin-top:30px;">Top At-Risk Experiments</h3>

            <table style="border-collapse:collapse; width:100%;">
                <thead>
                    <tr style="background-color:#343a40; color:white;">
                        <th style="padding:8px;">Experiment</th>
                        <th style="padding:8px;">Type</th>
                        <th style="padding:8px;">Priority</th>
                        <th style="padding:8px;">Risk Score</th>
                    </tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>

            <p style="margin-top:25px;">
                <strong>📌 Recommendation:</strong><br>
                Consider prioritizing high-risk experiments earlier in the day,
                ensuring instrument readiness, and reducing queue congestion
                for critical workflows.
            </p>

            <p style="margin-top:30px; font-size:12px; color:#6c757d;">
                This alert was generated automatically by the Lab Experiment MLOps system.
            </p>
        </div>
    </body>
    </html>
    """


def send_email(html_content):
    sg = sendgrid.SendGridAPIClient(api_key=SENDGRID_API_KEY)

    message = Mail(
        from_email=EMAIL_FROM,
        to_emails=EMAIL_TO,
        subject="🧪 Experiment Delay Risk Alert",
        html_content=html_content
    )

    sg.send(message)

# --------------------------------------------------
# Lambda Handler
# --------------------------------------------------
def lambda_handler(event, context):
    print("Send risk email Lambda triggered")
    print("Event:", json.dumps(event))

    # 1. Find latest predictions file
    report_date, s3_key = list_prediction_files()
    print(f"Latest prediction file: {s3_key}")

    # 2. Download + read parquet
    local_path = download_parquet(s3_key)
    df = pl.read_parquet(local_path)

    # 3. Extract top risks
    top_risks = extract_top_risks(df)

    if top_risks.height == 0:
        print("No experiments at risk — email not sent")
        return {"status": "no_risk_detected"}

    # 4. Generate insights
    insights = generate_insights(df)

    # 5. Build email
    html = build_html_email(
        top_risks,
        insights,
        report_date.strftime("%Y-%m-%d")
    )

    # 6. Send email
    send_email(html)

    print("Risk email successfully sent")

    return {
        "status": "email_sent",
        "experiments_at_risk": insights["at_risk"]
    }