import os
import re
import json
import boto3
import polars as pl
from datetime import datetime
import sendgrid
from sendgrid.helpers.mail import Mail

# --------------------------------------------------
# Environment Variables and AWS Client Initialization
# --------------------------------------------------

BUCKET_NAME = os.environ["AWS_S3_BUCKET_NAME"]
GOLD_LAYER = os.environ["AWS_S3_GOLD_LAYER"]
PREDICTIONS_FOLDER = os.environ["AWS_S3_GOLD_LAYER_PREDICTIONS"]

SENDGRID_API_KEY = os.environ["SENDGRID_API_KEY"]
EMAIL_FROM = os.environ["AWS_EMAIL_FROM"]
EMAIL_TO = os.environ["AWS_EMAIL_TO"].split(",")

DASHBOARD_URL = os.environ["AWS_S3_DASHBOARD_ENDPOINT"]

PRIMARY_MODEL = "anthropic.claude-sonnet-4-5"
FALLBACK_MODEL = "anthropic.claude-haiku-4-5"

TMP_DIR = "/tmp"

s3 = boto3.client("s3")
bedrock = boto3.client("bedrock-runtime")

# --------------------------------------------------
# S3 File Handling
# --------------------------------------------------

def list_prediction_files():
    prefix = f"{GOLD_LAYER}/{PREDICTIONS_FOLDER}/"
    response = s3.list_objects_v2(Bucket=BUCKET_NAME, Prefix=prefix)

    pattern = re.compile(r"predictions_(\d{8})\.parquet")
    files = []

    for obj in response.get("Contents", []):
        match = pattern.search(obj["Key"])
        if match:
            date = datetime.strptime(match.group(1), "%Y%m%d")
            files.append((date, obj["Key"]))

    if not files:
        raise RuntimeError("No prediction files found.")

    files.sort(reverse=True)
    return files[0]


def download_parquet(key):
    local_path = f"{TMP_DIR}/{os.path.basename(key)}"
    s3.download_file(BUCKET_NAME, key, local_path)
    return local_path

# --------------------------------------------------
# Risk Extraction
# --------------------------------------------------

def extract_top_risks(df, top_n=15):
    return (
        df.filter(pl.col("experiment_at_risk") == 1)
          .sort("experiment_at_risk_score", descending=True)
          .head(top_n)
    )

# --------------------------------------------------
# Insights Generation
# --------------------------------------------------

def generate_insights(df):

    total = df.height
    at_risk = df.filter(pl.col("experiment_at_risk") == 1).height

    avg_probability = round(float(df["experiment_at_risk_score"].mean()), 3)
    risk_pct = round((at_risk / total) * 100, 1) if total > 0 else 0

    priority_breakdown = (
        df.filter(pl.col("experiment_at_risk") == 1)
          .group_by("priority_level")
          .agg(pl.count().alias("count"))
    )

    priority_dict = {
        row["priority_level"]: row["count"]
        for row in priority_breakdown.iter_rows(named=True)
    }

    error_mean = float(df["error_rate"].mean())
    queue_pressure = float(df["queue_high_load_fraction"].mean())
    delay_ratio = float(df["workflow_overrun_ratio"].mean())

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
        "priority_dict": priority_dict,
        "error_rate_mean": round(error_mean, 3),
        "queue_pressure_mean": round(queue_pressure, 3),
        "workflow_overrun_ratio_mean": round(delay_ratio, 3),
        "severity": severity,
        "severity_color": severity_color
    }

# --------------------------------------------------
# LLM Prompt Builder
# --------------------------------------------------

def build_llm_prompt(metrics):

    return f"""
            You are an operational risk intelligence assistant for a pharmaceutical laboratory.

            Based on the structured metrics below, generate:

            1. executive_summary (3–5 sentences, clear and practical)
            2. risk_interpretation (2–3 sentences)
            3. recommendations (array of 3–5 actionable recommendations)

            IMPORTANT:
            - Do NOT exaggerate.
            - Do NOT invent data.
            - Use only provided metrics.
            - Return ONLY valid JSON.
            - No markdown.

            Metrics:
            {json.dumps(metrics, indent=2)}

            Return JSON format:

            {{
            "executive_summary": "...",
            "risk_interpretation": "...",
            "recommendations": [
                "...",
                "..."
            ]
            }}
            """

# --------------------------------------------------
# Bedrock LLM Integration with Fallback
# --------------------------------------------------

def call_bedrock_model(model_id, prompt):

    response = bedrock.converse(
        modelId=model_id,
        inferenceConfig={
            "maxTokens": 800,
            "temperature": 0.2,
            "topP": 0.9
        },
        messages=[
            {
                "role": "user",
                "content": [{"text": prompt}]
            }
        ]
    )

    text_output = response["output"]["message"]["content"][0]["text"]
    return json.loads(text_output)

def generate_llm_output(metrics):

    prompt = build_llm_prompt(metrics)

    try:
        return call_bedrock_model(PRIMARY_MODEL, prompt)
    except Exception as e:
        print("Primary model failed:", str(e))

        try:
            return call_bedrock_model(FALLBACK_MODEL, prompt)
        except Exception as e2:
            print("Fallback model failed:", str(e2))
            return None

# --------------------------------------------------
# Rule-Based Fallback Output
# --------------------------------------------------

def fallback_output(metrics):

    return {
        "executive_summary": (
            f"{metrics['at_risk']} out of {metrics['total_experiments']} "
            "experiments exceed the delay threshold."
        ),
        "risk_interpretation": (
            "Operational variability and workflow pressure are contributing "
            "to elevated delay probability."
        ),
        "recommendations": [
            "Prioritize high-risk experiments earlier in scheduling windows.",
            "Validate instrument readiness before critical workflows.",
            "Monitor queue congestion and redistribute workload where feasible."
        ]
    }

# --------------------------------------------------
# Email Content Builder
# --------------------------------------------------

def build_html_email(top_df, insights, llm_output, report_date):

    rows = ""

    for r in top_df.iter_rows(named=True):
        rows += f"""
        <tr>
            <td style="padding:10px; text-align:center;">{r['experiment_id']}</td>
            <td style="padding:10px; text-align:center;">{r['experiment_type']}</td>
            <td style="padding:10px; text-align:center;">{r['instrument_type']}</td>
            <td style="padding:10px; text-align:center;">{r['priority_level']}</td>
            <td style="padding:10px; text-align:center;">{round(r['workflow_overrun_ratio'], 2)}</td>
            <td style="padding:10px; text-align:center; font-weight:bold;">{round(r['experiment_at_risk_score'], 2)}</td>
        </tr>
        """

    rec_html = "".join(
        [f"<li>{rec}</li>" for rec in llm_output["recommendations"]]
    )

    return f"""
    <html>
    <body style="font-family:Arial; background:#f4f6f9; padding:30px;">
    <div style="max-width:950px; margin:auto; background:white; padding:30px;">

    <h2 style="color:#003366;">🧪 Roche Lab Experiment Delay Risk Briefing</h2>
    <p>Report generated on {report_date}</p>

    <div style="background:#f8f9fa; padding:20px; border-radius:8px;">
        <h3>Executive Summary</h3>
        <p>{llm_output['executive_summary']}</p>

        <h4>Risk Interpretation</h4>
        <p>{llm_output['risk_interpretation']}</p>

        <span style="
            background:{insights['severity_color']};
            color:white;
            padding:6px 12px;
            border-radius:15px;">
            {insights['severity']}
        </span>
    </div>

    <div style="margin-top:25px;">
        <h3>📌 Recommended Actions</h3>
        <ul>{rec_html}</ul>
    </div>

    <h3 style="margin-top:30px;">🚨 Experiments Requiring Immediate Attention</h3>

    <table style="width:100%; border-collapse:collapse;">
        <thead>
            <tr style="background:#343a40; color:white;">
                <th>Experiment</th>
                <th>Type</th>
                <th>Instrument</th>
                <th>Priority</th>
                <th>Overrun Ratio</th>
                <th>Delay Probability</th>
            </tr>
        </thead>
        <tbody>{rows}</tbody>
    </table>

    <div style="text-align:center; margin-top:30px;">
        <a href="{DASHBOARD_URL}"
           style="background:#005eb8; color:white; padding:12px 24px;
           text-decoration:none; border-radius:6px;">
           🔎 Access Full Risk Dashboard
        </a>
    </div>

    <p style="font-size:12px; color:#777; margin-top:30px;">
    experiment_at_risk_score represents ML model probability of delay.
    experiment_at_risk reflects classification threshold.
    </p>

    </div>
    </body>
    </html>
    """
# --------------------------------------------------
# Email Sender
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
# Lamabda Handler
# --------------------------------------------------

def lambda_handler(event, context):

    report_date, s3_key = list_prediction_files()
    local_path = download_parquet(s3_key)
    df = pl.read_parquet(local_path)

    top_risks = extract_top_risks(df)

    if top_risks.height == 0:
        return {"status": "no_risk_detected"}

    insights = generate_insights(df)

    llm_output = generate_llm_output(insights)

    if llm_output is None:
        llm_output = fallback_output(insights)

    html = build_html_email(
        top_risks,
        insights,
        llm_output,
        report_date.strftime("%Y-%m-%d")
    )

    send_email(html)

    return {
        "status": "email_sent",
        "at_risk": insights["at_risk"],
        "risk_percentage": insights["risk_pct"]
    }