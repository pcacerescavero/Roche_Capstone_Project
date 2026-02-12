import os
import re
import json
import boto3
import base64
import polars as pl
from datetime import datetime
import sendgrid
from sendgrid.helpers.mail import Mail, Attachment, FileContent, FileName, FileType, Disposition, ContentId

# --------------------------------------------------
# Environment Variables & AWS Clients
# --------------------------------------------------

BUCKET_NAME = os.environ["AWS_S3_BUCKET_NAME"]
GOLD_LAYER = os.environ["AWS_S3_GOLD_LAYER"]
PREDICTIONS_FOLDER = os.environ["AWS_S3_GOLD_LAYER_PREDICTIONS"]

SENDGRID_API_KEY = os.environ["SENDGRID_API_KEY"]
EMAIL_FROM = os.environ["AWS_EMAIL_FROM"]
EMAIL_TO = os.environ["AWS_EMAIL_TO"].split(",")

DASHBOARD_URL = os.environ["AWS_S3_DASHBOARD_ENDPOINT"]

PRIMARY_MODEL = os.environ["AWS_BEDROCK_PRIMARY_MODEL"]
FALLBACK_MODEL = os.environ["AWS_BEDROCK_FALLBACK_MODEL"]
RESOURCES = os.environ["AWS_S3_RESOURCES_FOLDER"]
LOGO_NAME = os.environ["AWS_S3_COMPANY_LOGO_FILENAME"]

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
# Insight Generation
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

    # Ordered priority impact
    priority_order = ["Critical", "High", "Medium", "Low"]
    bullets = []
    for level in priority_order:
        if level in priority_dict:
            bullets.append(
                f"<li><strong>{level}</strong>: {priority_dict[level]} experiments</li>"
            )

    priority_html = "<ul style='margin-top:8px;'>" + "".join(bullets) + "</ul>"

    critical_count = priority_dict.get("Critical", 0)
    critical_pct = round((critical_count / at_risk) * 100, 1) if at_risk > 0 else 0

    error_mean = float(df["error_rate"].mean())
    queue_pressure = float(df["queue_high_load_fraction"].mean())
    delay_ratio = float(df["workflow_overrun_ratio"].mean())

    if risk_pct > 40:
        severity = "High Operational Risk"
        severity_color = "#dc3545"
        stability_label = "Systemically Elevated"
    elif risk_pct > 20:
        severity = "Moderate Operational Risk"
        severity_color = "#ffc107"
        stability_label = "Elevated but Contained"
    else:
        severity = "Low Operational Risk"
        severity_color = "#28a745"
        stability_label = "Operationally Stable"

    return {
        "total_experiments": total,
        "at_risk": at_risk,
        "avg_probability": avg_probability,
        "risk_pct": risk_pct,
        "priority_html": priority_html,
        "critical_at_risk_pct": critical_pct,
        "error_rate_mean": round(error_mean, 3),
        "queue_pressure_mean": round(queue_pressure, 3),
        "workflow_overrun_ratio_mean": round(delay_ratio, 3),
        "severity": severity,
        "severity_color": severity_color,
        "stability_label": stability_label
    }

# --------------------------------------------------
# LLM Prompt Builder
# --------------------------------------------------

def build_llm_prompt(metrics):

    return f"""
        You are a senior operational risk intelligence analyst supporting a pharmaceutical laboratory executive team.

        Your task is to transform structured ML metrics into a high-quality executive briefing suitable for senior lab leadership.

        The briefing must be analytical, forward-looking, and operationally grounded.

        Generate the following sections:

        1. executive_summary:
        - 6–10 sentences.
        - Frame overall risk posture.
        - Explain operational implications.
        - Highlight whether risk is manageable, escalating, or concentrated.

        2. operational_risk_posture:
        - 3–5 sentences.
        - Assess system stability.
        - Indicate whether current risk requires immediate intervention or monitoring.

        3. driver_analysis:
        - 3–5 sentences.
        - Explain dominant operational drivers (queue pressure, errors, workflow overruns).
        - Reference relative magnitude of metrics.

        4. recommendations:
        Provide 3 structured categories:

        {{
            "immediate_actions": [ ... ],
            "operational_adjustments": [ ... ],
            "strategic_considerations": [ ... ]
        }}

        - Immediate: urgent containment steps (24–48h)
        - Operational: scheduling or resource changes
        - Strategic: process or systemic improvements

        IMPORTANT RULES:
        - Do NOT exaggerate.
        - Do NOT invent data.
        - Base reasoning ONLY on provided metrics.
        - Maintain professional pharma tone.
        - Be analytical, not generic.
        - Return ONLY valid JSON.
        - No markdown.

        Metrics:
        {json.dumps(metrics, indent=2)}

        Return JSON format:

        {{
        "executive_summary": "...",
        "operational_risk_posture": "...",
        "driver_analysis": "...",
        "recommendations": {{
            "immediate_actions": ["..."],
            "operational_adjustments": ["..."],
            "strategic_considerations": ["..."]
        }}
        }}
"""

# --------------------------------------------------
# Bedrock LLM Interaction
# --------------------------------------------------

def call_model(model_id, prompt):

    response = bedrock.converse(
        modelId=model_id,
        inferenceConfig={
            "maxTokens": 1200,
            "temperature": 0.45,
            "topP": 0.9
        },
        messages=[
            {"role": "user", "content": [{"text": prompt}]}
        ]
    )

    text_output = response["output"]["message"]["content"][0]["text"]
    return json.loads(text_output)


def generate_llm_output(metrics):

    prompt = build_llm_prompt(metrics)

    try:
        return call_model(PRIMARY_MODEL, prompt)
    except Exception:
        try:
            return call_model(FALLBACK_MODEL, prompt)
        except Exception:
            return None

# --------------------------------------------------
# Rule-Based Fallback
# --------------------------------------------------

def fallback_output(metrics):

    return {
        "executive_summary":
            f"{metrics['at_risk']} of {metrics['total_experiments']} experiments "
            f"({metrics['risk_pct']}%) exceed the delay threshold. "
            "Operational pressure warrants monitoring and targeted scheduling adjustments.",

        "operational_risk_posture":
            "The system remains stable but shows elevated risk concentration. "
            "Proactive coordination may prevent downstream compounding delays.",

        "driver_analysis":
            "Workflow overruns and queue pressure appear to be contributing "
            "to elevated delay probabilities across shared instrument resources.",

        "recommendations": {
            "immediate_actions": [
                "Prioritize critical and high-risk experiments in upcoming scheduling windows.",
                "Validate instrument calibration before initiating sensitive workflows."
            ],
            "operational_adjustments": [
                "Redistribute workload across available instruments where capacity allows.",
                "Review queue distribution patterns to reduce bottlenecks."
            ],
            "strategic_considerations": [
                "Investigate recurring workflow overrun patterns for systemic optimization.",
                "Evaluate resource allocation strategies during peak laboratory hours."
            ]
        }
    }

# --------------------------------------------------
# Email Builder
# --------------------------------------------------

def build_html_email(top_df, insights, llm_output, report_date):

    rows = ""
    for r in top_df.iter_rows(named=True):
        experiment_id = r["experiment_id"]

        rows += f"""
        <tr>
            <td style="padding:10px; text-align:center;">
                <a href="{DASHBOARD_URL}?experiment_id={experiment_id}"
                target="_blank"
                style="color:#005eb8; text-decoration:none; font-weight:bold;">
                {experiment_id}
                </a>
            </td>
            <td style="padding:10px; text-align:center;">
                {r['experiment_type']}
            </td>
            <td style="padding:10px; text-align:center;">
                {r['instrument_type']}
            </td>
            <td style="padding:10px; text-align:center;">
                {r['priority_level']}
            </td>
            <td style="padding:10px; text-align:center;">
                {round(r['workflow_overrun_ratio'], 2)}
            </td>
            <td style="padding:10px; text-align:center; font-weight:bold;">
                {round(r['experiment_at_risk_score'] * 100, 1)}%
            </td>
        </tr>
    """

    rec = llm_output["recommendations"]

    immediate = "".join([f"<li>{r}</li>" for r in rec["immediate_actions"]])
    operational = "".join([f"<li>{r}</li>" for r in rec["operational_adjustments"]])
    strategic = "".join([f"<li>{r}</li>" for r in rec["strategic_considerations"]])

    return f"""
    <html>
    <body style="font-family:Arial; background:#f4f6f9; padding:30px;">

    <div style="max-width:950px; margin:auto; background:white; padding:30px;">

    <!-- Logo -->
    <div style="text-align:left;">
        <img src="cid:{LOGO_NAME}" style="height:45px; margin-bottom:20px;">
    </div>

    <h2 style="color:#003366;">Lab Experiment Delay Risk Briefing</h2>

    <p style="color:#6c757d;">
    Report generated on {report_date}
    </p>

    <!-- Executive Summary -->
    <div style="background:#f2f4f7; padding:22px; border-radius:8px; margin-bottom:25px;">
        <h3>Executive Summary</h3>
        <p>{llm_output['executive_summary']}</p>

        <h3>Operational Risk Posture</h3>
        <p>{llm_output['operational_risk_posture']}</p>

        <h3>Primary Risk Drivers</h3>
        <p>{llm_output['driver_analysis']}</p>

        <div style="margin-top:18px;">
            <div style="
                display:inline-block;
                padding:10px 16px;
                border:2px solid {insights['severity_color']};
                color:{insights['severity_color']};
                font-weight:bold;
                border-radius:6px;
                background:#ffffff;">
                {insights['severity']} — {insights['stability_label']}
            </div>
        </div>

        <div style="margin-top:20px;">
            <strong>Priority Impact (At Risk):</strong>
            {insights['priority_html']}
        </div>
    </div>

    <!-- Immediate Actions -->
    <div style="background:#f8f9fb; padding:20px; border-radius:8px; margin-bottom:20px;">
        <h3>🚨 Immediate Actions (24–48 Hours)</h3>
        <ul>{immediate}</ul>
    </div>

    <!-- Operational Adjustments -->
    <div style="background:#f8f9fb; padding:20px; border-radius:8px; margin-bottom:20px;">
        <h3>⚙ Operational Adjustments</h3>
        <ul>{operational}</ul>
    </div>

    <!-- Strategic Considerations -->
    <div style="background:#f8f9fb; padding:20px; border-radius:8px; margin-bottom:30px;">
        <h3>📈 Strategic Considerations</h3>
        <ul>{strategic}</ul>
    </div>

    <h3>
    Experiments Requiring Immediate Attention – Top {top_df.height} Critical and High Priority Experiments
    </h3>

    <table width="100%" cellpadding="0" cellspacing="0" 
        style="border-collapse:collapse; margin-top:10px; font-size:14px;">
        <tr style="background:#2c3e50; color:white;">
            <th style="padding:10px;">Experiment</th>
            <th style="padding:10px;">Type</th>
            <th style="padding:10px;">Instrument</th>
            <th style="padding:10px;">Priority</th>
            <th style="padding:10px;">Overrun Ratio</th>
            <th style="padding:10px;">Delay Probability</th>
        </tr>
        {rows}
    </table>

    <div style="text-align:center; margin-top:35px;">
    <a href="{DASHBOARD_URL}"
    style="background:#005eb8; color:white; padding:12px 24px;
            text-decoration:none; border-radius:6px; font-weight:bold;">
    🔎 Access Full Risk Dashboard
    </a>
    </div>

    <hr style="margin-top:40px;">

    <p style="font-size:12px; color:#6c757d;">
    Experiment at Risk Score represents Machine Learning probability of delay. 
    Experiment at Risk reflects classification threshold.
    </p>

    <p style="font-size:12px; color:#6c757d;">
    Generated automatically by the Roche Lab Event-Driven MLOps Intelligence Platform Powered by Amazon Web Services.
    </p>

    </div>
    </body>
    </html>
    """

# --------------------------------------------------
# Email Sender
# --------------------------------------------------

def send_email(html_content, insights):

    sg = sendgrid.SendGridAPIClient(api_key=SENDGRID_API_KEY)

    # Download logo locally
    logo_key = f"{GOLD_LAYER}/{RESOURCES}/{LOGO_NAME}.png"
    local_logo = f"{TMP_DIR}/{LOGO_NAME}.png"
    s3.download_file(BUCKET_NAME, logo_key, local_logo)

    with open(local_logo, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    attachment = Attachment()
    attachment.file_content = FileContent(encoded)
    attachment.file_type = FileType("image/png")
    attachment.file_name = FileName(f"{LOGO_NAME}.png")
    attachment.disposition = Disposition("inline")
    attachment.content_id = ContentId(f"{LOGO_NAME}")

    subject = f"🧪 {insights['severity']} — {insights['risk_pct']}% Workflows At Risk"

    message = Mail(
        from_email=EMAIL_FROM,
        to_emails=EMAIL_TO,
        subject=subject,
        html_content=html_content
    )

    message.attachment = attachment

    sg.send(message)

# --------------------------------------------------
# Lambda Handler
# --------------------------------------------------

def lambda_handler(event, context):

    report_date, s3_key = list_prediction_files()
    local_path = download_parquet(s3_key)
    df = pl.read_parquet(local_path)

    critical_risks = df.filter(
        (pl.col("priority_level") == "Critical")).sort("experiment_at_risk_score", descending=True)

    if critical_risks.height >= 10:
        top_risks = critical_risks.head(10)
    else:
        remaining_slots = 10 - critical_risks.height

        high_risks = df.filter(
            (pl.col("priority_level") == "High")
        ).sort("experiment_at_risk_score", descending=True)

        top_risks = pl.concat([
            critical_risks,
            high_risks.head(remaining_slots)])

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
        report_date.strftime("%d-%m-%Y")
    )

    send_email(html, insights)

    return {
        "status": "email_sent",
        "at_risk": insights["at_risk"],
        "risk_percentage": insights["risk_pct"]
    }