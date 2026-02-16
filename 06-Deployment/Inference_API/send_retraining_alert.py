# send_retraining_alert.py

import os
import json
import logging
import html
from datetime import datetime

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail

logging.basicConfig(level=logging.INFO)

# --------------------------------------------------
# Environment Variables and AWS Configuration
# --------------------------------------------------

SENDGRID_API_KEY = os.getenv("SENDGRID_API_KEY")
EMAIL_FROM = os.getenv("ALERT_EMAIL_FROM")
EMAIL_TO = [email.strip() for email in os.getenv("ALERT_EMAIL_TO", "").split(",") if email.strip()]
PRIMARY_MODEL = os.getenv("AWS_BEDROCK_PRIMARY_MODEL")
FALLBACK_MODEL = os.getenv("AWS_BEDROCK_FALLBACK_MODEL")
AWS_REGION = os.getenv("AWS_REGION")

if not SENDGRID_API_KEY or not EMAIL_FROM or not EMAIL_TO:
    raise RuntimeError("Missing required email configuration environment variables.")

s3 = boto3.client("s3")

if not AWS_REGION:
    raise RuntimeError("AWS_REGION must be set for Bedrock.")

bedrock = boto3.client(
    "bedrock-runtime",
    region_name=AWS_REGION)

# --------------------------------------------------
# Drift Insight Extraction
# --------------------------------------------------

def extract_drift_insights(drift_report: dict) -> dict:

    drifted_features = drift_report.get("drifted_features", [])
    psi_scores = drift_report.get("psi_scores", {})
    metrics = drift_report.get("metrics", {})

    mean_psi = float(metrics.get("mean_psi", 0))
    n_checked = int(metrics.get("n_features_checked", 0))
    n_drifted = int(metrics.get("n_features_drifted", 0))

    top_features = sorted(
        drifted_features,
        key=lambda f: psi_scores.get(f, 0),
        reverse=True
    )[:10]

    top_feature_dict = {
        f: round(float(psi_scores.get(f, 0)), 3)
        for f in top_features
    }

    if mean_psi > 0.25:
        severity = "High Drift Severity"
    elif mean_psi > 0.1:
        severity = "Moderate Drift Severity"
    else:
        severity = "Low Drift Severity"

    return {
        "mean_psi": round(mean_psi, 3),
        "n_features_checked": n_checked,
        "n_features_drifted": n_drifted,
        "drift_ratio": round(n_drifted / n_checked, 3) if n_checked else 0,
        "top_drifted_features": top_feature_dict,
        "severity": severity
    }

# --------------------------------------------------
# LLM Prompt Builder
# --------------------------------------------------

def build_drift_prompt(metrics: dict) -> str:

    return f"""
You are a senior MLOps reliability engineer supporting a pharmaceutical laboratory platform.

Analyze the provided structured model drift metrics and produce an operational intelligence briefing.

Return ONLY valid JSON with this structure:

{{
  "root_cause_analysis": "...",
  "risk_implication": "...",
  "recommendations": {{
      "immediate_actions": [],
      "monitoring_actions": [],
      "systemic_actions": []
  }}
}}

Rules:
- Be analytical, not generic.
- Do NOT exaggerate.
- Do NOT invent data.
- Maintain professional tone.
- No markdown.
- JSON only.

Metrics:
{json.dumps(metrics, indent=2)}
"""

# --------------------------------------------------
# Bedrock LLM Interaction
# --------------------------------------------------

def call_model(model_id: str, prompt: str):

    if not model_id:
        logging.warning("No model_id provided.")
        return None

    try:
        response = bedrock.converse(
            modelId=model_id,
            inferenceConfig={
                "maxTokens": 900,
                "temperature": 0.4,
                "topP": 0.9
            },
            messages=[{"role": "user", "content": [{"text": prompt}]}]
        )

        text_output = response["output"]["message"]["content"][0]["text"]

        try:
            return json.loads(text_output)
        except json.JSONDecodeError:
            logging.warning("LLM returned invalid JSON.")
            return None

    except (ClientError, BotoCoreError) as e:
        logging.exception("Bedrock invocation failed.")
        return None


def generate_drift_llm_output(metrics: dict):

    prompt = build_drift_prompt(metrics)

    output = call_model(PRIMARY_MODEL, prompt)

    if output is None and FALLBACK_MODEL:
        logging.info("Falling back to secondary model.")
        output = call_model(FALLBACK_MODEL, prompt)

    return output

# --------------------------------------------------
# Rule-Based Fallback
# --------------------------------------------------

def fallback_drift_output(metrics: dict):

    return {
        "root_cause_analysis":
            f"{metrics['n_features_drifted']} of {metrics['n_features_checked']} "
            "features show material PSI deviation. Concentration suggests upstream "
            "data distribution shifts or operational configuration changes.",

        "risk_implication":
            "Model prediction stability may degrade if distribution shift persists. "
            "Automated retraining mitigates immediate exposure; monitoring is required.",

        "recommendations": {
            "immediate_actions": [
                "Validate upstream feature pipelines for schema or distribution changes.",
                "Confirm retrained model validation metrics."
            ],
            "monitoring_actions": [
                "Track PSI across upcoming production cycles.",
                "Monitor prediction confidence distribution."
            ],
            "systemic_actions": [
                "Implement automated drift attribution logging.",
                "Review feature engineering stability assumptions."
            ]
        }
    }

# --------------------------------------------------
# HTML Builder
# --------------------------------------------------

def build_html_email(drift_report: dict, llm_output: dict) -> str:

    drifted_features = drift_report.get("drifted_features", [])
    psi_scores = drift_report.get("psi_scores", {})
    metrics = drift_report.get("metrics", {})

    rows = ""
    for feature in drifted_features:
        psi = psi_scores.get(feature)
        psi_display = round(float(psi), 3) if isinstance(psi, (int, float)) else "N/A"

        rows += f"""
        <tr>
            <td>{html.escape(str(feature))}</td>
            <td>{psi_display}</td>
        </tr>
        """

    # Safe extraction of LLM output
    root_analysis = html.escape(llm_output.get("root_cause_analysis", "Not available."))
    risk_implication = html.escape(llm_output.get("risk_implication", "Not available."))

    rec = llm_output.get("recommendations", {})

    immediate = "".join(
        f"<li>{html.escape(r)}</li>"
        for r in rec.get("immediate_actions", [])
    )

    monitoring = "".join(
        f"<li>{html.escape(r)}</li>"
        for r in rec.get("monitoring_actions", [])
    )

    systemic = "".join(
        f"<li>{html.escape(r)}</li>"
        for r in rec.get("systemic_actions", [])
    )

    return f"""
    <html>
    <body style="font-family:Arial; background:#f5f7fa; padding:30px;">
    <div style="background:white; padding:30px; border-radius:8px; max-width:800px; margin:auto;">

    <h2 style="color:#b71c1c;">⚠️ Model Drift Detected</h2>

    <p><strong>Severity:</strong> {metrics.get("mean_psi")}</p>

    <h3>📊 Drift Summary</h3>
    <ul>
        <li>Mean PSI: {metrics.get("mean_psi")}</li>
        <li>Features Checked: {metrics.get("n_features_checked")}</li>
        <li>Drifted Features: {metrics.get("n_features_drifted")}</li>
    </ul>

    <h3>🚨 Drifted Features</h3>
    <table border="1" cellpadding="8" cellspacing="0" width="100%">
        <tr><th>Feature</th><th>PSI</th></tr>
        {rows}
    </table>

    <h3>🔍 Root Cause Analysis</h3>
    <p>{root_analysis}</p>

    <h3>⚠ Risk Implication</h3>
    <p>{risk_implication}</p>

    <h3>🚨 Immediate Actions</h3>
    <ul>{immediate}</ul>

    <h3>📊 Monitoring Actions</h3>
    <ul>{monitoring}</ul>

    <h3>🏗 Systemic Improvements</h3>
    <ul>{systemic}</ul>

    <hr>
    <p style="font-size:12px;color:#777;">
    Generated automatically by the Lab Experiment MLOps Pipeline on
    {datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")}
    </p>

    </div>
    </body>
    </html>
    """

# --------------------------------------------------
# Public API
# --------------------------------------------------

def send_retraining_alert(drift_report: dict):

    insights = extract_drift_insights(drift_report)

    llm_output = generate_drift_llm_output(insights)

    if llm_output is None:
        logging.info("Using deterministic fallback output.")
        llm_output = fallback_drift_output(insights)

    subject = f"⚠️ {insights['severity']} – Automated Retraining Triggered"

    html_content = build_html_email(drift_report, llm_output)

    try:
        sg = SendGridAPIClient(SENDGRID_API_KEY)

        message = Mail(
            from_email=EMAIL_FROM,
            to_emails=EMAIL_TO,
            subject=subject,
            html_content=html_content
        )

        response = sg.send(message)

        logging.info(f"Retraining alert sent (status={response.status_code})")

    except Exception:
        logging.exception("Failed to send retraining alert email.")
        raise