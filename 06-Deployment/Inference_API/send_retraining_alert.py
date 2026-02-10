# send_retraining_alert.py
import os
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)

# --------------------------------------------------
# Environment variables
# --------------------------------------------------
SENDGRID_API_KEY = os.environ["SENDGRID_API_KEY"]
EMAIL_FROM = os.environ["ALERT_EMAIL_FROM"]
EMAIL_TO = os.environ["ALERT_EMAIL_TO"]

# --------------------------------------------------
# HTML builder
# --------------------------------------------------
def build_html_email(drift_report: dict) -> str:
    drifted_features = drift_report.get("drifted_features", [])
    psi_scores = drift_report.get("psi_scores", {})
    root_causes = drift_report.get("likely_root_causes", [])
    metrics = drift_report.get("metrics", {})

    rows = ""
    for feature in drifted_features:
        psi = psi_scores.get(feature, "N/A")
        rows += f"""
        <tr>
            <td>{feature}</td>
            <td>{psi}</td>
        </tr>
        """

    root_cause_list = "".join(f"<li>{c}</li>" for c in root_causes)

    return f"""
    <html>
    <head>
        <style>
            body {{
                font-family: Arial, Helvetica, sans-serif;
                background-color: #f5f7fa;
                padding: 30px;
            }}
            .container {{
                background-color: #ffffff;
                padding: 30px;
                border-radius: 8px;
                max-width: 800px;
                margin: auto;
            }}
            h1 {{
                color: #b71c1c;
            }}
            h2 {{
                color: #333333;
            }}
            p {{
                color: #555555;
                line-height: 1.6;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                margin-top: 20px;
            }}
            th, td {{
                border: 1px solid #dddddd;
                padding: 10px;
                text-align: left;
            }}
            th {{
                background-color: #f0f0f0;
            }}
            .badge {{
                display: inline-block;
                padding: 6px 12px;
                background-color: #e53935;
                color: white;
                border-radius: 20px;
                font-size: 12px;
            }}
            .footer {{
                margin-top: 30px;
                font-size: 12px;
                color: #999999;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>⚠️ Model Drift Detected</h1>

            <p>
                <span class="badge">Automated Alert</span>
            </p>

            <p>
                Significant data drift has been detected in the lab experiment
                operational data. As a result, the prediction model has been
                <strong>automatically retrained</strong>.
            </p>

            <h2>📊 Drift Summary</h2>
            <ul>
                <li><strong>Mean PSI:</strong> {metrics.get("mean_psi")}</li>
                <li><strong>Features Checked:</strong> {metrics.get("n_features_checked")}</li>
                <li><strong>Drifted Features:</strong> {metrics.get("n_features_drifted")}</li>
            </ul>

            <h2>🚨 Drifted Features</h2>
            <table>
                <tr>
                    <th>Feature</th>
                    <th>PSI Score</th>
                </tr>
                {rows}
            </table>

            <h2>🔍 Likely Root Causes</h2>
            <ul>
                {root_cause_list}
            </ul>

            <h2>💡 Recommendations</h2>
            <ul>
                <li>Monitor affected features closely over the next runs</li>
                <li>Review recent lab operational changes</li>
                <li>Validate model performance post-retraining</li>
                <li>Consider operational adjustments if drift persists</li>
            </ul>

            <div class="footer">
                <p>
                    This alert was generated automatically by the Lab Experiment
                    MLOps pipeline on {datetime.now().strftime("%Y-%m-%d %H:%M UTC")}.
                </p>
            </div>
        </div>
    </body>
    </html>
    """

# --------------------------------------------------
# Public API
# --------------------------------------------------
def send_retraining_alert(drift_report: dict):
    try:
        subject = "⚠️ Model Drift Detected – Automated Retraining Triggered"

        html_content = build_html_email(drift_report)

        message = Mail(
            from_email=EMAIL_FROM,
            to_emails=EMAIL_TO,
            subject=subject,
            html_content=html_content
        )

        sg = SendGridAPIClient(SENDGRID_API_KEY)
        response = sg.send(message)

        logging.info(
            f"Retraining alert sent successfully "
            f"(status={response.status_code})"
        )

    except Exception as e:
        logging.exception("Failed to send retraining alert email")
        raise