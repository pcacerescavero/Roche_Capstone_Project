# app.py
from flask import Flask, request, jsonify
from io import BytesIO
import pandas as pd
import os
import re
from datetime import datetime
import boto3
import logging
import json

from inference import run_inference_on_dataframe
from detect_drift import detect_drift
from send_retraining_alert import send_retraining_alert

# --------------------------------------------------
# App & Logging
# --------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
app = Flask(__name__)

# --------------------------------------------------
# Environment variables
# --------------------------------------------------
S3_BUCKET = os.getenv("AWS_S3_BUCKET_NAME")
REGION = os.getenv("AWS_REGION")
SILVER_FOLDER = os.getenv("AWS_S3_SILVER_LAYER")
SILVER_DATA_FOLDER = os.getenv("AWS_S3_SILVER_LAYER_DATA_FOLDER")
SILVER_PREFIX = SILVER_FOLDER + "/" + SILVER_DATA_FOLDER

ARCHIVE_PREFIX = os.getenv("AWS_S3_ARCHIVE_LAYER")

GOLD_FOLDER = os.getenv("AWS_S3_GOLD_LAYER")
GOLD_PREDICTIONS_FOLDER = os.getenv("AWS_S3_GOLD_LAYER_PREDICTIONS")

ML_MODELS_PREFIX = os.getenv("AWS_S3_ML_FOLDER")
ML_ARTIFACTS_FOLDER = os.getenv("AWS_S3_MLFLOW_ARTIFACTS_PREFIX")

SAGEMAKER_IMAGE = os.getenv("AWS_SAGEMAKER_TRAINING_IMAGE")
SAGEMAKER_EXECUTION_ROLE = os.getenv("AWS_SAGEMAKER_EXECUTION_ROLE")

s3 = boto3.client("s3")

# --------------------------------------------------
# Helpers
# --------------------------------------------------
def load_parquet_from_s3(key: str) -> pd.DataFrame:
    obj = s3.get_object(Bucket=S3_BUCKET, Key=key)
    return pd.read_parquet(BytesIO(obj["Body"].read()))


def get_latest_archive_object():
    """
    Returns latest closed_experiments_consolidated_YYYYMMDD.parquet
    """
    paginator = s3.get_paginator("list_objects_v2")
    candidates = []

    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=f"{ARCHIVE_PREFIX}/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            match = re.search(r"closed_experiments_consolidated_(\d{8})", key)
            if match:
                date = datetime.strptime(match.group(1), "%Y%m%d")
                candidates.append((date, key))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    return candidates[0][1]


def get_latest_model_and_preprocessor():
    paginator = s3.get_paginator("list_objects_v2")
    model_keys, prep_keys = [], []

    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=f"{ML_MODELS_PREFIX}/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if "/models/" in key:
                model_keys.append(key)
            elif "/preprocessors/" in key:
                prep_keys.append(key)

    model_key = sorted(model_keys)[-1] if model_keys else None
    prep_key = sorted(prep_keys)[-1] if prep_keys else None

    return model_key, prep_key


def save_predictions_to_gold(df: pd.DataFrame, run_date: datetime) -> str:
    output_key = (
        f"{GOLD_FOLDER}/{GOLD_PREDICTIONS_FOLDER}/"
        f"predictions_{run_date.strftime('%Y%m%d')}.parquet"
    )

    buffer = BytesIO()
    df.to_parquet(buffer, index=False)
    buffer.seek(0)

    s3.put_object(
        Bucket=S3_BUCKET,
        Key=output_key,
        Body=buffer.getvalue()
    )

    return output_key

# --------------------------------------------------
# API Endpoint
# --------------------------------------------------
@app.route("/process", methods=["POST"])
def process():
    payload = request.get_json() or {}
    silver_key = payload.get("object_key")

    if not silver_key:
        return jsonify({"status": "failed", "error": "Missing object_key"}), 400

    if not silver_key.startswith(SILVER_PREFIX):
        return jsonify({
            "status": "failed",
            "error": "Invalid silver layer path"
        }), 400

    try:
        logging.info(f"Received silver object: {silver_key}")

        # --------------------------------------------------
        # Load open experiments
        # --------------------------------------------------
        open_df = load_parquet_from_s3(silver_key)

        date_match = re.search(r"(\d{8})", silver_key)
        run_date = (
            datetime.strptime(date_match.group(1), "%Y%m%d")
            if date_match else datetime.utcnow()
        )

        # --------------------------------------------------
        # Load archive baseline
        # --------------------------------------------------
        archive_key = get_latest_archive_object()
        drift_report = None
        drift_detected = False

        if archive_key:
            logging.info(f"Using archive baseline: {archive_key}")
            closed_df = load_parquet_from_s3(archive_key)

            drift_report = detect_drift(
                reference_df=closed_df,
                current_df=open_df
            )
            drift_detected = drift_report.get("drift_detected", False)

        # --------------------------------------------------
        # Model handling
        # --------------------------------------------------
        model_key, prep_key = get_latest_model_and_preprocessor()
        retrained = False

        if drift_detected or not model_key or not prep_key:
            logging.warning("Drift detected or missing model — retraining")
            retrained = True

            if drift_report:
                send_retraining_alert(drift_report)

            model_key, prep_key = get_latest_model_and_preprocessor()

        # --------------------------------------------------
        # Inference
        # --------------------------------------------------
        predictions_df = run_inference_on_dataframe(
            open_df,
            model_key=model_key,
            preprocessor_key=prep_key
        )

        # --------------------------------------------------
        # Save predictions
        # --------------------------------------------------
        output_key = save_predictions_to_gold(predictions_df, run_date)

        return jsonify({
            "status": "success",
            "input_silver_object": silver_key,
            "archive_object": archive_key,
            "drift_detected": bool(drift_detected),
            "model_retrained": bool(retrained),
            "predictions_saved_to": output_key
        }), 200

    except Exception as e:
        logging.exception("Inference pipeline failed")
        return jsonify({"status": "failed", "error": str(e)}), 500

@app.route("/retrain", methods=["POST"])
def retrain():

    payload = request.get_json() or {}
    archive_key = payload.get("object_key")

    if not archive_key:
        return jsonify({"status": "failed", "error": "Missing object_key"}), 400

    try:
        logging.info(f"Retraining triggered for: {archive_key}")

        sagemaker = boto3.client("sagemaker", region_name=REGION)
        s3 = boto3.client("s3")

        training_job_name = f"lab-experiment-risk-{int(datetime.now().timestamp())}"

        # --------------------------------------------------
        # Create proper SageMaker training manifest (JSON lines)
        # --------------------------------------------------
        manifest_key = f"ml/manifests/{training_job_name}.manifest"

        manifest_line = json.dumps({
            "source": f"s3://{S3_BUCKET}/{archive_key}"
        })

        s3.put_object(
            Bucket=S3_BUCKET,
            Key=manifest_key,
            Body=manifest_line + "\n",  # must be newline terminated
            ContentType="application/json"
        )

        logging.info(f"Manifest created at s3://{S3_BUCKET}/{manifest_key}")

        # --------------------------------------------------
        # Create SageMaker training job
        # --------------------------------------------------
        sagemaker.create_training_job(
            TrainingJobName=training_job_name,
            RoleArn=SAGEMAKER_EXECUTION_ROLE,
            AlgorithmSpecification={
                "TrainingImage": SAGEMAKER_IMAGE,
                "TrainingInputMode": "File"
            },
            InputDataConfig=[
                {
                    "ChannelName": "train",
                    "DataSource": {
                        "S3DataSource": {
                            "S3DataType": "S3Prefix",
                            "S3Uri": f"s3://{S3_BUCKET}/{ARCHIVE_PREFIX}/",
                            "S3DataDistributionType": "FullyReplicated"
                        }
                    },
                    "InputMode": "File"
                }
            ],
            OutputDataConfig={
                "S3OutputPath": f"s3://{S3_BUCKET}/{ML_MODELS_PREFIX}/{ML_ARTIFACTS_FOLDER}/"
            },
            ResourceConfig={
                "InstanceType": "ml.m5.large",
                "InstanceCount": 1,
                "VolumeSizeInGB": 10
            },
            StoppingCondition={
                "MaxRuntimeInSeconds": 3600
            },
            Environment={
                "AWS_S3_BUCKET_NAME": os.getenv("AWS_S3_BUCKET_NAME"),
                "AWS_S3_ML_FOLDER": os.getenv("AWS_S3_ML_FOLDER"),
                "AWS_S3_MLFLOW_ARTIFACTS_PREFIX": os.getenv("AWS_S3_MLFLOW_ARTIFACTS_PREFIX"),
                "AWS_S3_GOLD_LAYER": os.getenv("AWS_S3_GOLD_LAYER"),
                "AWS_S3_GOLD_VARIABLE_IMPORTANCE": os.getenv("AWS_S3_GOLD_VARIABLE_IMPORTANCE"),
                "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI"),
                "MLFLOW_EXPERIMENT_NAME": os.getenv("MLFLOW_EXPERIMENT_NAME"),
            }
        )

        logging.info(f"SageMaker training job started: {training_job_name}")

        return jsonify({
            "status": "success",
            "message": "SageMaker retraining job started",
            "training_job_name": training_job_name
        }), 200

    except Exception as e:
        logging.exception("Retraining failed")
        return jsonify({"status": "failed", "error": str(e)}), 500

# --------------------------------------------------
# Local entrypoint
# --------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))