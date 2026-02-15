# inference.py
import pandas as pd
import boto3
import joblib
from io import BytesIO
import os
import logging

logging.basicConfig(level=logging.INFO)

# --------------------------------------------------
# Environment variables
# --------------------------------------------------
S3_BUCKET = os.getenv("AWS_S3_BUCKET_NAME")

ML_MODELS_PREFIX = os.getenv("AWS_S3_ML_FOLDER") + "/models"
PREPROCESSORS_PREFIX = os.getenv("AWS_S3_ML_FOLDER") + "/preprocessors"

s3 = boto3.client("s3")

# --------------------------------------------------
# Helpers
# --------------------------------------------------
def _list_objects(prefix: str):
    paginator = s3.get_paginator("list_objects_v2")
    keys = []

    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix.rstrip("/") + "/"):
        for obj in page.get("Contents", []):
            if not obj["Key"].endswith("/"):
                keys.append(obj["Key"])

    return keys


def _load_latest_joblib(prefix: str):
    keys = sorted(_list_objects(prefix))
    if not keys:
        raise RuntimeError(f"No artifacts found under s3://{S3_BUCKET}/{prefix}")

    latest_key = keys[-1]
    logging.info(f"Loading artifact: {latest_key}")

    obj = s3.get_object(Bucket=S3_BUCKET, Key=latest_key)
    buffer = BytesIO(obj["Body"].read())
    buffer.seek(0)

    return joblib.load(buffer), latest_key


def load_latest_model():
    model, key = _load_latest_joblib(ML_MODELS_PREFIX)
    return model


def load_latest_preprocessor():
    preprocessor, key = _load_latest_joblib(PREPROCESSORS_PREFIX)
    return preprocessor

# --------------------------------------------------
# Feature engineering (Must match training!)
# --------------------------------------------------
def apply_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df.assign(
        temperature_instability=lambda x: (
            x["temperature_std"] / (x["avg_temperature_c"] + 1)
        ),
        humidity_instability=lambda x: (
            x["humidity_std"] / (x["avg_humidity_pct"] + 1)
        ),
        load_pressure=lambda x: (
            x["avg_users_waiting"] * x["avg_scientist_workload"]
        ),
        queue_delay_pressure=lambda x: (
            x["avg_queue_wait_time_min"] * x["queue_high_load_fraction"]
        ),
        errors_per_hour=lambda x: (
            x["n_error_events"] / (x["total_actual_duration"] / 60 + 1)
        ),
        events_per_hour=lambda x: (
            x["n_instrument_events"] / (x["total_actual_duration"] / 60 + 1)
        ),
    )

    return df

# ---------------------------------------------
# Load artifacts ONCE at startup
# ---------------------------------------------
logging.info("Loading model and preprocessor at startup...")

MODEL = load_latest_model()
PREPROCESSOR = load_latest_preprocessor()

logging.info("Artifacts loaded successfully")

# --------------------------------------------------
# Main inference entrypoint (used by API)
# --------------------------------------------------
def run_inference_on_dataframe(
    df: pd.DataFrame,
    model_key: str = None,
    preprocessor_key: str = None
) -> pd.DataFrame:
    """
    Runs inference on an in-memory dataframe.
    Returns dataframe with predictions and risk scores.
    """

    logging.info("Starting inference pipeline")

    # --------------------------------------------------
    # Preserve identifiers
    # --------------------------------------------------
    result_df = df.copy()

    # --------------------------------------------------
    # Feature engineering
    # --------------------------------------------------
    df_fe = apply_feature_engineering(df)

    # --------------------------------------------------
    # Select final model features (Must match training!)
    # --------------------------------------------------
    model_features = [
        'experiment_type',
        'instrument_status',
        'priority_level',
        'scientist_experience_level',
        'last_incident_type',
        'max_step_delay_ratio',
        'delay_variance',
        'n_delayed_steps',
        'avg_lab_occupancy',
        'n_incidents',
        'any_incident',
        'avg_hour_of_day',
        'day_of_week',
        'n_sequence_violations',
        'any_instrument_error',
        'total_warmup_time_min',
        'total_idle_time_min',
        'temperature_range',
        'n_reagents_used',
        'min_reagent_stock',
        'events_per_step',
        'temperature_instability',
        'humidity_instability',
        'load_pressure',
        'queue_delay_pressure',
        'errors_per_hour',
        'events_per_hour'
    ]

    X = df_fe[model_features]

    # --------------------------------------------------
    # Load artifacts
    # --------------------------------------------------
    model = MODEL
    preprocessor = PREPROCESSOR

    # --------------------------------------------------
    # Transform + Predict
    # --------------------------------------------------
    X_transformed = preprocessor.transform(X)

    probabilities = model.predict_proba(X_transformed)[:, 1]

    # --------------------------------------------------
    # Attach predictions to result dataframe
    # --------------------------------------------------
    result_df["experiment_at_risk_score"] = probabilities

    # Using a threshold of 0.58 based on Cost Efficiency results
    result_df["experiment_at_risk"] = (probabilities > 0.58).astype(int)

    logging.info("Inference completed successfully")

    return result_df