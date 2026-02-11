import os
import re
import boto3
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)

s3 = boto3.client("s3")

# ---------------------------------------------------------
# Environment Variables
# ---------------------------------------------------------
BUCKET = os.environ["AWS_S3_BUCKET_NAME"]

ARCHIVE_PREFIX = os.environ["AWS_S3_ARCHIVE_LAYER"]
GOLD_PREFIX = os.environ["AWS_S3_GOLD_LAYER"]
BRONZE_PREFIX = os.environ["AWS_S3_BRONZE_LAYER"]

PREDICTIONS_FOLDER = os.environ["AWS_S3_GOLD_LAYER_PREDICTIONS"]
VARIABLE_IMPORTANCE_FOLDER = os.environ["AWS_S3_GOLD_LAYER_VARIABLE_IMPORTANCE"]
DASHBOARD_FOLDER = os.environ["AWS_S3_GOLD_LAYER_DASHBOARD_DATA"]

# Bronze subfolders
BRONZE_INSTRUMENT_FOLDER = os.environ["AWS_S3_BRONZE_LAYER_TELEMETRY"]
BRONZE_QUEUE_FOLDER = os.environ["AWS_S3_BRONZE_LAYER_QUEUE"]
BRONZE_REAGENTS_FOLDER = os.environ["AWS_S3_BRONZE_LAYER_REAGENTS"]
BRONZE_WORKFLOW_FOLDER = os.environ["AWS_S3_BRONZE_LAYER_WORKFLOW"]

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def list_objects(prefix):
    paginator = s3.get_paginator("list_objects_v2")
    keys = []

    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith("/"):
                keys.append(key)

    return keys


def get_latest_file(prefix, pattern):
    """
    Find latest file in prefix using YYYYMMDD pattern.
    """
    keys = list_objects(prefix)

    matches = []
    regex = re.compile(pattern)

    for key in keys:
        filename = key.split("/")[-1]
        match = regex.search(filename)
        if match:
            date = datetime.strptime(match.group(1), "%Y%m%d")
            matches.append((date, key))

    if not matches:
        logging.warning(f"No matching files found in {prefix}")
        return None

    matches.sort(reverse=True)
    return matches[0][1]


def overwrite_dashboard_file(source_key, destination_filename):
    destination_key = f"{GOLD_PREFIX}/{DASHBOARD_FOLDER}/{destination_filename}"

    logging.info(f"Overwriting {destination_key} with {source_key}")

    s3.copy_object(
        Bucket=BUCKET,
        CopySource={"Bucket": BUCKET, "Key": source_key},
        Key=destination_key,
    )


# ---------------------------------------------------------
# Lambda Handler
# ---------------------------------------------------------
def lambda_handler(event, context):

    logging.info("Dashboard refresh triggered")

    # =====================================================
    # GOLD LAYER SYNC
    # =====================================================

    # 1️. Latest Predictions
    pred_prefix = f"{GOLD_PREFIX}/{PREDICTIONS_FOLDER}/"
    pred_pattern = r"predictions_(\d{8})\.parquet"

    latest_pred = get_latest_file(pred_prefix, pred_pattern)

    if latest_pred:
        overwrite_dashboard_file(
            latest_pred,
            "latest_predictions.parquet"
        )

    # 2️. Latest Variable Importance
    var_prefix = f"{GOLD_PREFIX}/{VARIABLE_IMPORTANCE_FOLDER}/"
    var_pattern = r"variable_importance_(\d{8})\.(csv|parquet)"

    latest_var = get_latest_file(var_prefix, var_pattern)

    if latest_var:
        overwrite_dashboard_file(
            latest_var,
            "latest_variable_importance.parquet"
        )

    # 3️. Latest Closed Experiments
    archive_prefix = f"{ARCHIVE_PREFIX}/"
    archive_pattern = r"closed_experiments_consolidated_(\d{8})\.parquet"

    latest_archive = get_latest_file(archive_prefix, archive_pattern)

    if latest_archive:
        overwrite_dashboard_file(
            latest_archive,
            "latest_closed_experiments.parquet"
        )

    # =====================================================
    # BRONZE LAYER SYNC (Row-Level Detail for Dashboard)
    # =====================================================

    bronze_sources = [
        (
            f"{BRONZE_PREFIX}/{BRONZE_INSTRUMENT_FOLDER}/",
            r"instrument_telemetry_(\d{8})\.parquet",
            "latest_instrument_telemetry.parquet"
        ),
        (
            f"{BRONZE_PREFIX}/{BRONZE_QUEUE_FOLDER}/",
            r"queue_logs_(\d{8})\.parquet",
            "latest_queue_logs.parquet"
        ),
        (
            f"{BRONZE_PREFIX}/{BRONZE_REAGENTS_FOLDER}/",
            r"reagent_logs_(\d{8})\.parquet",
            "latest_reagents_logs.parquet"
        ),
        (
            f"{BRONZE_PREFIX}/{BRONZE_WORKFLOW_FOLDER}/",
            r"workflow_logs_(\d{8})\.parquet",
            "latest_workflows_logs.parquet"
        ),
    ]

    for prefix, pattern, output_name in bronze_sources:
        latest_file = get_latest_file(prefix, pattern)

        if latest_file:
            overwrite_dashboard_file(
                latest_file,
                output_name
            )

        for prefix, pattern, output_name in bronze_sources:
            latest_file = get_latest_file(prefix, pattern)

            if latest_file:
                overwrite_dashboard_file(
                    latest_file,
                    output_name
                )

    logging.info("Dashboard layer successfully refreshed")

    return {
        "statusCode": 200,
        "body": "Dashboard updated with latest Gold and Bronze Data"
    }