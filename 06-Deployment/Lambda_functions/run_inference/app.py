import json
import logging
import os
import requests
import boto3
import re
from datetime import datetime

logging.basicConfig(level=logging.INFO)

# Starting Client Configuration
s3 = boto3.client("s3")

# --------------------------------------------------
# Environment variables
# --------------------------------------------------
S3_BUCKET = os.getenv("AWS_S3_BUCKET_NAME")
ARCHIVE_PREFIX = os.getenv("AWS_S3_ARCHIVE_LAYER")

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

def lambda_handler(event, context):
    try:
        logging.info(f"Received event: {json.dumps(event)}")

        # -----------------------------------------
        # Extract S3 key (S3 or EventBridge format)
        # -----------------------------------------
        if "Records" in event:
            record = event["Records"][0]
            bucket = record["s3"]["bucket"]["name"]
            key = record["s3"]["object"]["key"]
        else:
            bucket = event["detail"]["bucket"]["name"]
            key = event["detail"]["object"]["key"]

        logging.info(f"S3 object created: {key}")

        ML_API_URL = os.environ["ML_API_URL"]

        # -----------------------------------------
        # 1. Call inference endpoint
        # -----------------------------------------
        process_url = f"{ML_API_URL}/process"

        logging.info(f"Calling inference endpoint: {process_url}")

        response = requests.post(
            process_url,
            json={"object_key": key},
            timeout=60
        )

        logging.info(f"Inference response {response.status_code}: {response.text}")

        response.raise_for_status()

        result = response.json()

        # -----------------------------------------
        # 2. If drift detected → trigger retraining
        # -----------------------------------------
        if result.get("drift_detected"):
            retrain_url = f"{ML_API_URL}/retrain"

            logging.warning("Drift detected — triggering retraining")

            latest_archive_key = get_latest_archive_object(bucket)

            # Fire-and-forget retraining
            try:
                requests.post(
                    retrain_url,
                    json={"object_key": latest_archive_key},
                    timeout=5   # Do NOT wait for training
                )
                logging.info("Retraining endpoint triggered successfully")
            except Exception as retrain_error:
                logging.error(f"Retraining trigger failed: {retrain_error}")

        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Inference completed",
                "api_response": result
            })
        }

    except Exception as e:
        logging.error(f"Error processing event: {e}")
        raise