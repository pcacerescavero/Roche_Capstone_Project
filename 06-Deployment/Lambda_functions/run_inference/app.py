import json
import logging
import os
import requests

logging.basicConfig(level=logging.INFO)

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

            # Fire-and-forget retraining
            try:
                requests.post(
                    retrain_url,
                    json={"object_key": key},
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