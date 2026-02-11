import json
import logging
import os
import requests

def lambda_handler(event, context):
    try:
        logging.info(f"Received event: {json.dumps(event)}")

        # Support both EventBridge and direct S3 trigger - they have different event formats
        if "Records" in event:
            # Direct S3 trigger format
            record = event["Records"][0]
            bucket = record["s3"]["bucket"]["name"]
            key = record["s3"]["object"]["key"]
        else:
            # EventBridge format
            bucket = event["detail"]["bucket"]["name"]
            key = event["detail"]["object"]["key"]

        logging.info(f"S3 object created: {key}")

        ML_API_URL = os.environ["ML_API_URL"]

        logging.info(f"Sending POST request to ML API at {ML_API_URL} with object key: {key}")

        response = requests.post(ML_API_URL, json={"object_key": key})

        logging.info(f"API Response {response.status_code}: {response.text}")

        return {
            "statusCode": response.status_code,
            "body": json.dumps({
                "message": "Inference completed",
                "api_response": response.json()
            })
        }

    except Exception as e:
        logging.error(f"Error processing event: {e}")
        raise