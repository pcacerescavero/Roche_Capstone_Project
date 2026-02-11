import json
import logging
import os
import requests

def lambda_handler(event, context):
    try:
        # Extract S3 info
        record = event["Records"][0]
        bucket = record["s3"]["bucket"]["name"]
        key = record["s3"]["object"]["key"]

        logging.info(f"S3 object created: {key}")

        # Flask API endpoint (Stored as Repository Variable in GitHub Actions)
        ML_API_URL = os.environ["ML_API_URL"]

        logging.info(f"Sending POST request to ML API at {ML_API_URL} with object key: {key}")

        # Send POST request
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
        logging.error(f"Error processing S3 event: {e}")
