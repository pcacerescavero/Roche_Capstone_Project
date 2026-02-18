FROM python:3.12-slim

WORKDIR /opt/ml/code

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy training script
COPY retraining.py .

# SageMaker entrypoint
ENV SAGEMAKER_PROGRAM retraining.py

ENTRYPOINT ["python", "retraining.py"]