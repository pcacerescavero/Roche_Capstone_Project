# -------------------------------------------------------
# Base image
# -------------------------------------------------------
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# -------------------------------------------------------
# Install system dependencies
# -------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gnupg \
    apt-transport-https \
    lsb-release \
    unixodbc \
    unixodbc-dev \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# -------------------------------------------------------
# Install Microsoft ODBC Driver 17 for SQL Server
# -------------------------------------------------------
RUN curl https://packages.microsoft.com/config/ubuntu/22.04/prod.list \
        -o /etc/apt/sources.list.d/mssql-release.list \
    && curl https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor \
        > /etc/apt/trusted.gpg.d/microsoft.gpg \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y msodbcsql17 \
    && rm -rf /var/lib/apt/lists/*

# -------------------------------------------------------
# Set SageMaker working directory
# -------------------------------------------------------
WORKDIR /opt/ml/code

# -------------------------------------------------------
# Install Python dependencies
# -------------------------------------------------------
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# -------------------------------------------------------
# Copy training script
# -------------------------------------------------------
COPY retraining.py .

# -------------------------------------------------------
# SageMaker entrypoint
# -------------------------------------------------------
ENV SAGEMAKER_PROGRAM=retraining.py

# Expose SageMaker "train" contract
RUN printf '#!/bin/bash\npython /opt/ml/code/retraining.py\n' > /usr/local/bin/train \
    && chmod +x /usr/local/bin/train