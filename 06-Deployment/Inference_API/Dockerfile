# Base image
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies for pyodbc and ODBC driver
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gnupg \
    apt-transport-https \
    lsb-release \
    unixodbc-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Add Microsoft package repository for ODBC Driver 17 (modern method)
RUN curl https://packages.microsoft.com/config/ubuntu/22.04/prod.list \
        -o /etc/apt/sources.list.d/mssql-release.list \
    && curl https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor \
        > /etc/apt/trusted.gpg.d/microsoft.gpg \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y msodbcsql17 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy API code
COPY . .

# Expose Flask port
EXPOSE 5000

# Run the Flask app
CMD ["python", "app.py"]