# Use slim Python image for faster builds
FROM python:3.12-slim

# Prevent Python from writing .pyc files / forcing output buffering
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set workdir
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

# Install system dependencies (optional but recommended for ML libs)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install first (better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose Streamlit port
EXPOSE 8501

# Streamlit entrypoint
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]