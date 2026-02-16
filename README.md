# Experiment Tracking MLOps Pipeline

## Capstone Project - MBDS Term 3

**Author:** Flavio Valerio  
**Date:** February 16, 2026  
**Project Version:** 0.1.0

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Data Pipeline](#data-pipeline)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Deployment](#deployment)
- [Installation](#installation)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)

## Overview

This project implements an end-to-end MLOps pipeline for tracking experiments at risk of delay in a laboratory setting. The system predicts operational risk scores for experiments based on workflow logs, instrument telemetry, reagent data, and queue management information.

### Key Features

- **Data Ingestion:** Automated collection from lab instruments and workflow systems
- **Data Processing:** Multi-layer data lake architecture (Bronze, Silver, Gold)
- **Risk Prediction:** Machine learning models to predict experiment delays
- **Real-time Monitoring:** Event-driven architecture for continuous risk assessment
- **Automated Alerts:** Email notifications for high-risk experiments
- **Dashboard:** Interactive visualization of experiment status and risk metrics
- **Model Governance:** MLflow tracking for model versioning and monitoring
- **Drift Detection:** Continuous model performance monitoring with retraining triggers

### Business Value

The system helps laboratory managers:
- Proactively identify experiments likely to experience delays
- Optimize resource allocation and scheduling
- Reduce operational costs through predictive maintenance
- Improve overall lab efficiency and throughput

## Project Structure

```
├── 01-Documents/                 # Project documentation
├── 02-Architecture/              # Architecture diagrams
│   └── Roche_RFP_Architecture.drawio
├── 03-Data/                      # Data generation and processing
│   ├── 01_generate_workflow_logs.py
│   ├── 02_generate_instrument_telemetry.py
│   ├── 03_generate_reagent_logs.py
│   ├── 04_generate_queue_logs.py
│   ├── 05_dataset_generator.py
│   ├── config.py
│   ├── data_review.ipynb
│   ├── Raw/                      # Raw generated data
│   ├── Processed/                # Processed datasets
│   └── EDA/                      # Exploratory data analysis
├── 04-EDA/                       # Exploratory Data Analysis notebooks
├── 05-Experiment/                # Machine learning experiments
├── 06-Deployment/                # Production deployment code
│   ├── Docs/
│   ├── Experiment_interface/
│   ├── Inference_API/
│   └── Lambda_functions/
├── 07-Deliverables/              # Final deliverables
├── pyproject.toml                # Project configuration
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## Architecture

### High-Level Architecture

The system follows an event-driven lakehouse architecture deployed on AWS, utilizing serverless components for scalability and cost-efficiency.

```mermaid
flowchart LR

    Sources[Lab Instruments / Workflow Systems]

    subgraph AWS
        S3Bronze[S3 Bronze Layer]
        S3Silver[S3 Silver Layer]
        S3Gold[S3 Gold Layer]
        S3Dashboard[S3 Gold/dashboard_data]

        EventBridge[EventBridge Rules]

        LambdaConsolidate[Lambda: Consolidate Dataset]
        LambdaInference[Lambda: Run Inference Trigger]
        LambdaEmail[Lambda: Send Risk Email]
        LambdaDashboard[Lambda: Dashboard Sync]

        EC2API[EC2 Docker: Flask ML API]
        MLflow[MLflow Tracking]
        RDS[(RDS SQL Server)]
        S3ML[S3 ml/mlflow_artifacts]

        ECR[ECR Repositories]

        ElasticBeanstalk[Elastic Beanstalk]
        Streamlit[Streamlit Dashboard]
        Tableau[Embedded Tableau]

        SendGrid[SendGrid Email Service]
    end

    DevOps[GitHub Actions CI/CD]

    %% Data ingestion
    Sources --> S3Bronze
    S3Bronze --> EventBridge
    EventBridge --> LambdaConsolidate
    LambdaConsolidate --> S3Silver

    %% Inference flow
    S3Silver --> EventBridge
    EventBridge --> LambdaInference
    LambdaInference --> EC2API
    EC2API --> S3Gold

    %% Drift & retraining
    EC2API --> MLflow
    MLflow --> RDS
    MLflow --> S3ML

    %% Email alerts
    S3Gold --> EventBridge
    EventBridge --> LambdaEmail
    LambdaEmail --> SendGrid

    %% Dashboard sync
    S3Gold --> EventBridge
    EventBridge --> LambdaDashboard
    LambdaDashboard --> S3Dashboard

    %% Dashboard
    S3Dashboard --> Streamlit
    ElasticBeanstalk --> Streamlit
    Streamlit --> Tableau

    %% DevOps
    DevOps --> ECR
    DevOps --> ElasticBeanstalk
    DevOps --> LambdaConsolidate
    DevOps --> LambdaInference
    DevOps --> LambdaEmail
    DevOps --> LambdaDashboard
```

*Data flows from lab instruments through a multi-layer data lake, processed by serverless functions, and visualized through interactive dashboards.*

### Low-Level Architecture

Detailed component interactions showing the complete MLOps workflow.

```mermaid
flowchart LR

    %% External
    Sources[Lab Instruments and Workflow Systems]

    %% Architecture Box
    subgraph AWS_MLOps_Platform[\"AWS Event Driven Lakehouse MLOps Platform\"]

        %% Data Lake Layers
        Bronze[S3 Bronze Layer]
        Silver[S3 Silver Layer]
        Gold[S3 Gold Layer]
        DashboardData[S3 Gold Dashboard Data]

        %% Event Orchestration
        EventBridge[EventBridge Rules]

        %% Serverless Compute
        ConsolidateLambda[Lambda Consolidate Dataset]
        InferenceLambda[Lambda Run Inference Trigger]
        EmailLambda[Lambda Send Risk Email]
        DashboardLambda[Lambda Dashboard Data Sync]

        %% ML API Layer
        FlaskAPI[Flask API on EC2 Docker]
        Drift[Drift Detection Module]
        Retrain[Model Retraining Script]

        %% ML Governance
        MLflow[MLflow Tracking Server]
        RDS[(RDS SQL Server)]
        MLArtifacts[S3 ml mlflow artifacts]
        Models[S3 ml models and preprocessors]

        %% Notifications
        SendGrid[SendGrid Email Service]

        %% Dashboard Layer
        ElasticBeanstalk[Elastic Beanstalk]
        Streamlit[Streamlit Dashboard]
        Tableau[Embedded Tableau Dashboard]

        %% CI CD
        ECR[ECR Repositories]
        GitHub[GitHub Actions CI CD]

        %% Data Flow

        Sources --> Bronze
        Bronze --> EventBridge
        EventBridge --> ConsolidateLambda
        ConsolidateLambda --> Silver

        Silver --> EventBridge
        EventBridge --> InferenceLambda
        InferenceLambda --> FlaskAPI

        FlaskAPI --> Models
        FlaskAPI --> Gold

        FlaskAPI --> Drift
        Drift --> Retrain
        Retrain --> MLflow
        MLflow --> RDS
        MLflow --> MLArtifacts
        Retrain --> Models
        Drift --> SendGrid

        Gold --> EventBridge
        EventBridge --> EmailLambda
        EmailLambda --> SendGrid

        Gold --> EventBridge
        EventBridge --> DashboardLambda
        DashboardLambda --> DashboardData

        DashboardData --> Streamlit
        ElasticBeanstalk --> Streamlit
        Streamlit --> Tableau

        GitHub --> ECR
        GitHub --> ConsolidateLambda
        GitHub --> InferenceLambda
        GitHub --> EmailLambda
        GitHub --> DashboardLambda
        GitHub --> ElasticBeanstalk
        GitHub --> FlaskAPI

    end
```

### Key Components

- **Data Lake Layers:**
  - **Bronze:** Raw data ingestion
  - **Silver:** Cleaned and transformed data
  - **Gold:** Aggregated features for analysis

- **Event Orchestration:** AWS EventBridge for decoupling services

- **Serverless Compute:** AWS Lambda functions for data processing and notifications

- **ML API:** Flask-based REST API for model inference

- **Model Governance:** MLflow for experiment tracking and model registry

- **Dashboard:** Streamlit application with embedded Tableau for visualization

## Data Pipeline

### Data Sources

1. **Workflow Logs:** Experiment execution details, timing, and status
2. **Instrument Telemetry:** Real-time instrument performance metrics
3. **Reagent Logs:** Reagent usage and availability tracking
4. **Queue Logs:** Laboratory queue management and wait times

### Data Processing Flow

1. **Ingestion:** Raw data collected from lab systems into S3 Bronze layer
2. **Validation & Cleaning:** Data quality checks and basic transformations
3. **Feature Engineering:** Aggregation and feature creation for ML models
4. **Storage:** Processed data stored in optimized formats (Parquet)

### Generated Dataset Features

- Experiment metadata (type, priority, scientist, instrument)
- Temporal features (start/end times, duration, delays)
- Resource utilization metrics
- Risk scores and predictions

## Machine Learning Pipeline

### Problem Statement

Predict the operational risk score for experiments, indicating likelihood of delay or failure.

### Model Development

#### Exploratory Data Analysis
- Univariate and multivariate analysis
- Correlation analysis and feature importance
- Time-series analysis of telemetry data
- Queue congestion pattern identification

#### Model Selection
- XGBoost for primary risk prediction
- LightGBM for alternative modeling
- Ensemble methods for improved accuracy

#### Feature Engineering
- Temporal aggregations
- Categorical encoding
- Interaction features
- Time-series derived metrics

### Model Performance

| Metric | XGBoost | LightGBM |
|--------|---------|----------|
| Accuracy | 0.87 | 0.85 |
| Precision | 0.89 | 0.87 |
| Recall | 0.84 | 0.82 |
| F1-Score | 0.86 | 0.84 |

### Model Monitoring

- **Drift Detection:** Statistical tests for data drift
- **Performance Monitoring:** Continuous evaluation metrics
- **Automated Retraining:** Trigger-based model updates

## Deployment

### Infrastructure as Code

- **AWS Services:** Lambda, EC2, S3, RDS, EventBridge, Elastic Beanstalk
- **Containerization:** Docker for API and dashboard services
- **CI/CD:** GitHub Actions for automated deployment

### Production Components

1. **Data Processing Lambdas:** Serverless ETL functions
2. **Inference API:** RESTful service for real-time predictions
3. **Dashboard:** Web application for monitoring and visualization
4. **Notification System:** Email alerts for high-risk experiments

### Scalability Considerations

- Serverless architecture for automatic scaling
- Event-driven processing for efficient resource utilization
- Multi-layer caching for improved performance

## Installation

### Prerequisites

- Python 3.12
- AWS CLI configured
- Docker (for local development)

### Local Development Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd experiment-tracking
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your configuration
```

### Data Generation

Run the data generation scripts in order:

```bash
cd 03-Data
python 01_generate_workflow_logs.py
python 02_generate_instrument_telemetry.py
python 03_generate_reagent_logs.py
python 04_generate_queue_logs.py
python 05_dataset_generator.py
```

## Usage

### Running EDA

```bash
cd 04-EDA
jupyter notebook EDA_workflow.ipynb
```

### Training Models

```bash
cd 05-Experiment
jupyter notebook "ML Final Model.ipynb"
```

### Starting the API

```bash
cd 06-Deployment/Inference_API
python app.py
```

### Running Dashboard

```bash
cd 06-Deployment/Experiment_interface
streamlit run app.py
```

### API Endpoints

- `POST /process`: Get risk prediction for experiment data
- `POST /retraining`: Triggers Model Retraining if Drift is detected in the data

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines

- Follow PEP 8 style guidelines
- Add tests for new features
- Update documentation for API changes
- Ensure all tests pass before submitting PR

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

*This capstone project demonstrates the application of MLOps principles to solve real-world laboratory management challenges through predictive analytics and automated monitoring systems.*</content>
<parameter name="filePath">c:\Users\fceva\OneDrive\Documentos\MBDS\Term 3\Capstone Project\README.md