# Experiment Tracking MLOps Pipeline

## Capstone Project - MBDS Term 3

**Author:** Roche - Group 1

**Date:** February 18, 2026

**Project Version:** 0.2.0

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
- **Data Processing:** Multi-layer data lake architecture (Bronze, Silver, Gold) with event-driven ETL
- **Risk Prediction:** XGBoost machine learning model predicting experiment delays with 98.1% ROC-AUC
- **Real-time Monitoring:** Event-driven architecture via AWS EventBridge for continuous risk assessment
- **Automated Alerts:** Email notifications via SendGrid for high-risk experiments
- **Interactive Dashboard:** Streamlit application with embedded Tableau for experiment monitoring
- **Model Governance:** MLflow tracking for model versioning and artifact management
- **Drift Detection:** Continuous model performance monitoring with automated retraining via SageMaker
- **Model Training at Scale:** Dockerized SageMaker training infrastructure for automated model updates

### Business Value

The system helps laboratory managers:
- Proactively identify experiments likely to experience delays
- Optimize resource allocation and scheduling
- Reduce operational costs through predictive maintenance
- Improve overall lab efficiency and throughput

## Project Structure

```
├── 01-Documents/                       # Project documentation
├── 02-Architecture/                    # Architecture diagrams
│   └── Roche_RFP_Architecture.drawio
├── 03-Data/                            # Data generation and processing
│   ├── 01_generate_workflow_logs.py
│   ├── 02_generate_instrument_telemetry.py
│   ├── 03_generate_reagent_logs.py
│   ├── 04_generate_queue_logs.py
│   ├── 05_dataset_generator.py
│   ├── config.py
│   ├── data_review.ipynb
│   ├── Raw/                            # Raw generated data
│   ├── Processed/                      # Processed datasets with feature importance
│   └── Documents/
├── 04-EDA/                             # Exploratory Data Analysis notebooks
│   ├── EDA_processed_file.ipynb        # Analysis of processed features
│   ├── EDA_workflow.ipynb
│   ├── EDA_telemetry.ipynb
│   ├── EDA_reagent.ipynb
│   ├── EDA_queue.ipynb
│   ├── helpers.py
│   └── figures/                        # EDA visualizations and summaries
├── 05-Experiment/                      # Machine learning experiments
│   ├── ML Final Model.ipynb            # Finalized XGBoost model
│   ├── ML Model I.ipynb
│   ├── ML Model II.ipynb
│   ├── ML Model III.ipynb
│   ├── helpers.py
│   └── ml_files/
├── 06-Deployment/                      # Production deployment code
│   ├── Docs/
│   ├── Experiment_interface/           # Streamlit dashboard application
│   │   ├── app.py
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── Inference_API/                  # Flask ML API for real-time inference
│   │   ├── app.py
│   │   ├── detect_drift.py
│   │   ├── inference.py
│   │   ├── retraining.py
│   │   ├── send_retraining_alert.py
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── Lambda_functions/               # Serverless processing functions
│   │   ├── template.yaml
│   │   ├── consolidate_dataset/        # Data consolidation ETL
│   │   ├── dashboard_data/             # Dashboard data synchronization
│   │   ├── generate_datasets/          # Dataset generation triggers
│   │   ├── run_inference/              # Inference orchestration
│   │   └── send_email_alert/           # Risk alert notifications
│   └── Sagemaker_Training_Image/       # Docker image for SageMaker training
│       ├── Dockerfile
│       ├── requirements.txt
│       └── retraining.py
├── 07-Deliverables/                    # Final project deliverables
│   └── ML Final Model.ipynb            # Final trained model and results
├── 00-Backups/                         # Previous versions and backups
├── pyproject.toml                      # Project configuration
├── requirements.txt                    # Dependencies
└── README.md                           # This file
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
    subgraph AWS_MLOps_Platform["AWS Event Driven Lakehouse MLOps Platform"]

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

### Model Performance with optimized threshold

| Metric | XGBoost | LightGBM |
|--------|---------|----------|
| ROC-AUC | 0.981 | 0.980 |
| Precision | 0.811 | 0.795 |
| Recall | 0.908 | 0.919 |
| F1-Score | 0.856 | 0.852 |

### Model Monitoring

- **Drift Detection:** Statistical tests for data drift
- **Performance Monitoring:** Continuous evaluation metrics
- **Automated Retraining:** Trigger-based model updates via SageMaker Training Image

## Deliverables

The `07-Deliverables` folder contains:

- **ML Final Model.ipynb:** Complete final model implementation with:
  - XGBoost model trained and optimized on full dataset
  - Feature importance analysis and visualization
  - Model evaluation metrics and performance analysis
  - Predictions with interpreted risk scores
  - Documentation of model decisions and trade-offs

## Deployment

### Infrastructure as Code

- **AWS Services:** Lambda, EC2, S3, RDS, EventBridge, Elastic Beanstalk, SageMaker
- **Containerization:** Docker for API, dashboard, and training services
- **CI/CD:** GitHub Actions for automated deployment

### Production Components

#### 1. Data Processing (Lambda Functions)

- **consolidate_dataset:** ETL pipeline to consolidate and transform raw data from Bronze to Silver layer
- **generate_datasets:** Triggers dataset generation and feature engineering workflows
- **run_inference:** Orchestrates model inference on processed data, stores predictions in Gold layer
- **send_email_alert:** Sends alerts via SendGrid for high-risk experiments
- **dashboard_data:** Synchronizes processed data for visualization in dashboards

#### 2. ML API (Flask on EC2)

RESTful API container deployed on EC2 providing:
- Real-time risk predictions via `/process` endpoint
- Model retraining triggers via `/retraining` endpoint with drift detection
- Integration with MLflow for model versioning and governance
- Automated drift detection and retraining orchestration

#### 3. Dashboard Application

Streamlit-based web interface for:
- Real-time experiment risk visualization
- Historical trend analysis
- Model performance monitoring
- Alert management and investigation

#### 4. Model Training Infrastructure

**SageMaker Training Image** provides:
- Dockerized training environment for model retraining
- Integration with processed datasets from S3
- Artifact storage in MLflow and S3
- Automated hyperparameter optimization

### Scalability Considerations

- Serverless architecture for automatic scaling
- Event-driven processing for efficient resource utilization
- Multi-layer caching for improved performance
- Containerized services for easy horizontal scaling

## Installation

### Prerequisites

- Python 3.12 or higher
- AWS CLI configured with appropriate credentials
- Docker and Docker Compose (for local deployment)
- Git

### Local Development Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd "Capstone Project"
```

2. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables (if needed):
```bash
cp .env.example .env
# Edit .env with your AWS and SendGrid configuration
```

### Data Generation Setup

Run the data generation scripts in sequence from `03-Data` directory:

```bash
cd 03-Data
python 01_generate_workflow_logs.py
python 02_generate_instrument_telemetry.py
python 03_generate_reagent_logs.py
python 04_generate_queue_logs.py
python 05_dataset_generator.py
```

This generates synthetic lab data simulating real-world experiment workflows for model training and testing.

## Usage

### Reviewing the Final Model

For the complete final model implementation and results:

```bash
Open 07-Deliverables/ML Final Model.ipynb in Jupyter
```

### Running EDA Analyses

Explore data patterns across different data sources:

```bash
cd 04-EDA
jupyter notebook EDA_workflow.ipynb      # Workflow log analysis
jupyter notebook EDA_telemetry.ipynb     # Instrument telemetry analysis
jupyter notebook EDA_reagent.ipynb       # Reagent usage patterns
jupyter notebook EDA_queue.ipynb         # Queue congestion analysis
jupyter notebook EDA_processed_file.ipynb # Final processed feature analysis
```

### Model Experimentation and Training

Review model development process:

```bash
cd 05-Experiment
jupyter notebook "ML Final Model.ipynb"   # Final production model
jupyter notebook "ML Model I.ipynb"       # Initial model iteration
jupyter notebook "ML Model II.ipynb"      # Improved model iteration
jupyter notebook "ML Model III.ipynb"     # Alternative model approaches
```

### Starting the Inference API (Production)

Deploy the ML API for real-time predictions:

```bash
cd 06-Deployment/Inference_API
python app.py
```

The API will start on `http://localhost:5000`

### Running the Dashboard Application

Start the interactive monitoring dashboard:

```bash
cd 06-Deployment/Experiment_interface
streamlit run app.py
```

The dashboard will open in your default browser

### API Endpoints

- **POST /process:** Submit experiment data and get risk prediction
  - Input: Experiment features (workflow, telemetry, reagent, queue data)
  - Output: Risk score and prediction confidence
  
- **POST /retraining:** Triggers model retraining if drift is detected
  - Input: Current dataset for drift evaluation
  - Output: Retraining status and updated model metrics

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines

- Follow PEP 8 style guidelines
- Add tests for new features and Lambda functions
- Update documentation for API changes and Lambda modifications
- Ensure all tests pass before submitting PR
- For SageMaker training changes, test locally with Docker first
- Update README with any new deployments or configurations

### Testing

```bash
# Run unit tests
pytest tests/

# Test Docker containers locally
docker build -t experiment-api:latest 06-Deployment/Inference_API/
docker run -p 5000:5000 experiment-api:latest
```

## Recent Updates (February 18, 2026)

- ✅ Finalized ML model with XGBoost achieving 0.981 ROC-AUC on test data
- ✅ Completed comprehensive EDA across all data sources (workflow, telemetry, reagent, queue)
- ✅ Implemented SageMaker Training Image for automated model retraining
- ✅ Enhanced Lambda functions for complete ETL pipeline
- ✅ Added detailed feature importance analysis and interpretation
- ✅ Project documentation and deliverables finalized

## Known Issues and Future Enhancements

- Model retraining currently requires manual trigger via API endpoint (future: fully automated via SageMaker schedules)
- Data generation is synthetic (future: integrate with actual lab systems)
- Dashboard currently supports single Tableau instance (future: multi-tenant support)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

*This capstone project demonstrates the application of MLOps principles to solve real-world laboratory management challenges through predictive analytics and automated monitoring systems.*
