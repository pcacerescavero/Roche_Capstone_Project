# retraining.py
import os
import re
import joblib
import boto3
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from datetime import datetime
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from lightgbm import LGBMClassifier
import logging

logging.basicConfig(level=logging.INFO)

# --------------------------------------------------
# Environment
# --------------------------------------------------
S3_BUCKET = os.getenv("AWS_S3_BUCKET_NAME")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "LabExperimentRisk")

MLFLOW_ARTIFACT_PREFIX = os.getenv("AWS_S3_ML_FOLDER") + "/" + os.getenv("AWS_S3_MLFLOW_ARTIFACTS_PREFIX")

GOLD_LAYER = os.getenv("AWS_S3_GOLD_LAYER")
VAR_IMP_FOLDER = os.getenv("AWS_S3_GOLD_VARIABLE_IMPORTANCE")

ML_MODELS_PREFIX = os.getenv("AWS_S3_ML_FOLDER") + "/models"
PREPROCESSORS_PREFIX = os.getenv("AWS_S3_ML_FOLDER") + "/preprocessors"

s3 = boto3.client("s3")

# --------------------------------------------------
# MLflow setup
# --------------------------------------------------
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

client = mlflow.tracking.MlflowClient()
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    artifact_location = f"s3://{S3_BUCKET}/{MLFLOW_ARTIFACT_PREFIX}"
    experiment_id = client.create_experiment(
        EXPERIMENT_NAME,
        artifact_location=artifact_location
    )
else:
    experiment_id = experiment.experiment_id

mlflow.set_experiment(experiment_id=experiment_id)

# --------------------------------------------------
# Helpers
# --------------------------------------------------
def _next_version(prefix, base):
    resp = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
    versions = []

    for obj in resp.get("Contents", []):
        m = re.search(fr"{base}_(\d+\.\d+)", obj["Key"])
        if m:
            versions.append(float(m.group(1)))

    return f"{base}_{max(versions)+0.1:.1f}.pkl" if versions else f"{base}_1.0.pkl"


def save_df_to_s3(df, key):
    buf = BytesIO()
    df.to_parquet(buf, index=False)
    buf.seek(0)
    s3.put_object(Bucket=S3_BUCKET, Key=key, Body=buf.getvalue())

# --------------------------------------------------
# Main retraining entrypoint
# --------------------------------------------------
def retrain_model_on_dataframe(df: pd.DataFrame):
    logging.info("Starting model retraining")

    # Adding Random State for reproducibility
    RANDOM_STATE = 1995

    df_model = df.copy()

    target = "experiment_at_risk"

    # Dropping identifiers, leakage, and redundant features
    DROP_COLS = [
    # Identifiers
    "experiment_id",
    "scientist_id",
    "instrument_id",

    # Target leakage
    "operational_risk_score",

    # Direct components of the label
    "frac_critical_priority_in_queue",
    "workflow_overrun_ratio",
    "error_rate",
    "avg_predicted_time_to_free_min",
    "any_reagent_issue",
    "queue_x_overrun",
    "errors_x_overrun",

    # Redundant features
    "has_major_delay",
    "max_users_waiting",]

    # Dropping columns from DF
    df_model = df_model.drop(columns=DROP_COLS, errors="ignore")

    # Creating new features based on domain knowledge
    df_model = df_model.assign(
    temperature_instability=lambda x: (
        x["temperature_std"] / (x["avg_temperature_c"] + 1)
    ),
    humidity_instability=lambda x: (
        x["humidity_std"] / (x["avg_humidity_pct"] + 1)
    ),
    load_pressure=lambda x: (
        x["avg_users_waiting"] * x["avg_scientist_workload"]
    ),
    queue_delay_pressure=lambda x: (
        x["avg_queue_wait_time_min"] * x["queue_high_load_fraction"]
    ),
    errors_per_hour=lambda x: (
        x["n_error_events"] / (x["total_actual_duration"] / 60 + 1)
    ),
    events_per_hour=lambda x: (
        x["n_instrument_events"] / (x["total_actual_duration"] / 60 + 1)
    ),
)
    # Dropping original features after engineering
    DROP_AFTER_ENGINEERING = [
    "total_expected_duration",
    "total_actual_duration",
    "mean_step_delay_ratio",
    "step_delay_fraction",
    "temperature_std",
    "avg_temperature_c",
    "humidity_std",
    "avg_humidity_pct",
    "avg_users_waiting",
    "avg_scientist_workload",
    "avg_queue_wait_time_min",
    "queue_high_load_fraction",
    "n_error_events",
    "n_instrument_events"]

    df_model = df_model.drop(columns=DROP_AFTER_ENGINEERING)

    # Select numeric features for correlation analysis
    numeric_features = df_model.select_dtypes(
        include=["int32", "uint32","int64", "float64"]
    ).columns.tolist()

    numeric_features.remove(target)

    # Compute correlation matrix
    corr_matrix = df_model[numeric_features].corr().abs()

    # Select upper triangle of correlation matrix to identify highly correlated features and avoid redundancy in feature selection
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    # Highly correlated features
    redundant = [col for col in upper.columns if any(upper[col] > 0.99)]

    # Near-zero correlation with target
    target_corr = (
        df_model[numeric_features + [target]]
        .corr()[target]
        .abs()
        .sort_values(ascending=False))

    # Confirm that the target itself has a correlation of 1.0 and is not mistakenly included in the irrelevant features
    irrelevant = target_corr[target_corr < 0.001].index.tolist()

    # Select features to drop based on high correlation and low correlation with target
    columns_to_drop = []

    for col in redundant:
        correlated_features = upper.index[upper[col] > 0.99].tolist()

        for feature in correlated_features:
            if target_corr[feature] >= target_corr[col]:
                columns_to_drop.append(col)
            else:
                columns_to_drop.append(feature)

    columns_to_drop = list(set(columns_to_drop + irrelevant))

    # Drop identified features from the model dataset
    df_model = df_model.drop(columns=columns_to_drop)

    # Identify categorical and numerical columns for preprocessing
    cat_cols = df_model.select_dtypes(include=["object"]).columns.tolist()
    num_cols = df_model.select_dtypes(include=["int32", "uint32","int64", "float64"]).columns.tolist()
    num_cols.remove("experiment_at_risk")

    # Numerical zero-variance check
    num_variances = df_model[num_cols].var()

    zero_var_num = num_variances[num_variances == 0].index.tolist()

    # Categorical zero-variance check
    zero_var_cat = [
        col for col in cat_cols
        if df_model[col].nunique(dropna=False) <= 1
    ]

    # Combine zero-variance features
    zero_variance_features = zero_var_num + zero_var_cat

    # Remove zero-variance features
    print(f"Removing {len(zero_variance_features)} zero-variance features")
    df_model = df_model.drop(columns=zero_variance_features)

    # Updating column lists after dropping zero-variance features
    cat_cols = [col for col in cat_cols if col not in zero_variance_features]
    num_cols = [col for col in num_cols if col not in zero_variance_features]

    # Impute missing values
    df_model[cat_cols] = df_model[cat_cols].fillna("Unknown")

    for col in num_cols:
        if abs(df_model[col].skew()) > 1:
            df_model[col] = df_model[col].fillna(df_model[col].median())
        else:
            df_model[col] = df_model[col].fillna(df_model[col].mean())


    X = df_model.drop(columns="experiment_at_risk")
    y = df_model["experiment_at_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=1995)

    # Define preprocessing pipelines for numeric and categorical features
    numerical_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler())
        ])

    categorical_pipeline = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", 
                                drop="first", sparse_output=False))
        ])

    # Combine pipelines into a ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[("num", numerical_pipeline, num_cols),
                    ("cat", categorical_pipeline, cat_cols),
        ], remainder="drop")
    
    # Fit the preprocessor on the training data and transform both training and test sets
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    # Addressing class imbalance with scale_pos_weight for LightGBM
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = (neg / pos) if pos > 0 else 1.0
    print(f"scale_pos_weight (neg/pos) = {scale_pos_weight:.3f}")

    # Define the LightGBM model and hyperparameter search space
    model  = LGBMClassifier(objective="binary",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                            scale_pos_weight=scale_pos_weight,
                            verbosity=-1)

    param_grid = {"clf__n_estimators": [300, 600, 900],     
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__num_leaves": [31, 63, 127],
                "clf__max_depth": [-1, 5, 10],
                "clf__min_child_samples": [20, 40, 80],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
                "clf__reg_alpha": [0.0, 0.5, 1.0],
                "clf__reg_lambda": [0.5, 1.0, 10.0],
                }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE)

    # Using RandomizedSearchCV for more efficient hyperparameter tuning
    grid_search  = RandomizedSearchCV(estimator=model,
                                    param_distributions=param_grid,
                                    n_iter=30,
                                    scoring="roc_auc",
                                    cv=cv,
                                    n_jobs=-1,
                                    verbose=1,
                                    refit=True,
                                    random_state=RANDOM_STATE
                                )

    # --------------------------------------------------
    # MLflow logging
    # --------------------------------------------------
    with mlflow.start_run():

        grid_search.fit(X_train, y_train)
        best_params = grid_search.best_params_
        mlflow.log_params(best_params)

        preds = grid_search.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "f1": f1_score(y_test, preds)
        }

        mlflow.log_metrics(metrics)

        # ----------------------------
        # Confusion Matrix
        # ----------------------------
        cm = confusion_matrix(y_test, preds)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plt.tight_layout()

        cm_path = "confusion_matrix.png"
        plt.savefig(cm_path)
        mlflow.log_artifact(cm_path)
        plt.close()

        # ----------------------------
        # Variable importance
        # ----------------------------
        best_model = grid_search.best_estimator_

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        importances = best_model.feature_importances_

        var_imp_df = (
            pd.DataFrame({
                "feature": feature_names,
                "importance": importances
            })
            .sort_values("importance", ascending=False)
        )

        # Plot
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(
            data=var_imp_df.head(20),
            x="importance",
            y="feature",
            ax=ax
        )
        plt.tight_layout()

        imp_plot_path = "feature_importance.png"
        plt.savefig(imp_plot_path)
        mlflow.log_artifact(imp_plot_path)
        plt.close()

        # Save importance DF to GOLD
        date = datetime.now().strftime("%Y%m%d")
        var_imp_key = (
            f"{GOLD_LAYER}/{VAR_IMP_FOLDER}/"
            f"variable_importance_{date}.parquet"
        )
        save_df_to_s3(var_imp_df, var_imp_key)

        # ----------------------------
        # Save artifacts to S3
        # ----------------------------
        model_name = _next_version(ML_MODELS_PREFIX, "experiment_risk_model")
        prep_name = _next_version(PREPROCESSORS_PREFIX, "experiment_risk_preprocessor")

        joblib.dump(best_model, "/tmp/model.pkl")
        joblib.dump(preprocessor, "/tmp/prep.pkl")

        s3.upload_file("/tmp/model.pkl", S3_BUCKET, f"{ML_MODELS_PREFIX}/{model_name}")
        s3.upload_file("/tmp/prep.pkl", S3_BUCKET, f"{PREPROCESSORS_PREFIX}/{prep_name}")

        mlflow.log_param("model_type", "LGBMClassifier")
        mlflow.set_tag("model_s3_key", f"{ML_MODELS_PREFIX}/{model_name}")
        mlflow.set_tag("preprocessor_s3_key", f"{PREPROCESSORS_PREFIX}/{prep_name}")

        logging.info("Retraining completed and logged to MLflow")

if __name__ == "__main__":

    logging.info("Running retraining inside SageMaker")

    train_path = "/opt/ml/input/data/train"

    # Check that SageMaker actually mounted the channel
    if not os.path.exists(train_path):
        raise RuntimeError(f"{train_path} not found — SageMaker channel not mounted")

    files = [f for f in os.listdir(train_path) if f.endswith(".parquet")]

    if not files:
        raise RuntimeError("No training file found in train channel")
    
    # Pick latest by filename date
    latest_file = sorted(files)[-1]
    training_file = os.path.join(train_path, latest_file)

    logging.info(f"Loading training data from: {training_file}")

    df = pd.read_parquet(training_file)

    retrain_model_on_dataframe(df)

    logging.info("SageMaker retraining completed")
