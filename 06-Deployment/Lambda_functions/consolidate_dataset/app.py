# --------------------------------
# Imports
# --------------------------------
import boto3
import polars as pl
import numpy as np
import os
import re
from datetime import datetime

# --------------------------------
# AWS Client
# --------------------------------
s3 = boto3.client("s3")

# --------------------------------
# Environment Variable Loader
# --------------------------------
def get_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value

# --------------------------------
# Environment Variables
# --------------------------------
BUCKET_NAME = get_env("AWS_S3_BUCKET_NAME")

RAW_LAYER_PREFIX = get_env("AWS_S3_BRONZE_LAYER").rstrip("/")
RAW_LAYER_FOLDER_WORKFLOW = get_env("AWS_S3_BRONZE_LAYER_WORKFLOW").rstrip("/")
RAW_LAYER_FOLDER_TELEMETRY = get_env("AWS_S3_BRONZE_LAYER_TELEMETRY").rstrip("/")
RAW_LAYER_FOLDER_REAGENTS = get_env("AWS_S3_BRONZE_LAYER_REAGENTS").rstrip("/")
RAW_LAYER_FOLDER_QUEUE = get_env("AWS_S3_BRONZE_LAYER_QUEUE").rstrip("/")

SILVER_LAYER_PREFIX = get_env("AWS_S3_SILVER_LAYER").rstrip("/")
SILVER_LAYER_FOLDER_EXPERIMENTS = get_env("AWS_S3_SILVER_LAYER_EXPERIMENTS").rstrip("/")

SILVER_S3_PREFIX = f"{SILVER_LAYER_PREFIX}/{SILVER_LAYER_FOLDER_EXPERIMENTS}"

TMP_DIR = "/tmp"

# --------------------------------
# S3 Helpers
# --------------------------------
def list_objects(prefix: str):
    paginator = s3.get_paginator("list_objects_v2")
    keys = []

    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith("/"):
                keys.append(key)

    return keys


def get_latest_file(prefix: str, pattern: str):
    keys = list_objects(prefix)
    matches = []
    regex = re.compile(pattern)

    for key in keys:
        filename = key.split("/")[-1]
        match = regex.search(filename)
        if match:
            date = datetime.strptime(match.group(1), "%Y%m%d")
            matches.append((date, key))

    if not matches:
        raise RuntimeError(f"No matching files found in {prefix}")

    matches.sort(reverse=True)
    return matches[0][1]


def download_parquet_from_s3(key: str) -> str:
    local_path = f"{TMP_DIR}/{os.path.basename(key)}"
    s3.download_file(BUCKET_NAME, key, local_path)
    return local_path


# --------------------------------
# Lambda Handler
# --------------------------------
def lambda_handler(event, context):

    print("Starting Raw → Silver consolidation")

    # --------------------------------
    # 1. Locate Latest Bronze Files
    # --------------------------------
    workflow_key = get_latest_file(
        f"{RAW_LAYER_PREFIX}/{RAW_LAYER_FOLDER_WORKFLOW}/",
        r"workflow_logs_(\d{8})\.parquet"
    )

    telemetry_key = get_latest_file(
        f"{RAW_LAYER_PREFIX}/{RAW_LAYER_FOLDER_TELEMETRY}/",
        r"instrument_telemetry_(\d{8})\.parquet"
    )

    reagents_key = get_latest_file(
        f"{RAW_LAYER_PREFIX}/{RAW_LAYER_FOLDER_REAGENTS}/",
        r"reagent_logs_(\d{8})\.parquet"
    )

    queue_key = get_latest_file(
        f"{RAW_LAYER_PREFIX}/{RAW_LAYER_FOLDER_QUEUE}/",
        r"queue_logs_(\d{8})\.parquet"
    )

    print(f"Using workflow file: {workflow_key}")
    print(f"Using telemetry file: {telemetry_key}")
    print(f"Using reagents file: {reagents_key}")
    print(f"Using queue file: {queue_key}")

    workflow = pl.read_parquet(download_parquet_from_s3(workflow_key))
    telemetry = pl.read_parquet(download_parquet_from_s3(telemetry_key))
    reagents = pl.read_parquet(download_parquet_from_s3(reagents_key))
    queue = pl.read_parquet(download_parquet_from_s3(queue_key))

    # --------------------------------
    # 1. Workflow-based features
    # --------------------------------
    workflow = workflow.with_columns(
        (pl.col("actual_duration") / (pl.col("expected_duration") + 1e-6))
        .alias("delay_ratio")
    )

    workflow_agg = (
        workflow.group_by("experiment_id")
        .agg([
            # --------------------
            # Context / identifiers
            # --------------------
            pl.first("experiment_type").alias("experiment_type"),
            pl.first("scientist_id").alias("scientist_id"),
            pl.first("instrument_id").alias("instrument_id"),
            pl.first("instrument_type").alias("instrument_type"),
            pl.first("instrument_status").alias("instrument_status"),
            pl.first("priority_level").alias("priority_level"),
            pl.first("scientist_experience_level")
                .alias("scientist_experience_level"),
            pl.last("incident_type").alias("last_incident_type"),

            # --------------------
            # Workflow performance
            # --------------------
            pl.count("step_order").alias("n_steps"),
            pl.sum("expected_duration").alias("total_expected_duration"),
            pl.sum("actual_duration").alias("total_actual_duration"),

            pl.mean("delay_ratio").alias("mean_step_delay_ratio"),
            pl.max("delay_ratio").alias("max_step_delay_ratio"),
            pl.std("delay_ratio").alias("delay_variance"),

            (pl.col("delay_ratio") > 1.0)
                .cast(pl.Int32).sum()
                .alias("n_delayed_steps"),

            (pl.col("delay_ratio") > 1.2)
                .any().cast(pl.Int32)
                .alias("has_major_delay"),

            # --------------------
            # Human & lab load
            # --------------------
            pl.mean("scientist_workload").alias("avg_scientist_workload"),
            pl.max("scientist_workload").alias("max_scientist_workload"),
            pl.mean("lab_occupancy_level").alias("avg_lab_occupancy"),

            # --------------------
            # Incidents
            # --------------------
            pl.col("incident_flag")
                .cast(pl.Int32).sum()
                .alias("n_incidents"),

            pl.col("incident_flag")
                .any().cast(pl.Int32)
                .alias("any_incident"),

            # --------------------
            # Temporal
            # --------------------
            pl.mean("hour_of_day").alias("avg_hour_of_day"),
            pl.first("day_of_week").alias("day_of_week"),

            # --------------------
            # Integrity
            # --------------------
            pl.sum("step_sequence_violation")
                .alias("n_sequence_violations"),
        ])
        .with_columns([
            (pl.col("n_delayed_steps") / pl.col("n_steps"))
                .alias("step_delay_fraction"),

            (
                pl.col("total_actual_duration") /
                (pl.col("total_expected_duration") + 1)
            ).alias("workflow_overrun_ratio"),
        ])
    )

    # --------------------------------
    # 2. Instrument telemetry features
    # --------------------------------
    telemetry_agg = (
        telemetry
        .filter(pl.col("experiment_id").is_not_null())
        .group_by("experiment_id")
        .agg([
            pl.count("event_id").alias("n_instrument_events"),
            pl.sum("error_flag").alias("n_error_events"),
            pl.mean("error_flag").alias("error_rate"),
            pl.max("error_flag").alias("any_instrument_error"),

            pl.when(pl.col("event_type") == "warmup")
                .then(pl.col("duration_min"))
                .otherwise(0)
                .sum()
                .alias("total_warmup_time_min"),

            pl.when(pl.col("event_type") == "idle")
                .then(pl.col("duration_min"))
                .otherwise(0)
                .sum()
                .alias("total_idle_time_min"),

            pl.mean("temperature_c").alias("avg_temperature_c"),
            pl.std("temperature_c").alias("temperature_std"),
            (pl.max("temperature_c") - pl.min("temperature_c"))
                .alias("temperature_range"),

            pl.mean("humidity_pct").alias("avg_humidity_pct"),
            pl.std("humidity_pct").alias("humidity_std"),
        ])
    )

    workflow_agg = workflow_agg.join(
        telemetry_agg, on="experiment_id", how="left"
    )

    # --------------------------------
    # 3. Queue features (instrument-level)
    # --------------------------------
    queue_agg = (
        queue.group_by("instrument_id")
        .agg([
            pl.mean("users_waiting").alias("avg_users_waiting"),
            pl.max("users_waiting").alias("max_users_waiting"),
            pl.mean("waiting_time_min").alias("avg_queue_wait_time_min"),
            pl.mean("predicted_time_to_free_min")
                .alias("avg_predicted_time_to_free_min"),

            (pl.col("priority_level") == "Critical")
                .cast(pl.Int32)
                .mean()
                .alias("frac_critical_priority_in_queue"),

            (pl.col("queue_load_level") == "High")
                .cast(pl.Int32)
                .mean()
                .alias("queue_high_load_fraction"),
        ])
    )

    workflow_agg = workflow_agg.join(
        queue_agg, on="instrument_id", how="left"
    )

    # --------------------------------
    # 4. Reagent features
    # --------------------------------
    reagents_exp = reagents.filter(
        pl.col("linked_experiment_id").is_not_null()
    )

    reagent_agg = (
        reagents_exp.group_by("linked_experiment_id")
        .agg([
            pl.n_unique("reagent_id").alias("n_reagents_used"),
            pl.min("stock_level").alias("min_reagent_stock"),
            pl.std("stock_level").alias("stock_volatility"),
            pl.sum("out_of_stock").alias("n_stockout_events"),
            pl.max("out_of_stock").alias("any_reagent_issue"),
        ])
        .rename({"linked_experiment_id": "experiment_id"})
    )

    workflow_agg = workflow_agg.join(
        reagent_agg, on="experiment_id", how="left"
    )

    workflow_agg = workflow_agg.with_columns([
        pl.col("n_reagents_used").fill_null(0),
        pl.col("min_reagent_stock").fill_null(0),
        pl.col("stock_volatility").fill_null(0.0),
        pl.col("n_stockout_events").fill_null(0),
        pl.col("any_reagent_issue").fill_null(0),
    ])

    # --------------------------------
    # 5. Missing value imputation
    # --------------------------------
    numeric_cols = [
        c for c, t in zip(workflow_agg.columns, workflow_agg.dtypes)
        if t in (pl.Float32, pl.Float64, pl.Int32, pl.Int64)
    ]

    impute_exprs = []
    for col in numeric_cols:
        skew = workflow_agg.select(
            pl.col(col).drop_nulls().skew()
        ).item()

        if skew is None:
            continue

        fill_value = (
            workflow_agg.select(pl.col(col).median()).item()
            if abs(skew) > 1
            else workflow_agg.select(pl.col(col).mean()).item()
        )

        impute_exprs.append(pl.col(col).fill_null(fill_value))

    workflow_agg = workflow_agg.with_columns(impute_exprs)

    # --------------------------------
    # 6. Derived interaction features
    # --------------------------------
    workflow_agg = workflow_agg.with_columns([
        (pl.col("n_instrument_events") / (pl.col("n_steps") + 1))
            .alias("events_per_step"),

        (pl.col("error_rate") * pl.col("workflow_overrun_ratio"))
            .alias("errors_x_overrun"),

        (
            pl.col("avg_predicted_time_to_free_min") / 60
            * pl.col("workflow_overrun_ratio")
        ).alias("queue_x_overrun"),
    ])

    # --------------------------------
    # 7. Target label (queue-aware risk)
    # --------------------------------
    workflow_agg = workflow_agg.with_columns([
        (
            0.25 * pl.col("workflow_overrun_ratio") +
            0.20 * pl.col("error_rate") +
            0.10 * (pl.col("avg_predicted_time_to_free_min") / 60) +
            0.20 * pl.col("any_reagent_issue") +
            0.25 * pl.col("frac_critical_priority_in_queue")
        ).alias("operational_risk_score")
    ])

    workflow_agg = workflow_agg.with_columns([
        (pl.col("operational_risk_score") > 0.80)
            .cast(pl.Int32)
            .alias("experiment_at_risk")
    ])
    # --------------------------------
    # 8. Save to Silver Layer
    # --------------------------------
    date_str = datetime.now().strftime("%Y%m%d")

    output_file = f"{TMP_DIR}/open_experiments_consolidated_{date_str}.parquet"
    workflow_agg.write_parquet(output_file)

    s3.upload_file(
        output_file,
        BUCKET_NAME,
        f"{SILVER_S3_PREFIX}/open_experiments_consolidated_{date_str}.parquet",
    )

    print("Consolidated Dataset saved to Silver layer!")

    return {
        "statusCode": 200,
        "body": "Raw → Silver processing completed successfully"
    }