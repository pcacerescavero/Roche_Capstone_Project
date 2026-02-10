# --------------------------------
# Imports
# --------------------------------
import boto3
import polars as pl
import numpy as np
import os
from datetime import datetime

# --------------------------------
# AWS Clients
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

# Bronze / Raw layer
RAW_LAYER_PREFIX = get_env("AWS_S3_BRONZE_LAYER").rstrip("/")
RAW_LAYER_FOLDER_WORKFLOW = get_env("AWS_S3_BRONZE_LAYER_WORKFLOW").rstrip("/")
RAW_LAYER_FOLDER_TELEMETRY = get_env("AWS_S3_BRONZE_LAYER_TELEMETRY").rstrip("/")
RAW_LAYER_FOLDER_REAGENTS = get_env("AWS_S3_BRONZE_LAYER_REAGENTS").rstrip("/")
RAW_LAYER_FOLDER_QUEUE = get_env("AWS_S3_BRONZE_LAYER_QUEUE").rstrip("/")

# Silver layer
SILVER_LAYER_PREFIX = get_env("AWS_S3_SILVER_LAYER").rstrip("/")
SILVER_LAYER_FOLDER_EXPERIMENTS = get_env(
    "AWS_S3_SILVER_LAYER_EXPERIMENTS"
).rstrip("/")

SILVER_S3_PREFIX = (
    f"{SILVER_LAYER_PREFIX}/{SILVER_LAYER_FOLDER_EXPERIMENTS}"
)

# Lambda temp storage
TMP_DIR = "/tmp"

# --------------------------------
# S3 Helper Functions
# --------------------------------
def s3_key(prefix: str, folder: str, filename: str) -> str:
    return f"{prefix}/{folder}/{filename}"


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
    # 1. Load raw datasets
    # --------------------------------
    workflow = pl.read_parquet(
        download_parquet_from_s3(
            s3_key(
                RAW_LAYER_PREFIX,
                RAW_LAYER_FOLDER_WORKFLOW,
                "workflow_logs.parquet",
            )
        )
    )

    telemetry = pl.read_parquet(
        download_parquet_from_s3(
            s3_key(
                RAW_LAYER_PREFIX,
                RAW_LAYER_FOLDER_TELEMETRY,
                "instrument_telemetry.parquet",
            )
        )
    )

    reagents = pl.read_parquet(
        download_parquet_from_s3(
            s3_key(
                RAW_LAYER_PREFIX,
                RAW_LAYER_FOLDER_REAGENTS,
                "reagent_logs.parquet",
            )
        )
    )

    queue = pl.read_parquet(
        download_parquet_from_s3(
            s3_key(
                RAW_LAYER_PREFIX,
                RAW_LAYER_FOLDER_QUEUE,
                "queue_logs.parquet",
            )
        )
    )

    # --------------------------------
    # 2. Workflow-based features
    # --------------------------------
    workflow = workflow.with_columns(
        (pl.col("actual_duration") / (pl.col("expected_duration") + 1e-6))
        .alias("delay_ratio")
    )

    workflow_agg = (
        workflow.group_by("experiment_id")
        .agg([
            pl.first("experiment_type"),
            pl.first("scientist_id"),
            pl.first("instrument_id"),
            pl.first("instrument_type"),
            pl.first("instrument_status"),
            pl.first("priority_level"),
            pl.first("scientist_experience_level"),
            pl.last("incident_type"),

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

            pl.mean("scientist_workload").alias("avg_scientist_workload"),
            pl.max("scientist_workload").alias("max_scientist_workload"),
            pl.mean("lab_occupancy_level").alias("avg_lab_occupancy"),

            pl.col("incident_flag")
                .cast(pl.Int32).sum()
                .alias("n_incidents"),

            pl.col("incident_flag")
                .any().cast(pl.Int32)
                .alias("any_incident"),

            pl.mean("hour_of_day").alias("avg_hour_of_day"),
            pl.first("day_of_week"),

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
    # 3. Instrument telemetry features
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
    # 4. Queue features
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
                .cast(pl.Int32).mean()
                .alias("frac_critical_priority_in_queue"),

            (pl.col("queue_load_level") == "High")
                .cast(pl.Int32).mean()
                .alias("queue_high_load_fraction"),
        ])
    )

    workflow_agg = workflow_agg.join(
        queue_agg, on="instrument_id", how="left"
    )

    # --------------------------------
    # 5. Reagent features
    # --------------------------------
    reagent_agg = (
        reagents
        .filter(pl.col("linked_experiment_id").is_not_null())
        .group_by("linked_experiment_id")
        .agg([
            pl.n_unique("reagent_id").alias("n_reagents_used"),
            pl.min("stock_level").alias("min_reagent_stock"),
            pl.std("stock_level").alias("stock_volatility"),
            pl.sum("out_of_stock").alias("n_stockout_events"),
            pl.max("out_of_stock").alias("any_reagent_issue"),
        ])
        .rename({"linked_experiment_id": "experiment_id"})
    )

    workflow_agg = (
        workflow_agg
        .join(reagent_agg, on="experiment_id", how="left")
        .fill_null(0)
    )

    # --------------------------------
    # 6. Interaction features
    # --------------------------------
    workflow_agg = workflow_agg.with_columns([
        (pl.col("n_instrument_events") / (pl.col("n_steps") + 1))
            .alias("events_per_step"),

        (pl.col("error_rate") * pl.col("workflow_overrun_ratio"))
            .alias("errors_x_overrun"),

        (
            (pl.col("avg_predicted_time_to_free_min") / 60)
            * pl.col("workflow_overrun_ratio")
        ).alias("queue_x_overrun"),
    ])

    # --------------------------------
    # 7. Risk score & label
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
    # 8. Save to Silver layer
    # --------------------------------
    date_str = datetime.now().strftime("%Y%m%d")

    output_file = f"{TMP_DIR}/experiments_consolidated_{date_str}.parquet"
    workflow_agg.write_parquet(output_file)

    s3.upload_file(
        output_file,
        BUCKET_NAME,
        f"{SILVER_S3_PREFIX}/experiments_consolidated_{date_str}.parquet",
    )

    print("Silver dataset successfully written")

    return {
        "statusCode": 200,
        "body": "Raw → Silver processing completed successfully"
    }