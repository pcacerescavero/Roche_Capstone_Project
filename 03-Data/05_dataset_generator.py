import polars as pl
import numpy as np
import os

cwd = os.getcwd()
raw_data_dir = "03-Data/Raw"
processed_data_dir = "03-Data/Processed"

# --------------------------------
# 1. Load raw datasets
# --------------------------------
workflow = pl.read_parquet(f"{cwd}/{raw_data_dir}/workflow_logs.parquet")
telemetry = pl.read_parquet(f"{cwd}/{raw_data_dir}/instrument_telemetry.parquet")
reagents = pl.read_parquet(f"{cwd}/{raw_data_dir}/reagent_logs.parquet")
queue = pl.read_parquet(f"{cwd}/{raw_data_dir}/queue_logs.parquet")

# --------------------------------
# 2. Workflow-based features
# --------------------------------
workflow_agg = (
    workflow.group_by("experiment_id")
    .agg([
        pl.first("experiment_type").alias("experiment_type"),
        pl.first("scientist_id").alias("scientist_id"),
        pl.first("instrument_id").alias("instrument_id"),

        pl.count("step_id").alias("n_steps"),
        pl.sum("expected_duration_min").alias("total_expected_duration_min"),
        pl.sum("actual_duration_min").alias("total_actual_duration_min"),

        pl.mean("delay_ratio").alias("mean_step_delay_ratio"),
        pl.max("delay_ratio").alias("max_step_delay_ratio"),
        pl.std("delay_ratio").alias("delay_variance"),

        (pl.col("delay_ratio") > 1.0).cast(pl.Int32).sum().alias("n_delayed_steps"),
        (pl.col("delay_ratio") > 1.2).any().cast(pl.Int32).alias("has_any_delay"),

        pl.sum("step_sequence_violation").alias("n_sequence_violations"),
        pl.mean("queue_pressure").alias("avg_queue_pressure"),
        pl.max("queue_pressure").alias("max_queue_pressure"),
    ])
    .with_columns([
        (pl.col("n_delayed_steps") / pl.col("n_steps")).alias("step_delay_fraction"),
        (pl.col("total_actual_duration_min") /
         (pl.col("total_expected_duration_min") + 1)).alias("workflow_overrun_ratio")
    ])
)

# --------------------------------
# 3. Instrument telemetry features
# --------------------------------
telemetry_agg = (
    telemetry.filter(pl.col("experiment_id").is_not_null())
    .group_by("experiment_id")
    .agg([
        pl.count("event_id").alias("n_instrument_events"),
        pl.sum("error_flag").alias("n_error_events"),
        pl.mean("error_flag").alias("error_rate"),
        pl.max("error_flag").alias("error_flag_any"),

        pl.when(pl.col("event_type") == "warmup")
          .then(pl.col("duration_min")).otherwise(0).sum()
          .alias("total_warmup_time_min"),

        pl.when(pl.col("event_type") == "idle")
          .then(pl.col("duration_min")).otherwise(0).sum()
          .alias("total_idle_time_min"),

        pl.mean("temperature_c").alias("avg_temperature_c"),
        pl.std("temperature_c").alias("temperature_std"),
        (pl.max("temperature_c") - pl.min("temperature_c")).alias("temp_range"),

        pl.mean("humidity_pct").alias("avg_humidity_pct"),
        pl.std("humidity_pct").alias("humidity_std"),
    ])
)

workflow_agg = workflow_agg.join(telemetry_agg, on="experiment_id", how="left")

# --------------------------------
# 4. Queue features (experiment-level)
# --------------------------------
queue_agg = (
    queue.group_by("instrument_id")
    .agg([
        pl.mean("users_waiting").alias("avg_users_waiting"),
        pl.max("users_waiting").alias("max_users_waiting"),
        pl.mean("waiting_time_min").alias("avg_waiting_time_min"),
        pl.max("waiting_time_min").alias("max_waiting_time_min"),
        ((pl.col("actual_start_time") - pl.col("booking_time"))
            .dt.total_minutes()
            .mean()
            .alias("start_delay_min"))
    ])
)

workflow_agg = workflow_agg.join(queue_agg, on="instrument_id", how="left")

# --------------------------------
# 5. Reagent features
# --------------------------------
reagents_exp = reagents.filter(pl.col("linked_experiment_id").is_not_null())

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

workflow_agg = workflow_agg.join(reagent_agg, on="experiment_id", how="left")

workflow_agg = workflow_agg.with_columns([
    pl.col("n_reagents_used").fill_null(0),
    pl.col("min_reagent_stock").fill_null(0),
    pl.col("stock_volatility").fill_null(0.0),
    pl.col("n_stockout_events").fill_null(0),
    pl.col("any_reagent_issue").fill_null(0),
])

# --------------------------------
# 6. Missing value imputation
# --------------------------------
numeric_cols = [
    c for c, t in zip(workflow_agg.columns, workflow_agg.dtypes)
    if t in (pl.Float32, pl.Float64, pl.Int32, pl.Int64)
]

impute_exprs = []
for col in numeric_cols:
    skew = workflow_agg.select(pl.col(col).drop_nulls().skew()).item()

    if skew is None:
        continue

    if abs(skew) > 1:
        fill_value = workflow_agg.select(pl.col(col).median()).item()
    else:
        fill_value = workflow_agg.select(pl.col(col).mean()).item()

    impute_exprs.append(pl.col(col).fill_null(fill_value))

workflow_agg = workflow_agg.with_columns(impute_exprs)

# --------------------------------
# 7. Derived interaction features
# --------------------------------
workflow_agg = workflow_agg.with_columns([
    (pl.col("n_instrument_events") / (pl.col("n_steps") + 1)).alias("events_per_step"),
    (pl.col("avg_queue_pressure") * pl.col("error_rate")).alias("queue_pressure_x_errors"),
])

# --------------------------------
# 8. Target label (This can be tweak based on business definition)
# --------------------------------
workflow_agg = workflow_agg.with_columns([
    (
        0.4 * pl.col("workflow_overrun_ratio") +
        0.25 * pl.col("error_rate") +
        0.2 * (pl.col("avg_waiting_time_min") / 60) +
        0.15 * pl.col("any_reagent_issue")
    ).alias("operational_risk_score") # We can tweak weights as needed
])

workflow_agg = workflow_agg.with_columns([
    (pl.col("operational_risk_score") > 0.75)
    .cast(pl.Int32)
    .alias("experiment_delayed") # Binary target label
])

# --------------------------------
# 9. Save final dataset
# --------------------------------
# Create directory if it doesn't exist
os.makedirs(f"{cwd}/{processed_data_dir}", exist_ok=True)

workflow_agg.write_parquet(
    f"{cwd}/{processed_data_dir}/experiment_risk_features.parquet"
)

print("Feature engineering complete! Final dataset saved.")
