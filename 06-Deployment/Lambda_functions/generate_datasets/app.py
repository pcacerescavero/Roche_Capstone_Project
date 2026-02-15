import os
import io
import boto3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ===============================
# Environment variables and S3 client setup
# ===============================
S3_BUCKET = os.environ["AWS_S3_BUCKET_NAME"]
BRONZE = os.environ["AWS_S3_BRONZE_LAYER"]

WORKFLOWS_PATH = os.environ["AWS_S3_BRONZE_LAYER_WORKFLOWS"]
INSTRUMENTS_PATH = os.environ["AWS_S3_BRONZE_LAYER_INSTRUMENTS"]
REAGENTS_PATH = os.environ["AWS_S3_BRONZE_LAYER_REAGENTS"]
QUEUE_PATH = os.environ["AWS_S3_BRONZE_LAYER_QUEUE"]

s3 = boto3.client("s3")

# ===============================
# Baseline parameters for data generation
# ===============================
START_DATE = datetime.now() - timedelta(days=30)
START_EXP_ID = 50001
N_EXPERIMENTS = 2000

INSTRUMENTS = ["PCR_1", "PCR_2", "Microscope_1"]
SCIENTISTS = ["SCI_001", "SCI_002", "SCI_003"]
EXPERIMENT_TYPES = ["PCR", "Microscopy"]
REAGENTS = ["R1", "R2", "R3", "R4"]

SCENARIOS = ["normal", "high_queue", "long_workflows", "no_reagents", "instrument_failures"]

# ===============================
# WWorkflow Logs
# ===============================

def generate_workflow_logs(scenario):
    rows = []
    exp_id_counter = START_EXP_ID

    STEP_TEMPLATES = {
        "PCR": ["Prep", "Amplification", "Analysis"],
        "Microscopy": ["Prep", "Imaging", "Analysis"]
    }

    for _ in range(N_EXPERIMENTS):

        exp_id = f"EXP_{exp_id_counter}"
        exp_id_counter += 1

        scientist = np.random.choice(SCIENTISTS)
        scientist_experience = np.random.choice(["Junior","Mid","Senior"])
        scientist_workload = np.random.randint(1, 7)

        exp_type = np.random.choice(EXPERIMENT_TYPES)
        priority = np.random.choice(["Low","Medium","High","Critical"])

        instrument = np.random.choice(INSTRUMENTS)
        instrument_type = instrument.split("_")[0]

        if scenario == "instrument_failures":
            instrument_status = np.random.choice(["OK","MAINTENANCE"], p=[0.8,0.2])
        else:
            instrument_status = np.random.choice(["OK","MAINTENANCE"], p=[0.95,0.05])

        queue_pressure = np.random.beta(2, 5)
        lab_occupancy = int(50 + queue_pressure * 50)

        start_time = START_DATE + timedelta(
            minutes=np.random.randint(0, 60 * 24 * 30)
        )

        steps = STEP_TEMPLATES[exp_type]

        for i, step in enumerate(steps, start=1):

            expected = np.random.uniform(20, 90)

            if scenario == "long_workflows":
                delay_multiplier = 2.5
            else:
                delay_multiplier = 1.0

            delay_factor = np.random.lognormal(
                mean=0.1 * delay_multiplier + 0.6 * queue_pressure,
                sigma=0.3
            )

            actual = expected * delay_factor
            delay = actual - expected

            incident_flag = int(
                delay > expected * 0.3 or instrument_status == "MAINTENANCE"
            )

            incident_type = (
                np.random.choice(["Instrument","Human","Reagent","Scheduling"])
                if incident_flag else None
            )

            end_time = start_time + timedelta(minutes=actual)

            rows.append({
                "experiment_id": exp_id,
                "experiment_type": exp_type,
                "step_name": step,
                "step_order": i,
                "expected_duration": expected,
                "actual_duration": actual,
                "delay": delay,
                "priority_level": priority,
                "instrument_id": instrument,
                "instrument_type": instrument_type,
                "instrument_status": instrument_status,
                "scientist_id": scientist,
                "scientist_experience_level": scientist_experience,
                "scientist_workload": scientist_workload,
                "incident_flag": incident_flag,
                "incident_type": incident_type,
                "queue_pressure": queue_pressure,
                "lab_occupancy_level": lab_occupancy,
                "timestamp": start_time,
                "day_of_week": start_time.strftime("%a"),
                "hour_of_day": start_time.hour,
                "step_sequence_violation": 0,
                "experiment_status": "Finished" if i == len(steps) else "Ongoing"
            })

            start_time = end_time

    return pd.DataFrame(rows)

# ===============================
# Queue Logs
# ===============================

def generate_queue_logs(scenario):

    rows = []

    for inst in INSTRUMENTS:

        for _ in range(2000):

            booking_time = START_DATE + timedelta(
                minutes=np.random.randint(0, 60 * 24 * 30)
            )

            if scenario == "high_queue":
                users_waiting = np.random.poisson(8)
            else:
                users_waiting = np.random.poisson(3)

            priority_level = np.random.choice(
                ["Low","Medium","High","Critical"]
            )

            predicted_time_to_free = users_waiting * np.random.normal(60,15)
            actual_delay = max(0, np.random.normal(predicted_time_to_free, 20))

            actual_start = booking_time + timedelta(minutes=actual_delay)

            if users_waiting <= 1:
                queue_load = "Low"
            elif users_waiting <= 4:
                queue_load = "Medium"
            else:
                queue_load = "High"

            rows.append({
                "timestamp": booking_time,
                "instrument_id": inst,
                "users_waiting": users_waiting,
                "booking_time": booking_time,
                "actual_start_time": actual_start,
                "waiting_time_min": actual_delay,
                "priority_level": priority_level,
                "predicted_time_to_free_min": predicted_time_to_free,
                "queue_load_level": queue_load
            })

    return pd.DataFrame(rows)

# ===============================
# Ragents Logs
# ===============================

def generate_reagent_logs(workflow_df, scenario):

    rows = []

    exp_ids = workflow_df["experiment_id"].unique()

    np.random.seed(1995)

    # experiment → reagents (1–3 randomly)
    exp_reagent_map = {}
    for exp_id in exp_ids:
        exp_reagent_map[exp_id] = list(
            np.random.choice(REAGENTS, size=np.random.randint(1, 4), replace=False)
        )

    # invert mapping
    reagent_to_experiments = {r: [] for r in REAGENTS}

    for exp_id, reagents in exp_reagent_map.items():
        for r in reagents:
            reagent_to_experiments[r].append(exp_id)

    if scenario == "no_reagents":
        base_consumption_lambda = 5
        restock_min, restock_max = 48, 96
    else:
        base_consumption_lambda = 2
        restock_min, restock_max = 12, 72

    for reagent in REAGENTS:

        stock = np.random.randint(80, 120)
        current_time = START_DATE
        exp_list = reagent_to_experiments[reagent]

        for _ in range(3000):

            consumption = np.random.poisson(base_consumption_lambda)
            stock -= consumption

            # assign experiment if available
            if exp_list and stock > 0:
                linked_exp = np.random.choice(exp_list)
            else:
                linked_exp = None

            if stock <= 0:
                stock = 0
                out = 1

                restock_delay = np.random.randint(restock_min, restock_max)

                stock = np.random.randint(60, 120)
                current_time += timedelta(hours=restock_delay)

            else:
                out = 0
                current_time += timedelta(hours=np.random.randint(1, 6))

            rows.append({
                "timestamp": current_time,
                "reagent_id": reagent,
                "stock_level": stock,
                "out_of_stock": out,
                "linked_experiment_id": linked_exp
            })

    return pd.DataFrame(rows)

# ===============================
# Telemetry Logs
# ===============================

def generate_instrument_telemetry(workflow_df, scenario):

    rows = []
    event_id = 0

    if scenario == "instrument_failures":
        error_probability = 0.20
    else:
        error_probability = 0.05

    base_probs = np.array([0.1, 0.35, 0.35, 0.15])  # warmup, start, stop, idle
    base_sum = base_probs.sum()

    # Scale non-error probabilities so total = 1
    scaled_probs = base_probs * (1 - error_probability) / base_sum

    probabilities = np.append(scaled_probs, error_probability)

    # Safety check
    assert np.isclose(probabilities.sum(), 1.0), "Probabilities must sum to 1"

    for _, row in workflow_df.iterrows():

        exp_id = row["experiment_id"]
        inst = row["instrument_id"]

        # 5–10 telemetry events per experiment
        n_events = np.random.randint(5, 11)

        start_time = row["timestamp"]

        for _ in range(n_events):

            event_type = np.random.choice(
                ["warmup", "start", "stop", "idle", "error"],
                p=probabilities
            )

            duration = np.random.exponential(20)
            temp = np.random.normal(22, 2)
            humidity = np.random.normal(45, 5)

            rows.append({
                "event_id": f"EVT_{event_id:08d}",
                "instrument_id": inst,
                "experiment_id": exp_id,
                "event_type": event_type,
                "event_timestamp": start_time,
                "duration_min": duration,
                "error_flag": int(event_type == "error"),
                "temperature_c": temp,
                "humidity_pct": humidity
            })

            event_id += 1
            start_time += timedelta(minutes=duration)

    return pd.DataFrame(rows)

# ===============================
# S3 Upload Function
# ===============================

def upload_parquet(df, folder, prefix):
    buffer = io.BytesIO()
    df.to_parquet(buffer, engine="pyarrow", index=False)
    buffer.seek(0)

    date_str = datetime.now().strftime("%Y%m%d")

    key = f"{BRONZE}/{folder}/{prefix}_{date_str}.parquet"

    s3.upload_fileobj(buffer, S3_BUCKET, key)

# ===============================
# Lambda Handler
# ===============================

def lambda_handler(event, context):

    scenario = np.random.choice(SCENARIOS)
    print(f"Selected scenario for this run: {scenario}")

    # 1️. Workflows
    workflow_df = generate_workflow_logs(scenario)

    # 2️. Queue logs
    queue_df = generate_queue_logs(scenario)

    # 3.Reagents
    reagent_df = generate_reagent_logs(workflow_df, scenario)

    # 4️. Telemetry
    telemetry_df = generate_instrument_telemetry(workflow_df, scenario)

    upload_parquet(workflow_df, WORKFLOWS_PATH, prefix="workflow_logs")
    upload_parquet(queue_df, QUEUE_PATH, prefix="queue_logs")
    upload_parquet(reagent_df, REAGENTS_PATH, prefix="reagent_logs")
    upload_parquet(telemetry_df, INSTRUMENTS_PATH, prefix="instrument_telemetry")

    return {"status": "datasets generated successfully"}
