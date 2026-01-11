import pandas as pd
import numpy as np
from datetime import timedelta
from config import *
import os

# Current working directory
cwd = os.getcwd()

# Load workflow logs to get real experiment IDs
workflow_df = pd.read_parquet(f"{cwd}/03-Data/Raw/workflow_logs.parquet")

rows = []
event_id = 0

for _, row in workflow_df.iterrows():
    exp_id = row['experiment_id']
    inst = row['instrument_id']
    
    # For simplicity, generate 5-10 telemetry events per experiment
    n_events = np.random.randint(5, 11)
    start_time = row['step_start_time']  # start at first step
    
    for _ in range(n_events):
        event_type = np.random.choice(
            ["warmup", "start", "stop", "idle", "error"],
            p=[0.1, 0.35, 0.35, 0.15, 0.05]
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

# Create directory if it doesn't exist
os.makedirs(f"{os.getcwd()}/03-Data/Raw", exist_ok=True)

# Save as parquet
df = pd.DataFrame(rows)
df.to_parquet(f"{cwd}/03-Data/Raw/instrument_telemetry.parquet", engine="pyarrow", index=False)