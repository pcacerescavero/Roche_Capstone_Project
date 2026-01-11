import pandas as pd
import numpy as np
from config import *
import os

STEP_TEMPLATES = {
    "PCR": ["Prep", "Amplification", "Analysis"],
    "Microscopy": ["Prep", "Imaging", "Analysis"],
    "Spectroscopy": ["Calibration", "Measurement", "Processing"],
    "CellCulture": ["Seeding", "Incubation", "Harvest"]
}

rows = []
exp_id_counter = 0

N_EXPERIMENTS = 50000 # The script will generate approx 3X the default number of experiments

for _ in range(N_EXPERIMENTS):
    exp_id = f"EXP_{exp_id_counter:06d}"
    exp_id_counter += 1

    scientist = np.random.choice(SCIENTISTS)
    exp_type = np.random.choice(EXPERIMENT_TYPES)
    instrument = np.random.choice(INSTRUMENTS)

    queue_pressure = np.random.beta(2, 5)  # 0–1
    start_time = START_DATE + timedelta(minutes=np.random.randint(0, 60*24*180))

    steps = STEP_TEMPLATES[exp_type]
    sequence_violation = np.random.rand() < 0.05
    if sequence_violation:
        np.random.shuffle(steps)

    for i, step in enumerate(steps):
        expected = np.random.uniform(20, 90)
        delay_factor = np.random.lognormal(
            mean=0.1 + 0.8 * queue_pressure,
            sigma=0.3
        )
        actual = expected * delay_factor

        end_time = start_time + timedelta(minutes=actual)

        rows.append({
            "experiment_id": exp_id,
            "scientist_id": scientist,
            "experiment_type": exp_type,
            "step_id": i + 1,
            "step_name": step,
            "expected_duration_min": expected,
            "actual_duration_min": actual,
            "delay_ratio": actual / expected,
            "step_start_time": start_time,
            "step_end_time": end_time,
            "instrument_id": instrument,
            "queue_pressure": queue_pressure,
            "step_sequence_violation": int(sequence_violation)
        })

        start_time = end_time

# Create directory if it doesn't exist
os.makedirs(f"{os.getcwd()}/03-Data/Raw", exist_ok=True)

# Saving to CSV
df = pd.DataFrame(rows)
df.to_parquet(f"{os.getcwd()}/03-Data/Raw/workflow_logs.parquet", engine = "pyarrow", index=False)