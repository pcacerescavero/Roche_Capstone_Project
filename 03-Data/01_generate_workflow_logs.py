import pandas as pd
import numpy as np
from datetime import timedelta
from config import *
import os

STEP_TEMPLATES = {
    "PCR": ["Prep", "Amplification", "Analysis"],
    "Microscopy": ["Prep", "Imaging", "Analysis"],
    "Spectroscopy": ["Calibration", "Measurement", "Processing"],
    "CellCulture": ["Seeding", "Incubation", "Harvest"]
}

PRIORITY_LEVELS = ["Low", "Medium", "High", "Critical"]
SCIENTIST_EXPERIENCE = ["Junior", "Mid", "Senior"]
INCIDENT_TYPES = ["Instrument", "Human", "Reagent", "Scheduling"]

rows = []
exp_id_counter = 0

N_EXPERIMENTS = 50_000

for _ in range(N_EXPERIMENTS):
    exp_id = f"EXP_{exp_id_counter:06d}"
    exp_id_counter += 1

    scientist = np.random.choice(SCIENTISTS)
    scientist_experience = np.random.choice(
        SCIENTIST_EXPERIENCE, p=[0.3, 0.4, 0.3]
    )
    scientist_workload = np.random.randint(1, 7)

    exp_type = np.random.choice(EXPERIMENT_TYPES)
    priority = np.random.choice(
        PRIORITY_LEVELS, p=[0.4, 0.3, 0.2, 0.1]
    )

    instrument = np.random.choice(INSTRUMENTS)
    instrument_type = instrument.split("_")[0]
    instrument_status = np.random.choice(
        ["OK", "MAINTENANCE"], p=[0.95, 0.05]
    )

    queue_pressure = np.random.beta(2, 5)
    lab_occupancy = int(50 + queue_pressure * 50)

    start_time = START_DATE + timedelta(
        minutes=np.random.randint(0, 60 * 24 * 180)
    )

    steps = STEP_TEMPLATES[exp_type]
    sequence_violation = np.random.rand() < 0.05
    if sequence_violation:
        np.random.shuffle(steps)

    for i, step in enumerate(steps, start=1):
        expected = np.random.uniform(20, 90)

        delay_factor = np.random.lognormal(
            mean=0.1
            + 0.6 * queue_pressure
            + 0.3 * (scientist_workload / 6),
            sigma=0.3
        )

        actual = expected * delay_factor
        delay = actual - expected

        incident_flag = int(
            delay > expected * 0.3 or instrument_status == "MAINTENANCE"
        )

        incident_type = (
            np.random.choice(INCIDENT_TYPES)
            if incident_flag else None
        )

        end_time = start_time + timedelta(minutes=actual)

        N_STEPS_PER_TYPE = {
            k: len(v) for k, v in STEP_TEMPLATES.items()
        }

        experiment_status = ("Finished" if i == N_STEPS_PER_TYPE[exp_type] else "Ongoing")

        rows.append({
            # Existing core fields
            "experiment_id": exp_id,
            "experiment_type": exp_type,
            "step_name": step,
            "step_order": i,
            "expected_duration": expected,
            "actual_duration": actual,
            "delay": delay,

            # New operational context
            "priority_level": priority,
            "instrument_id": instrument,
            "instrument_type": instrument_type,
            "instrument_status": instrument_status,
            "scientist_id": scientist,
            "scientist_experience_level": scientist_experience,
            "scientist_workload": scientist_workload,

            # Risk & incident
            "incident_flag": incident_flag,
            "incident_type": incident_type,

            # Temporal & environmental
            "queue_pressure": queue_pressure,
            "lab_occupancy_level": lab_occupancy,
            "timestamp": start_time,
            "day_of_week": start_time.strftime("%a"),
            "hour_of_day": start_time.hour,
            "step_sequence_violation": int(sequence_violation),

            # Experiment Status
            "experiment_status": experiment_status
        })

        start_time = end_time

# Output
os.makedirs(f"{os.getcwd()}/03-Data/Raw", exist_ok=True)

df = pd.DataFrame(rows)
df.to_parquet(
    f"{os.getcwd()}/03-Data/Raw/workflow_logs.parquet",
    engine="pyarrow",
    index=False
)