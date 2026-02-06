import pandas as pd
import numpy as np
from datetime import timedelta
from config import *
import os

PRIORITY_LEVELS = ["Low", "Medium", "High", "Critical"]

rows = []

AVG_JOB_DURATION_MIN = 60  # average experiment slot
STD_JOB_DURATION_MIN = 15

for inst in INSTRUMENTS:
    for _ in range(8000):
        booking_time = START_DATE + timedelta(
            minutes=np.random.randint(0, 60 * 24 * 180)
        )

        users_waiting = np.random.poisson(3)

        # Priority of next job in line
        priority_level = np.random.choice(
            PRIORITY_LEVELS,
            p=[0.45, 0.30, 0.15, 0.10]
        )

        # Predicted time to instrument availability
        predicted_time_to_free = max(
            0,
            users_waiting * np.random.normal(
                AVG_JOB_DURATION_MIN,
                STD_JOB_DURATION_MIN
            )
        )

        # Actual delay experienced (noisy version of prediction)
        actual_delay = max(
            0,
            np.random.normal(predicted_time_to_free, 20)
        )

        actual_start = booking_time + timedelta(minutes=actual_delay)

        # Human-friendly queue load
        if users_waiting <= 1:
            queue_load = "Low"
        elif users_waiting <= 4:
            queue_load = "Medium"
        else:
            queue_load = "High"

        rows.append({
            "timestamp": booking_time,
            "instrument_id": inst,

            # Core queue metrics
            "users_waiting": users_waiting,
            "booking_time": booking_time,
            "actual_start_time": actual_start,
            "waiting_time_min": actual_delay,

            # decision-support context
            "priority_level": priority_level,
            "predicted_time_to_free_min": predicted_time_to_free,
            "queue_load_level": queue_load
        })

# Output
os.makedirs(f"{os.getcwd()}/03-Data/Raw", exist_ok=True)

df = pd.DataFrame(rows)
df.to_parquet(
    f"{os.getcwd()}/03-Data/Raw/queue_logs.parquet",
    engine="pyarrow",
    index=False
)

print("Queue logs generated successfully.")