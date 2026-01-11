import pandas as pd
import numpy as np
from config import *
import os

rows = []

for inst in INSTRUMENTS:
    for _ in range(8000):
        booking_time = START_DATE + timedelta(minutes=np.random.randint(0, 60*24*180))
        queue = np.random.poisson(3)

        delay = max(0, np.random.normal(queue * 10, 15))
        actual_start = booking_time + timedelta(minutes=delay)

        rows.append({
            "timestamp": booking_time,
            "instrument_id": inst,
            "users_waiting": queue,
            "booking_time": booking_time,
            "actual_start_time": actual_start,
            "waiting_time_min": delay
        })

# Create directory if it doesn't exist
os.makedirs(f"{os.getcwd()}/03-Data/Raw", exist_ok=True)

# Saving to CSV
df = pd.DataFrame(rows)
df.to_parquet(f"{os.getcwd()}/03-Data/Raw/queue_logs.parquet", engine = "pyarrow", index=False)