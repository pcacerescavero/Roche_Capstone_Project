import pandas as pd
import numpy as np
from config import *
import os

# Current working directory
cwd = os.getcwd()

# Load workflow logs to get real experiment IDs
workflow_df = pd.read_parquet(f"{cwd}/03-Data/Raw/workflow_logs.parquet")

# Get unique experiment IDs
exp_ids = workflow_df['experiment_id'].unique()

# Create mapping: experiment_id → reagents used (1–3 reagents randomly)
np.random.seed(1995)
exp_reagent_map = {}
for exp_id in exp_ids:
    exp_reagent_map[exp_id] = list(np.random.choice(REAGENTS, size=np.random.randint(1, 4), replace=False))

# Invert mapping: reagent → list of experiments using it
reagent_to_experiments = {r: [] for r in REAGENTS}
for exp_id, reagents in exp_reagent_map.items():
    for r in reagents:
        reagent_to_experiments[r].append(exp_id)

# Generate reagent logs
rows = []

for reagent in REAGENTS:
    stock = np.random.randint(80, 120)
    current_time = START_DATE
    exp_list = reagent_to_experiments[reagent]

    for _ in range(3000):
        consumption = np.random.poisson(2)
        stock -= consumption

        # Assign a linked experiment randomly from experiments using this reagent
        if exp_list and stock > 0:
            linked_exp = np.random.choice(exp_list)
        else:
            linked_exp = None

        if stock <= 0:
            stock = 0
            out = 1
            restock_delay = np.random.randint(12, 72)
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

# Create directory if it doesn't exist
os.makedirs(f"{os.getcwd()}/03-Data/Raw", exist_ok=True)

# Saving to CSV
df = pd.DataFrame(rows)
df.to_parquet(f"{os.getcwd()}/3. Data Generation/Data/reagent_logs.parquet", engine = "pyarrow", index=False)