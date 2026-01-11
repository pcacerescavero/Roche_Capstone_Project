import numpy as np
from datetime import datetime, timedelta

# Random seed for reproducibility, using my birth year as the seed
RANDOM_SEED = 1995
np.random.seed(RANDOM_SEED)

N_EXPERIMENTS = 75000 # Default value, please adjust as needed
EXPERIMENT_TYPES = ["PCR", "Microscopy", "Spectroscopy", "CellCulture"]

# Generating unique IDs for scientists, instruments, and reagents
SCIENTISTS = [f"SCI_{i:03d}" for i in range(50)]
INSTRUMENTS = [f"INST_{i:02d}" for i in range(15)]
REAGENTS = [f"REAG_{i:02d}" for i in range(10)]

# Date range for experiments
START_DATE = datetime(2025, 1, 1)