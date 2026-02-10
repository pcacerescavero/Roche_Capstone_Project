# detect_drift.py
import numpy as np
import pandas as pd
from typing import Dict, List

# --------------------------------------------------
# PSI computation
# --------------------------------------------------
def calculate_psi(
    expected: pd.Series,
    actual: pd.Series,
    buckets: int = 10
) -> float:
    """
    Calculate Population Stability Index (PSI)
    """

    def scale_range(series, bins):
        return np.histogram(series, bins=bins)[1]

    # Drop missing values
    expected = expected.dropna()
    actual = actual.dropna()

    if expected.empty or actual.empty:
        return 0.0

    breakpoints = scale_range(expected, buckets)

    expected_percents = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    psi = 0.0
    for e, a in zip(expected_percents, actual_percents):
        if e == 0 or a == 0:
            continue
        psi += (a - e) * np.log(a / e)

    return round(float(psi), 4)

# --------------------------------------------------
# Main drift detection
# --------------------------------------------------
def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    psi_threshold: float = 0.25
) -> Dict:
    """
    Detects data drift using PSI and returns a structured drift report.
    """

    numeric_cols = [
        col for col in reference_df.columns
        if col in current_df.columns
        and pd.api.types.is_numeric_dtype(reference_df[col])
    ]

    psi_scores = {}
    drifted_features = []

    for col in numeric_cols:
        psi_value = calculate_psi(
            reference_df[col],
            current_df[col]
        )
        psi_scores[col] = psi_value

        if psi_value >= psi_threshold:
            drifted_features.append(col)

    mean_psi = round(np.mean(list(psi_scores.values())), 4) if psi_scores else 0.0

    drift_detected = (
        len(drifted_features) >= 3
        or mean_psi >= 0.15
    )

    # --------------------------------------------------
    # Interpretability layer
    # --------------------------------------------------
    likely_drivers = []
    for feature in drifted_features:
        if any(k in feature for k in ["error", "temperature", "humidity"]):
            likely_drivers.append("Instrument instability")
        elif any(k in feature for k in ["queue", "waiting"]):
            likely_drivers.append("Queue congestion")
        elif any(k in feature for k in ["reagent", "stock"]):
            likely_drivers.append("Reagent availability issues")
        elif any(k in feature for k in ["scientist", "workload"]):
            likely_drivers.append("Human workload imbalance")
        elif any(k in feature for k in ["duration", "delay", "overrun"]):
            likely_drivers.append("Workflow execution delays")

    likely_drivers = sorted(set(likely_drivers))

    # --------------------------------------------------
    # Build drift report
    # --------------------------------------------------
    drift_report = {
        "drift_detected": drift_detected,
        "summary": (
            "Significant distribution shift detected in operational features."
            if drift_detected
            else "No significant data drift detected."
        ),
        "metrics": {
            "mean_psi": mean_psi,
            "n_features_checked": len(numeric_cols),
            "n_features_drifted": len(drifted_features),
        },
        "drifted_features": drifted_features,
        "psi_scores": psi_scores,
        "likely_root_causes": likely_drivers,
        "recommendation": (
            "Model retraining is recommended due to observed data drift."
            if drift_detected
            else "No retraining required at this time."
        )
    }

    return drift_report