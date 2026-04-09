# src/monitoring/drift.py
"""
Data drift & model monitoring module using Evidently.
Detects feature distribution shift between reference (train) and production data.
Triggers retraining alerts when drift exceeds threshold.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
from typing import Optional, Dict

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
from evidently.metrics import (
    DatasetDriftMetric,
    DatasetMissingValuesMetric,
    ColumnDriftMetric,
)

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DRIFT_THRESHOLD = 0.1   # PSI / Jensen-Shannon threshold


def check_drift(
    reference_df: pd.DataFrame,
    production_df: pd.DataFrame,
    target_col: Optional[str] = "Churn",
    output_html: str = "reports/drift_report.html",
    threshold: float = DRIFT_THRESHOLD,
) -> Dict:
    """
    Run Evidently drift analysis comparing reference vs production data.

    Args:
        reference_df:  Training data (ground truth distribution).
        production_df: New/incoming data to monitor.
        target_col:    Target column name (excluded from feature drift).
        output_html:   Path for the generated HTML report.
        threshold:     Drift detection threshold (share of drifted features).

    Returns:
        dict with {drifted: bool, n_drifted_features: int, drift_share: float, report_path: str}
    """
    # Drop target if present (we monitor features, not labels)
    feature_cols = [c for c in reference_df.columns if c != target_col]
    ref = reference_df[feature_cols]
    prod = production_df[feature_cols]

    report = Report(metrics=[
        DataDriftPreset(),
        DatasetMissingValuesMetric(),
    ])
    report.run(reference_data=ref, current_data=prod)
    report.save_html(output_html)

    result = report.as_dict()
    drift_metrics = result["metrics"][0]["result"]

    n_drifted = drift_metrics.get("number_of_drifted_columns", 0)
    n_total = drift_metrics.get("number_of_columns", len(feature_cols))
    drift_share = n_drifted / max(n_total, 1)
    drifted = drift_share >= threshold

    summary = {
        "drifted": drifted,
        "n_drifted_features": n_drifted,
        "n_total_features": n_total,
        "drift_share": round(drift_share, 4),
        "threshold": threshold,
        "report_path": output_html,
    }

    if drifted:
        logger.warning(
            f"DATA DRIFT DETECTED: {n_drifted}/{n_total} features drifted "
            f"(share={drift_share:.2%}). Retraining recommended."
        )
    else:
        logger.info(
            f"No significant drift: {n_drifted}/{n_total} features drifted "
            f"(share={drift_share:.2%})."
        )

    return summary


def check_prediction_drift(
    reference_probs: np.ndarray,
    production_probs: np.ndarray,
) -> Dict:
    """
    Check if prediction distribution has shifted significantly.
    Uses KS test on churn probability scores.
    """
    from scipy.stats import ks_2samp

    stat, pval = ks_2samp(reference_probs, production_probs)
    drifted = pval < 0.05

    if drifted:
        logger.warning(
            f"PREDICTION DRIFT: KS stat={stat:.4f}, p={pval:.4f}. "
            "Prediction distribution has changed."
        )
    else:
        logger.info(f"Prediction distribution stable: KS={stat:.4f}, p={pval:.4f}")

    return {
        "drifted": drifted,
        "ks_statistic": round(float(stat), 4),
        "p_value": round(float(pval), 4),
        "reference_mean_prob": round(float(reference_probs.mean()), 4),
        "production_mean_prob": round(float(production_probs.mean()), 4),
    }


def simulate_production_drift(
    reference_df: pd.DataFrame,
    n_samples: int = 500,
    drift_intensity: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic production dataset with injected drift.
    Useful for testing the monitoring pipeline.
    """
    rng = np.random.default_rng(seed)
    df = reference_df.sample(n=n_samples, replace=True, random_state=seed).copy()

    # Inject drift: shift MonthlyCharges and tenure distributions
    df["MonthlyCharges"] = df["MonthlyCharges"] * (1 + drift_intensity * rng.normal(size=len(df)))
    df["tenure"] = np.clip(df["tenure"] - int(5 * drift_intensity), 0, None).astype(int)

    logger.info(f"Simulated production data with drift_intensity={drift_intensity}")
    return df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data.ingest import load_raw_data
    from src.features.engineer import add_engineered_features

    df = load_raw_data()
    df_eng = add_engineered_features(df)

    ref = df_eng.iloc[:4000]
    prod = simulate_production_drift(df_eng.iloc[:4000], drift_intensity=0.5)

    result = check_drift(ref, prod)
    print(result)