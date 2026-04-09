
import pandas as pd, numpy as np
from pathlib import Path
from loguru import logger

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def check_drift(reference_df, production_df, target_col=None, output_html="reports/drift_report.html", threshold=0.1):
    try:
        from evidently import Report
        from evidently.metric_preset import DataDriftPreset
        cols = [c for c in reference_df.columns if c != target_col]
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_df[cols], current_data=production_df[cols])
        report.save_html(output_html)
        r = report.as_dict()["metrics"][0]["result"]
        n_d = r.get("number_of_drifted_columns",0); n_t = r.get("number_of_columns",len(cols))
        share = n_d/max(n_t,1)
        if share >= threshold: logger.warning(f"DRIFT: {n_d}/{n_t} features")
        else: logger.info(f"No drift: {n_d}/{n_t} features")
        return {"drifted": share>=threshold, "drift_share": round(share,4), "report": output_html}
    except Exception as e:
        logger.warning(f"Drift check failed: {e}"); return {"drifted":False,"error":str(e)}

def simulate_production_drift(df, n_samples=500, drift_intensity=0.3, seed=42):
    rng = np.random.default_rng(seed); out = df.sample(n=n_samples,replace=True,random_state=seed).copy()
    out["MonthlyCharges"] *= (1 + drift_intensity*rng.normal(size=len(out)))
    out["tenure"] = np.clip(out["tenure"]-int(5*drift_intensity),0,None).astype(int)
    return out
