
import requests, pandas as pd
from pathlib import Path
from loguru import logger
from typing import Optional

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FALLBACK_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

def download_dataset(force=False):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / "telco_churn.csv"
    if dest.exists() and not force:
        logger.info(f"Dataset exists at {dest}")
        return dest
    try:
        import kaggle
        kaggle.api.dataset_download_files("blastchar/telco-customer-churn", path=str(RAW_DIR), unzip=True)
        kaggle_file = RAW_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        if kaggle_file.exists():
            kaggle_file.rename(dest)
            return dest
    except Exception as e:
        logger.warning(f"Kaggle failed: {e}")
    resp = requests.get(FALLBACK_URL, timeout=30)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    logger.success(f"Downloaded -> {dest}")
    return dest

def load_raw_data(path=None):
    if path is None:
        path = RAW_DIR / "telco_churn.csv"
    if not path.exists():
        path = download_dataset()
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows x {df.shape[1]} cols")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if df["Churn"].dtype == object:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df

def validate_schema(df):
    required = {"customerID","Churn","tenure","MonthlyCharges","TotalCharges"}
    missing = required - set(df.columns)
    if missing: raise ValueError(f"Missing: {missing}")
    logger.info("Schema OK")
    return True

def save_processed(df, name):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{name}.csv"
    df.to_csv(out, index=False)
    return out
