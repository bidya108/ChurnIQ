# src/data/ingest.py
"""
Data ingestion module.
Downloads the Telco Customer Churn dataset from Kaggle or a fallback URL,
validates it, and saves it to data/raw/.
"""

import os
import io
import zipfile
import requests
import pandas as pd
from pathlib import Path
from loguru import logger
from typing import Optional

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# ── Fallback: direct GitHub mirror of IBM Telco dataset ──────────────────────
FALLBACK_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
    "/master/data/Telco-Customer-Churn.csv"
)


def download_dataset(force: bool = False) -> Path:
    """
    Download the Telco Churn dataset.
    Tries Kaggle API first; falls back to public URL.

    Args:
        force: Re-download even if file exists.

    Returns:
        Path to the saved CSV file.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / "telco_churn.csv"

    if dest.exists() and not force:
        logger.info(f"Dataset already exists at {dest}. Use force=True to re-download.")
        return dest

    # Try Kaggle API ──────────────────────────────────────────────────────────
    try:
        import kaggle
        logger.info("Attempting Kaggle API download...")
        kaggle.api.dataset_download_files(
            "blastchar/telco-customer-churn",
            path=str(RAW_DIR),
            unzip=True,
        )
        # Kaggle saves as WA_Fn-UseC_-Telco-Customer-Churn.csv
        kaggle_file = RAW_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        if kaggle_file.exists():
            kaggle_file.rename(dest)
            logger.success(f"Downloaded via Kaggle → {dest}")
            return dest
    except Exception as e:
        logger.warning(f"Kaggle download failed ({e}). Falling back to URL...")

    # Fallback: public URL ─────────────────────────────────────────────────────
    logger.info(f"Downloading from fallback URL: {FALLBACK_URL}")
    resp = requests.get(FALLBACK_URL, timeout=30)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    logger.success(f"Downloaded via URL → {dest}")
    return dest


def load_raw_data(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load raw CSV and apply minimal type fixes.

    Returns:
        DataFrame with correct dtypes.
    """
    if path is None:
        path = RAW_DIR / "telco_churn.csv"

    if not path.exists():
        logger.info("Raw data not found — downloading...")
        path = download_dataset()

    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows × {df.shape[1]} columns from {path}")

    # TotalCharges is sometimes loaded as object due to spaces
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Encode target: Yes → 1, No → 0
    if df["Churn"].dtype == object:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)

    return df


def validate_schema(df: pd.DataFrame) -> bool:
    """Basic schema validation — raise if key columns are missing."""
    required = {"customerID", "Churn", "tenure", "MonthlyCharges", "TotalCharges"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info("Schema validation passed.")
    return True


def save_processed(df: pd.DataFrame, name: str) -> Path:
    """Save a processed split to data/processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{name}.csv"
    df.to_csv(out, index=False)
    logger.info(f"Saved {name} → {out} ({len(df):,} rows)")
    return out


if __name__ == "__main__":
    df = load_raw_data()
    validate_schema(df)
    print(df.head())
    print(df["Churn"].value_counts(normalize=True).round(3))