# src/features/engineer.py
"""
Feature engineering module.
Creates meaningful derived features from raw Telco data
before the sklearn preprocessing pipeline runs.
"""

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.base import BaseEstimator, TransformerMixin


# ── Derived feature functions ─────────────────────────────────────────────────

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add domain-driven features to the raw dataframe.

    Features added:
      - charges_per_tenure     : monthly spend rate over lifetime
      - has_multiple_services  : count of add-on services
      - is_high_value          : flag for top-25% monthly charges
      - is_new_customer        : tenure < 6 months
      - contract_risk_score    : ordinal encoding of contract stability
      - support_engagement     : has tech support or online security
      - total_charges_missing  : indicator for imputed TotalCharges
      - monthly_to_total_ratio : spending acceleration/deceleration signal
    """
    df = df.copy()

    # Spending rate
    df["charges_per_tenure"] = np.where(
        df["tenure"] > 0,
        df["MonthlyCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )

    # Service depth (number of active add-ons)
    addon_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["service_count"] = df[addon_cols].apply(
        lambda row: (row == "Yes").sum(), axis=1
    )

    # Value tier
    df["is_high_value"] = (
        df["MonthlyCharges"] >= df["MonthlyCharges"].quantile(0.75)
    ).astype(int)

    # Lifecycle stage
    df["is_new_customer"] = (df["tenure"] < 6).astype(int)
    df["is_long_term"] = (df["tenure"] >= 24).astype(int)

    # Contract stability (month-to-month = highest risk)
    contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    df["contract_risk_score"] = df["Contract"].map(contract_map).fillna(0)

    # Support engagement
    df["support_engagement"] = (
        (df.get("TechSupport", "No") == "Yes") |
        (df.get("OnlineSecurity", "No") == "Yes")
    ).astype(int)

    # Missing TotalCharges indicator
    df["total_charges_missing"] = df["TotalCharges"].isna().astype(int)
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["tenure"] * df["MonthlyCharges"]
    )

    # Monthly-to-total ratio (spending trend signal)
    df["monthly_to_total_ratio"] = np.where(
        df["TotalCharges"] > 0,
        df["MonthlyCharges"] / (df["TotalCharges"] + 1e-6),
        1.0,
    )

    # Tenure buckets (cohort feature)
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 6, 12, 24, 48, 72],
        labels=["0-6m", "6-12m", "1-2y", "2-4y", "4y+"],
        right=True,
    ).astype(str)

    # Paperless + electronic payment combo (digital-native customer)
    if "PaperlessBilling" in df.columns and "PaymentMethod" in df.columns:
        df["digital_native"] = (
            (df["PaperlessBilling"] == "Yes") &
            (df["PaymentMethod"] == "Electronic check")
        ).astype(int)

    logger.info(
        f"Feature engineering complete. Shape: {df.shape}. "
        f"New cols: charges_per_tenure, service_count, contract_risk_score, ..."
    )
    return df


# ── sklearn-compatible custom transformer ─────────────────────────────────────

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Drop-in sklearn transformer wrapping add_engineered_features().
    Safe to use inside a Pipeline or ColumnTransformer.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_engineered_features(X)


# ── Utility: get updated column lists after engineering ───────────────────────

ENGINEERED_NUMERICAL = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "charges_per_tenure",
    "service_count",
    "contract_risk_score",
    "monthly_to_total_ratio",
]

ENGINEERED_CATEGORICAL = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_bucket",
]

BINARY_FLAGS = [
    "is_high_value",
    "is_new_customer",
    "is_long_term",
    "support_engagement",
    "total_charges_missing",
    "digital_native",
]


if __name__ == "__main__":
    # Quick smoke test
    import sys
    sys.path.insert(0, ".")
    from src.data.ingest import load_raw_data

    df = load_raw_data()
    df_eng = add_engineered_features(df)
    print(df_eng[["charges_per_tenure", "service_count", "contract_risk_score"]].describe())