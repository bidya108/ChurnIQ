
import numpy as np, pandas as pd
from loguru import logger
from sklearn.base import BaseEstimator, TransformerMixin

def add_engineered_features(df):
    df = df.copy()

    # Core spending features
    df["charges_per_tenure"] = np.where(df["tenure"]>0, df["MonthlyCharges"]/df["tenure"], df["MonthlyCharges"])
    df["total_charges_missing"] = df["TotalCharges"].isna().astype(int)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"]*df["MonthlyCharges"])
    df["monthly_to_total_ratio"] = np.where(df["TotalCharges"]>0, df["MonthlyCharges"]/(df["TotalCharges"]+1e-6), 1.0)
    df["avg_monthly_spend"] = np.where(df["tenure"]>0, df["TotalCharges"]/df["tenure"], df["MonthlyCharges"])
    df["spend_acceleration"] = df["MonthlyCharges"] - df["avg_monthly_spend"]  # positive = increasing spend

    # Service features
    addon_cols = ["PhoneService","MultipleLines","InternetService","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
    df["service_count"] = df[addon_cols].apply(lambda r: (r=="Yes").sum(), axis=1)
    df["has_streaming"] = (((df.get("StreamingTV","No")=="Yes")|(df.get("StreamingMovies","No")=="Yes"))).astype(int)
    df["has_security"] = (((df.get("OnlineSecurity","No")=="Yes")|(df.get("DeviceProtection","No")=="Yes"))).astype(int)
    df["has_support"] = (((df.get("TechSupport","No")=="Yes")|(df.get("OnlineBackup","No")=="Yes"))).astype(int)
    df["service_density"] = df["service_count"] / (df["MonthlyCharges"] + 1)  # value per dollar

    # Customer value tiers
    df["is_high_value"] = (df["MonthlyCharges"] >= df["MonthlyCharges"].quantile(0.75)).astype(int)
    df["is_low_value"] = (df["MonthlyCharges"] <= df["MonthlyCharges"].quantile(0.25)).astype(int)
    df["charge_zscore"] = (df["MonthlyCharges"] - df["MonthlyCharges"].mean()) / (df["MonthlyCharges"].std() + 1e-6)

    # Lifecycle features
    df["is_new_customer"] = (df["tenure"] < 6).astype(int)
    df["is_long_term"] = (df["tenure"] >= 24).astype(int)
    df["is_very_long_term"] = (df["tenure"] >= 48).astype(int)
    df["tenure_squared"] = df["tenure"] ** 2  # non-linear tenure effect
    df["tenure_log"] = np.log1p(df["tenure"])

    # Contract & billing risk
    df["contract_risk_score"] = df["Contract"].map({"Month-to-month":0,"One year":1,"Two year":2}).fillna(0)
    df["is_month_to_month"] = (df["Contract"]=="Month-to-month").astype(int)
    df["support_engagement"] = (((df.get("TechSupport","No")=="Yes")|(df.get("OnlineSecurity","No")=="Yes"))).astype(int)

    # Digital / payment behavior
    if "PaperlessBilling" in df.columns and "PaymentMethod" in df.columns:
        df["digital_native"] = ((df["PaperlessBilling"]=="Yes")&(df["PaymentMethod"]=="Electronic check")).astype(int)
        df["auto_pay"] = df["PaymentMethod"].isin(["Bank transfer (automatic)","Credit card (automatic)"]).astype(int)
        df["manual_pay"] = df["PaymentMethod"].isin(["Electronic check","Mailed check"]).astype(int)

    # High risk combinations
    df["high_risk_combo"] = (
        (df["is_month_to_month"]==1) &
        (df["tenure"] < 12) &
        (df["support_engagement"]==0)
    ).astype(int)

    df["value_at_risk"] = df["MonthlyCharges"] * df["is_month_to_month"] * (1 - df["contract_risk_score"]/2)

    # Tenure bucket cohort
    df["tenure_bucket"] = pd.cut(df["tenure"],bins=[0,3,6,12,24,48,72],labels=["0-3m","3-6m","6-12m","1-2y","2-4y","4y+"],right=True).astype(str)

    logger.info(f"Features engineered. Shape: {df.shape}")
    return df

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return add_engineered_features(X)

ENGINEERED_NUMERICAL = [
    "tenure","MonthlyCharges","TotalCharges","charges_per_tenure",
    "service_count","contract_risk_score","monthly_to_total_ratio",
    "avg_monthly_spend","spend_acceleration","service_density",
    "charge_zscore","tenure_squared","tenure_log","value_at_risk",
]
ENGINEERED_CATEGORICAL = [
    "gender","Partner","Dependents","PhoneService","MultipleLines",
    "InternetService","OnlineSecurity","OnlineBackup","DeviceProtection",
    "TechSupport","StreamingTV","StreamingMovies","Contract",
    "PaperlessBilling","PaymentMethod","tenure_bucket",
]
BINARY_FLAGS = [
    "is_high_value","is_low_value","is_new_customer","is_long_term",
    "is_very_long_term","support_engagement","total_charges_missing",
    "digital_native","auto_pay","manual_pay","has_streaming",
    "has_security","has_support","high_risk_combo","is_month_to_month",
]
