import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.features.engineer import add_engineered_features, ENGINEERED_NUMERICAL, BINARY_FLAGS

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "customerID":["1234-ABCD","5678-EFGH"],
        "gender":["Male","Female"],"SeniorCitizen":[0,1],
        "Partner":["Yes","No"],"Dependents":["No","Yes"],
        "tenure":[12,0],"PhoneService":["Yes","No"],
        "MultipleLines":["No","No phone service"],
        "InternetService":["Fiber optic","DSL"],
        "OnlineSecurity":["No","Yes"],"OnlineBackup":["Yes","No"],
        "DeviceProtection":["No","Yes"],"TechSupport":["No","No"],
        "StreamingTV":["Yes","No"],"StreamingMovies":["No","No"],
        "Contract":["Month-to-month","Two year"],
        "PaperlessBilling":["Yes","No"],
        "PaymentMethod":["Electronic check","Bank transfer (automatic)"],
        "MonthlyCharges":[70.35,45.20],"TotalCharges":[843.0,None],"Churn":[1,0],
    })

def test_shape_increases(sample_df):
    result = add_engineered_features(sample_df)
    assert result.shape[1] > sample_df.shape[1]

def test_no_nan_total_charges(sample_df):
    result = add_engineered_features(sample_df)
    assert not result["TotalCharges"].isna().any()

def test_zero_tenure_no_div_error(sample_df):
    result = add_engineered_features(sample_df)
    assert not np.isnan(result.iloc[1]["charges_per_tenure"])

def test_binary_flags_are_binary(sample_df):
    result = add_engineered_features(sample_df)
    for col in BINARY_FLAGS:
        if col in result.columns:
            assert result[col].isin([0,1]).all(), f"{col} not binary"

def test_contract_risk_score(sample_df):
    result = add_engineered_features(sample_df)
    assert result.iloc[0]["contract_risk_score"] == 0
    assert result.iloc[1]["contract_risk_score"] == 2

def test_auto_pay(sample_df):
    result = add_engineered_features(sample_df)
    assert result.iloc[0]["auto_pay"] == 0
    assert result.iloc[1]["auto_pay"] == 1

def test_numerical_features_present(sample_df):
    result = add_engineered_features(sample_df)
    for col in ENGINEERED_NUMERICAL:
        assert col in result.columns, f"Missing: {col}"

def test_service_count_range(sample_df):
    result = add_engineered_features(sample_df)
    assert result["service_count"].between(0,9).all()
