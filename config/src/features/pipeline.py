# src/features/pipeline.py
"""
Builds the full sklearn preprocessing pipeline:
  - SimpleImputer for numerics & categoricals
  - StandardScaler for numerics
  - OneHotEncoder for categoricals
  - ColumnTransformer combining both
  - SMOTE oversampling (applied after fit, outside Pipeline to avoid leakage)
"""

import numpy as np
import pandas as pd
from loguru import logger

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from src.features.engineer import (
    add_engineered_features,
    ENGINEERED_NUMERICAL,
    ENGINEERED_CATEGORICAL,
    BINARY_FLAGS,
)


def build_preprocessor(
    numerical_cols: list = None,
    categorical_cols: list = None,
    binary_cols: list = None,
) -> ColumnTransformer:
    """
    Returns a fitted-ready ColumnTransformer.

    Numerical  → impute median → StandardScaler
    Categorical → impute most_frequent → OneHotEncoder (drop first)
    Binary flags → pass through as-is
    """
    if numerical_cols is None:
        numerical_cols = ENGINEERED_NUMERICAL
    if categorical_cols is None:
        categorical_cols = ENGINEERED_CATEGORICAL
    if binary_cols is None:
        binary_cols = BINARY_FLAGS

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numerical_cols),
            ("cat", cat_pipe, categorical_cols),
            ("bin", "passthrough", binary_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def build_full_pipeline(estimator, use_smote: bool = True) -> Pipeline:
    """
    Assembles the complete ML pipeline:
      FeatureEngineering (manual step) → Preprocessor → [SMOTE] → Estimator

    Note: SMOTE is included via imblearn Pipeline so it only runs on train folds
    during cross-validation — critical to avoid data leakage.

    Args:
        estimator: Any sklearn-compatible classifier.
        use_smote:  Whether to include SMOTE oversampling.

    Returns:
        imblearn Pipeline (cross-val safe).
    """
    preprocessor = build_preprocessor()

    steps = [("preprocessor", preprocessor)]

    if use_smote:
        steps.append(("smote", SMOTE(k_neighbors=5, random_state=42)))

    steps.append(("model", estimator))

    pipe = ImbPipeline(steps=steps)
    logger.info(f"Pipeline built: {[s[0] for s in steps]}")
    return pipe


def split_data(
    df: pd.DataFrame,
    target: str = "Churn",
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
):
    """
    Stratified train / validation / test split.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    df = add_engineered_features(df)

    # Drop ID column
    drop_cols = [c for c in ["customerID"] if c in df.columns]
    X = df.drop(columns=drop_cols + [target])
    y = df[target]

    # First cut: train+val vs test
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # Second cut: train vs val
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_ratio, stratify=y_tv, random_state=seed
    )

    logger.info(
        f"Split sizes → train: {len(X_train):,} | val: {len(X_val):,} | test: {len(X_test):,}"
    )
    logger.info(
        f"Churn rate  → train: {y_train.mean():.3f} | val: {y_val.mean():.3f} | test: {y_test.mean():.3f}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    """Extract feature names after fitting a ColumnTransformer."""
    return list(preprocessor.get_feature_names_out())


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data.ingest import load_raw_data
    from sklearn.linear_model import LogisticRegression

    df = load_raw_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    pipe = build_full_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)
    print("Pipeline fit OK. Score:", pipe.score(X_val, y_val))