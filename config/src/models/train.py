# src/models/train.py
"""
Model training module.
Defines all 5 candidate models and Optuna hyperparameter search spaces.
Trains with stratified k-fold CV and logs everything to MLflow.
"""

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import optuna
import joblib
from pathlib import Path
from loguru import logger
from typing import Dict, Any, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb

from src.features.pipeline import build_full_pipeline

MODELS_DIR = Path("models/saved")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
CV_FOLDS = 5

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── Model catalogue ───────────────────────────────────────────────────────────

def get_baseline_models() -> Dict[str, Any]:
    """Returns dict of name → unfitted estimator for all candidates."""
    return {
        "logistic_regression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=SEED, class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=SEED,
            n_jobs=-1, class_weight="balanced"
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=SEED, n_jobs=-1,
        ),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            num_leaves=31, subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1, verbose=-1,
        ),
    }


# ── Optuna search spaces ──────────────────────────────────────────────────────

def _suggest_lr(trial: optuna.Trial) -> LogisticRegression:
    return LogisticRegression(
        C=trial.suggest_float("C", 1e-3, 10.0, log=True),
        solver=trial.suggest_categorical("solver", ["lbfgs", "saga"]),
        max_iter=1000,
        random_state=SEED,
        class_weight="balanced",
    )


def _suggest_rf(trial: optuna.Trial) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
        max_depth=trial.suggest_int("max_depth", 3, 12),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        random_state=SEED, n_jobs=-1, class_weight="balanced",
    )


def _suggest_xgb(trial: optuna.Trial) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
        learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 10),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 1.0, log=True),
        use_label_encoder=False, eval_metric="logloss",
        random_state=SEED, n_jobs=-1,
    )


def _suggest_lgb(trial: optuna.Trial) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
        learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 10),
        num_leaves=trial.suggest_int("num_leaves", 20, 200),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 1.0, log=True),
        random_state=SEED, n_jobs=-1, verbose=-1,
    )


SUGGEST_FNS = {
    "logistic_regression": _suggest_lr,
    "random_forest": _suggest_rf,
    "xgboost": _suggest_xgb,
    "lightgbm": _suggest_lgb,
}


# ── CV evaluation helper ──────────────────────────────────────────────────────

def cv_score(estimator, X, y, n_folds: int = CV_FOLDS) -> float:
    """Stratified k-fold ROC-AUC using the full imblearn pipeline."""
    pipe = build_full_pipeline(estimator, use_smote=True)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return float(scores.mean())


# ── Optuna tuning ─────────────────────────────────────────────────────────────

def tune_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 100,
    timeout: int = 600,
) -> Tuple[Any, Dict, float]:
    """
    Run Optuna hyperparameter search for a given model.

    Returns:
        (best_estimator, best_params, best_score)
    """
    suggest_fn = SUGGEST_FNS.get(model_name)
    if suggest_fn is None:
        raise ValueError(f"No search space defined for '{model_name}'")

    logger.info(f"Tuning {model_name} — {n_trials} trials, timeout {timeout}s")

    def objective(trial: optuna.Trial) -> float:
        estimator = suggest_fn(trial)
        return cv_score(estimator, X_train, y_train)

    study = optuna.create_study(
        direction="maximize",
        study_name=f"{model_name}_study",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)

    best_params = study.best_params
    best_score = study.best_value
    best_estimator = SUGGEST_FNS[model_name](
        optuna.trial.FixedTrial(best_params)
    )

    logger.success(f"{model_name} best CV ROC-AUC: {best_score:.4f} | params: {best_params}")
    return best_estimator, best_params, best_score


# ── MLflow training run ───────────────────────────────────────────────────────

def train_and_log(
    model_name: str,
    estimator,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    params: Dict = None,
    experiment_name: str = "churn-prediction",
) -> str:
    """
    Fit the full pipeline on training data, score on validation set,
    and log everything to MLflow.

    Returns:
        MLflow run_id
    """
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=model_name) as run:
        # Log params
        if params:
            mlflow.log_params(params)
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))

        # Fit
        pipe = build_full_pipeline(estimator, use_smote=True)
        pipe.fit(X_train, y_train)

        # Val metrics
        y_prob = pipe.predict_proba(X_val)[:, 1]
        y_pred = pipe.predict(X_val)
        val_auc = roc_auc_score(y_val, y_prob)

        mlflow.log_metric("val_roc_auc", val_auc)
        mlflow.sklearn.log_model(pipe, artifact_path="model")

        # Save locally
        out_path = MODELS_DIR / f"{model_name}.pkl"
        joblib.dump(pipe, out_path)
        mlflow.log_artifact(str(out_path))

        logger.success(f"{model_name} → val AUC: {val_auc:.4f} | run_id: {run.info.run_id}")
        return run.info.run_id


# ── Train all models ──────────────────────────────────────────────────────────

def train_all_baselines(
    X_train, X_val, y_train, y_val
) -> Dict[str, float]:
    """Quick training of all baseline models with default params."""
    models = get_baseline_models()
    results = {}
    for name, estimator in models.items():
        run_id = train_and_log(name, estimator, X_train, X_val, y_train, y_val)
        pipe = joblib.load(MODELS_DIR / f"{name}.pkl")
        y_prob = pipe.predict_proba(X_val)[:, 1]
        results[name] = roc_auc_score(y_val, y_prob)
    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data.ingest import load_raw_data
    from src.features.pipeline import split_data

    df = load_raw_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    results = train_all_baselines(X_train, X_val, y_train, y_val)
    print("\nBaseline Results:")
    for model, auc in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {model:<25} AUC: {auc:.4f}")