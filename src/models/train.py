
import mlflow, mlflow.sklearn, optuna, joblib
import numpy as np
from pathlib import Path
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
import xgboost as xgb, lightgbm as lgb
from src.features.pipeline import build_full_pipeline

MODELS_DIR = Path("models/saved")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
optuna.logging.set_verbosity(optuna.logging.WARNING)

def get_baseline_models():
    return {
        "logistic_regression": LogisticRegression(C=1.0,max_iter=1000,random_state=SEED,class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=300,max_depth=10,random_state=SEED,n_jobs=-1,class_weight="balanced"),
        "xgboost": xgb.XGBClassifier(n_estimators=400,learning_rate=0.03,max_depth=6,subsample=0.8,colsample_bytree=0.8,eval_metric="logloss",random_state=SEED,n_jobs=-1),
        "lightgbm": lgb.LGBMClassifier(n_estimators=400,learning_rate=0.03,max_depth=6,num_leaves=50,random_state=SEED,n_jobs=-1,verbose=-1),
    }

def cv_score(estimator, X, y, n_folds=5):
    pipe = build_full_pipeline(estimator, use_smote=True)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return float(scores.mean())

def tune_model(model_name, X_train, y_train, n_trials=100, timeout=300):
    def make(trial):
        if model_name=="xgboost":
            return xgb.XGBClassifier(
                n_estimators=trial.suggest_int("n",200,600,step=50),
                learning_rate=trial.suggest_float("lr",0.01,0.1,log=True),
                max_depth=trial.suggest_int("d",4,9),
                subsample=trial.suggest_float("sub",0.6,1.0),
                colsample_bytree=trial.suggest_float("col",0.6,1.0),
                reg_alpha=trial.suggest_float("alpha",0.01,5.0,log=True),
                reg_lambda=trial.suggest_float("lam",0.01,5.0,log=True),
                min_child_weight=trial.suggest_int("mcw",1,10),
                eval_metric="logloss",random_state=SEED,n_jobs=-1)
        elif model_name=="lightgbm":
            return lgb.LGBMClassifier(
                n_estimators=trial.suggest_int("n",200,600,step=50),
                learning_rate=trial.suggest_float("lr",0.01,0.1,log=True),
                max_depth=trial.suggest_int("d",4,9),
                num_leaves=trial.suggest_int("leaves",30,150),
                subsample=trial.suggest_float("sub",0.6,1.0),
                colsample_bytree=trial.suggest_float("col",0.6,1.0),
                reg_alpha=trial.suggest_float("alpha",0.01,5.0,log=True),
                reg_lambda=trial.suggest_float("lam",0.01,5.0,log=True),
                min_child_samples=trial.suggest_int("mcs",5,50),
                random_state=SEED,n_jobs=-1,verbose=-1)
        elif model_name=="random_forest":
            return RandomForestClassifier(
                n_estimators=trial.suggest_int("n",200,600,step=50),
                max_depth=trial.suggest_int("d",4,15),
                min_samples_split=trial.suggest_int("mss",2,20),
                min_samples_leaf=trial.suggest_int("msl",1,10),
                max_features=trial.suggest_categorical("mf",["sqrt","log2"]),
                random_state=SEED,n_jobs=-1,class_weight="balanced")
        else:
            return LogisticRegression(
                C=trial.suggest_float("C",0.01,10,log=True),
                solver="saga",penalty="l2",max_iter=2000,
                random_state=SEED,class_weight="balanced")

    study = optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda t: cv_score(make(t),X_train,y_train),n_trials=n_trials,timeout=timeout,show_progress_bar=True)
    best = make(optuna.trial.FixedTrial(study.best_params))
    logger.success(f"{model_name} best CV AUC: {study.best_value:.4f}")
    return best, study.best_params, study.best_value

def build_stacking_ensemble(tuned_estimators):
    estimators = [(name,est) for name,est in tuned_estimators.items()]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=1.0,max_iter=1000,random_state=SEED),
        cv=5, stack_method="predict_proba", n_jobs=-1,
    )

def train_and_log(model_name, estimator, X_train, X_val, y_train, y_val, params=None):
    mlflow.set_experiment("churn-prediction")
    with mlflow.start_run(run_name=model_name) as run:
        if params: mlflow.log_params({k:str(v)[:25] for k,v in list(params.items())[:10]})
        pipe = build_full_pipeline(estimator, use_smote=True)
        pipe.fit(X_train, y_train)
        auc = roc_auc_score(y_val, pipe.predict_proba(X_val)[:,1])
        mlflow.log_metric("val_roc_auc", auc)
        joblib.dump(pipe, MODELS_DIR/f"{model_name}.pkl")
        logger.success(f"{model_name} val AUC: {auc:.4f}")
        return run.info.run_id

def train_all_baselines(X_train, X_val, y_train, y_val):
    results = {}
    for name, est in get_baseline_models().items():
        train_and_log(name, est, X_train, X_val, y_train, y_val)
        pipe = joblib.load(MODELS_DIR/f"{name}.pkl")
        results[name] = roc_auc_score(y_val, pipe.predict_proba(X_val)[:,1])
    return results
