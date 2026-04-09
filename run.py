import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.resolve()))

import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
import mlflow
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")

from src.data.ingest import load_raw_data, validate_schema, save_processed
from src.features.pipeline import split_data, build_full_pipeline
from src.models.train import (
    get_baseline_models, train_and_log, tune_model, train_all_baselines
)
from src.evaluation.evaluate import (
    compute_metrics, find_optimal_threshold,
    plot_roc_curves, plot_pr_curves, plot_confusion_matrix,
    plot_threshold_analysis, plot_calibration, generate_model_card,
)
from src.evaluation.explainability import SHAPExplainer, LIMEExplainer
from src.monitoring.drift import check_drift, simulate_production_drift
from src.features.engineer import add_engineered_features

MODELS_DIR = Path("models/saved")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    logger.info("=" * 60)
    logger.info("  SaaS Churn Prediction — Full Pipeline")
    logger.info("=" * 60)

    # ── 1. Data ingestion
    logger.info("\n[1/8] Ingesting data...")
    df = load_raw_data()
    validate_schema(df)
    logger.info(f"Churn rate: {df['Churn'].mean():.2%}")

    # ── 2. Split 
    logger.info("\n[2/8] Splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    save_processed(
        add_engineered_features(df).assign(split=lambda x: "all"), "full_engineered"
    )

    # ── 3. Baseline training
    logger.info("\n[3/8] Training all baseline models...")
    baseline_results = train_all_baselines(X_train, X_val, y_train, y_val)
    logger.info("Baseline AUC scores:")
    for name, auc in sorted(baseline_results.items(), key=lambda x: -x[1]):
        logger.info(f"  {name:<25} → {auc:.4f}")

    best_model_name = max(baseline_results, key=baseline_results.get)
    logger.success(f"Best baseline: {best_model_name} (AUC={baseline_results[best_model_name]:.4f})")

    # ── 4. Tune ALL models + build stacking ensemble 
    logger.info("\n[4/8] Optuna tuning all models (100 trials each)...")
    from src.models.train import build_stacking_ensemble
    tuned_estimators = {}
    all_params = {}
    for mname in ["xgboost", "lightgbm", "random_forest", "logistic_regression"]:
        logger.info(f"  Tuning {mname}...")
        est, params, score = tune_model(mname, X_train, y_train, n_trials=100, timeout=300)
        tuned_estimators[mname] = est
        all_params[mname] = params
        logger.success(f"  {mname} CV AUC: {score:.4f}")

    # Train each tuned model and log
    tuned_val_aucs = {}
    for mname, est in tuned_estimators.items():
        train_and_log(f"{mname}_tuned", est, X_train, X_val, y_train, y_val, params=all_params[mname])
        pipe = joblib.load(MODELS_DIR / f"{mname}_tuned.pkl")
        tuned_val_aucs[mname] = roc_auc_score(y_val, pipe.predict_proba(X_val)[:,1])
        logger.info(f"  {mname}_tuned val AUC: {tuned_val_aucs[mname]:.4f}")

    # Build stacking ensemble from tuned base estimators
    logger.info("  Building stacking ensemble...")
    stack = build_stacking_ensemble(tuned_estimators)
    train_and_log("stacking_ensemble", stack, X_train, X_val, y_train, y_val)
    stack_pipe = joblib.load(MODELS_DIR / "stacking_ensemble.pkl")
    stack_auc = roc_auc_score(y_val, stack_pipe.predict_proba(X_val)[:,1])
    logger.success(f"  Stacking ensemble val AUC: {stack_auc:.4f}")

    # Pick overall best
    tuned_val_aucs["stacking_ensemble"] = stack_auc
    best_model_name = max(tuned_val_aucs, key=tuned_val_aucs.get)
    best_params = all_params.get(best_model_name, {})
    logger.success(f"Best model: {best_model_name} (AUC={tuned_val_aucs[best_model_name]:.4f})")

    # ── 5. Test set evaluation 
    logger.info("\n[5/8] Evaluating on test set...")
    best_pipe = joblib.load(MODELS_DIR / f"{best_model_name}.pkl")
    y_prob_test = best_pipe.predict_proba(X_test)[:, 1]

    # Find optimal threshold
    opt_threshold = find_optimal_threshold(y_test.values, y_prob_test, strategy="business_cost")
    logger.info(f"Optimal threshold (business cost): {opt_threshold:.3f}")

    metrics = compute_metrics(y_test.values, y_prob_test, threshold=opt_threshold)
    logger.info("Test set metrics:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v}")

    # Save model card
    card = generate_model_card(metrics, f"{best_model_name}_tuned")
    Path("reports/model_card.md").write_text(card)
    logger.info("Model card saved → reports/model_card.md")

    # Collect all models' test predictions for comparison plots
    all_model_results = {}
    for name in baseline_results:
        try:
            pipe = joblib.load(MODELS_DIR / f"{name}.pkl")
            probs = pipe.predict_proba(X_test)[:, 1]
            all_model_results[name] = (y_test.values, probs)
        except Exception:
            pass
    all_model_results[f"{best_model_name} (tuned)"] = (y_test.values, y_prob_test)

    # Generate plots
    logger.info("Generating evaluation plots...")
    plot_roc_curves(all_model_results, y_test.values)
    plot_pr_curves(all_model_results)
    y_pred_test = (y_prob_test >= opt_threshold).astype(int)
    plot_confusion_matrix(y_test.values, y_pred_test, model_name=best_model_name)
    plot_threshold_analysis(y_test.values, y_prob_test)
    plot_calibration(y_test.values, y_prob_test, model_name=best_model_name)
    logger.success("Plots saved → reports/figures/")

    # ── 6. SHAP explainability 
    logger.info("\n[6/8] Running SHAP analysis...")
    try:
        shap_explainer = SHAPExplainer(best_pipe, X_train.sample(200, random_state=42),
                                       model_name=best_model_name)
        X_explain = X_test.sample(min(200, len(X_test)), random_state=42)
        shap_explainer.compute(X_explain)
        shap_explainer.plot_summary_bar()
        shap_explainer.plot_waterfall(idx=0)
        logger.success("SHAP plots saved.")
    except Exception as e:
        logger.warning(f"SHAP analysis failed (non-critical): {e}")

    # ── 7. Save best model as production artifact 
    logger.info("\n[7/8] Saving best model for serving...")
    import shutil
    src = MODELS_DIR / f"{best_model_name}_tuned.pkl"
    dst = MODELS_DIR / "best_model.pkl"
    shutil.copy(src, dst)
    logger.success(f"Best model saved → {dst}")

    # Save model metadata
    import json
    meta = {
        "model_name": best_model_name,
        "best_params": best_params,
        "val_auc": baseline_results[best_model_name],
        "test_metrics": metrics,
        "optimal_threshold": opt_threshold,
    }
    Path("models/saved/metadata.json").write_text(json.dumps(meta, indent=2))

    # ── 8. Drift monitoring simulation 
    logger.info("\n[8/8] Running drift monitoring simulation...")
    try:
        df_eng = add_engineered_features(df)
        ref_data = df_eng.iloc[:4000]
        prod_data = simulate_production_drift(ref_data, drift_intensity=0.4)
        drift_result = check_drift(ref_data, prod_data)
        logger.info(f"Drift report: {drift_result}")
    except Exception as e:
        logger.warning(f"Drift monitoring simulation failed (non-critical): {e}")

    logger.info("\n" + "=" * 60)
    logger.success("  Pipeline Complete!")
    logger.info(f"  Best model : {best_model_name}")
    logger.info(f"  Test AUC   : {metrics['roc_auc']}")
    logger.info(f"  Test F1    : {metrics['f1']}")
    logger.info(f"  Biz cost   : ${metrics['business_cost_usd']:,}")
    logger.info("  API ready  : uvicorn src.api.app:app --port 8000")
    logger.info("  Dashboard  : streamlit run dashboard/app.py")
    logger.info("  MLflow UI  : mlflow ui")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()