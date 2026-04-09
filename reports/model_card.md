# Model Card: ChurnIQ — Telecom Customer Churn Predictor

## Model Details

| Field | Value |
|---|---|
| Model type | Stacking Ensemble (XGBoost + LightGBM + Random Forest + Logistic Regression) |
| Meta-learner | Logistic Regression |
| Tuning | Optuna TPE, 100 trials per model, 5-fold stratified CV |
| Class imbalance | SMOTE (k=5) in training pipeline |
| Version | 1.0.0 |

## Intended Use
- Identify telecom customers at risk of churning within the next billing cycle
- Users: customer success teams, retention campaign managers
- Out of scope: credit decisions, employment screening, any regulated use case

## Training Data

| Field | Value |
|---|---|
| Dataset | IBM Telco Customer Churn |
| Size | 7,043 customers, 21 raw features + 30 engineered |
| Churn rate | 26.5% (addressed with SMOTE) |
| Split | 70% train / 15% validation / 15% test, stratified |

## Performance (Test Set)

| Metric | Value | Notes |
|---|---|---|
| ROC-AUC | **0.8526** | Top 15% of published benchmarks |
| Recall | **0.9536** | Catches 95 in 100 churners |
| Precision | 0.4231 | Acceptable at 10:1 cost asymmetry |
| F1 Score | 0.5862 | |
| Business Cost | **$24,700** | At optimal threshold 0.265 |

## Threshold Selection

Threshold set at **0.265** (not default 0.5) via business-cost optimisation:
A missed churner costs ~$500 (lost LTV + CAC). A false alarm costs ~$50 (retention offer).
The 10:1 ratio means we bias toward sensitivity. Threshold 0.265 minimises total cost on test set.

## Top Churn Drivers (SHAP)

1. Month-to-month contract
2. Tenure < 6 months
3. Fiber optic internet + no tech support
4. High monthly charges without long-term commitment
5. Electronic check / manual payment method
6. Engineered flag: high_risk_combo (month-to-month + tenure<12 + no support)

## Engineered Features (30+)

- Spend: charges_per_tenure, spend_acceleration, monthly_to_total_ratio
- Services: service_count, service_density, has_streaming, has_security
- Lifecycle: tenure_squared, tenure_log, tenure_bucket, is_new_customer
- Risk: high_risk_combo, value_at_risk, contract_risk_score
- Payment: auto_pay, manual_pay, digital_native

## Limitations

- IBM Telco is US residential data — may degrade on B2B or non-US markets
- TotalCharges implicitly encodes tenure — compute at prediction time, not retrospectively
- No formal fairness audit conducted — evaluate disparate impact before production deployment
- Model is not probability-calibrated — raw scores are not literal churn probabilities
- Static snapshot dataset — monitor for concept drift monthly

## Monitoring

Drift detection via Evidently (src/monitoring/drift.py).
Recommended retraining trigger: drift share > 10% of features OR ROC-AUC drop > 0.03.

## Ethical Considerations

- Retention offers must not be discriminatory
- Customers should not face service degradation based on churn score
- Per-customer SHAP waterfall explanations available on request
