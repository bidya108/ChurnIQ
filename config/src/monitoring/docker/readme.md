# SaaS Customer Churn Prediction

> End-to-end machine learning system for predicting SaaS customer churn,
> with explainability (SHAP/LIME), business cost optimisation, MLflow
> experiment tracking, FastAPI serving, and Evidently drift monitoring.

---

## Project Structure

```
churn_prediction/
├── config/
│   └── config.yaml              ← Central configuration (data paths, hyperparams, costs)
├── data/
│   ├── raw/                     ← Downloaded Telco CSV (auto-created)
│   └── processed/               ← Train/val/test splits
├── models/
│   └── saved/                   ← Serialised pipelines + best_model.pkl
├── notebooks/
│   ├── 01_EDA.ipynb             ← Exploratory analysis + ydata-profiling report
│   ├── 02_Baseline_Models.ipynb ← Quick model comparison
│   ├── 03_Hyperparameter_Tuning.ipynb
│   ├── 04_Explainability.ipynb  ← SHAP + LIME deep-dive
│   └── 05_Survival_Analysis.ipynb
├── reports/
│   ├── figures/                 ← All evaluation + SHAP plots
│   ├── model_card.md            ← Auto-generated model card
│   └── drift_report.html        ← Evidently monitoring report
├── src/
│   ├── data/
│   │   └── ingest.py            ← Download, load, validate
│   ├── features/
│   │   ├── engineer.py          ← Derived features (12+ new features)
│   │   └── pipeline.py          ← sklearn/imblearn preprocessing pipeline
│   ├── models/
│   │   └── train.py             ← 5 models + Optuna tuning + MLflow logging
│   ├── evaluation/
│   │   ├── evaluate.py          ← ML + business metrics, threshold analysis
│   │   └── explainability.py    ← SHAP, LIME, PDP
│   ├── api/
│   │   └── app.py               ← FastAPI REST inference API
│   └── monitoring/
│       └── drift.py             ← Evidently drift detection
├── dashboard/
│   └── app.py                   ← Streamlit interactive dashboard
├── docker/
│   └── Dockerfile
├── tests/
├── run.py                       ← Full pipeline orchestrator
└── requirements.txt
```

---

## Quickstart

### 1. Setup environment

```bash
git clone <your-repo>
cd churn_prediction
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. (Optional) Configure Kaggle API

```bash
# Place ~/.kaggle/kaggle.json with your API credentials
# OR the dataset will auto-download from a public URL
```

### 3. Run the full pipeline

```bash
python run.py
```

This will:
- Download the Telco Churn dataset
- Engineer 12+ new features
- Train 4 models (Logistic Regression, Random Forest, XGBoost, LightGBM)
- Run Optuna hyperparameter tuning on the best model (50 trials)
- Evaluate on the held-out test set with business cost analysis
- Generate SHAP beeswarm, waterfall, and importance plots
- Save the best model pipeline to `models/saved/best_model.pkl`
- Produce a drift simulation report

### 4. Launch the inference API

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
# API docs: http://localhost:8000/docs
```

### 5. Launch the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

### 6. Track experiments in MLflow

```bash
mlflow ui
# Open: http://localhost:5000
```

### 7. Run with Docker

```bash
docker build -f docker/Dockerfile -t churn-api .
docker run -p 8000:8000 churn-api
```

---

## Dataset

**IBM Telco Customer Churn** (Kaggle: `blastchar/telco-customer-churn`)

- 7,043 customers, 21 features
- Binary target: `Churn` (Yes/No → 1/0)
- Class imbalance: ~26% churn rate → addressed with SMOTE

Key features: tenure, MonthlyCharges, Contract type, InternetService,
TechSupport, PaymentMethod, and 17 others.

---

## Feature Engineering (12+ derived features)

| Feature | Description |
|---------|-------------|
| `charges_per_tenure` | Monthly spend / tenure (spending rate) |
| `service_count` | Number of active add-on services |
| `is_high_value` | Top 25% by monthly charges |
| `is_new_customer` | Tenure < 6 months |
| `is_long_term` | Tenure ≥ 24 months |
| `contract_risk_score` | Ordinal: month-to-month=0, 1yr=1, 2yr=2 |
| `support_engagement` | Has TechSupport OR OnlineSecurity |
| `monthly_to_total_ratio` | Spending trend signal |
| `tenure_bucket` | Cohort band: 0-6m, 6-12m, 1-2y, 2-4y, 4y+ |
| `digital_native` | PaperlessBilling + Electronic check |
| `total_charges_missing` | Indicator for imputed TotalCharges |

---

## Models

| Model | Library | Notes |
|-------|---------|-------|
| Logistic Regression | scikit-learn | Baseline + interpretable |
| Random Forest | scikit-learn | Strong ensemble baseline |
| XGBoost | xgboost | Often best on tabular data |
| LightGBM | lightgbm | Fastest, handles categoricals |

All models use:
- **imblearn Pipeline** (SMOTE inside CV folds — no data leakage)
- **Optuna TPE sampler** with median pruning (50–100 trials)
- **Stratified 5-fold CV** for tuning metric

---

## Evaluation

Beyond standard metrics, this project includes:

**Business cost analysis** — every False Negative costs $500 (missed churner),
every False Positive costs $50 (wasted retention offer). The optimal decision
threshold is set to minimise total business cost, not to maximise F1.

**Threshold analysis plot** — visualises Precision, Recall, F1, and Business
Cost across all thresholds from 0.05 to 0.95.

---

## Explainability (XAI)

- **SHAP beeswarm** — global feature impact across all customers
- **SHAP waterfall** — per-customer "why did this score?" explanation
- **SHAP dependence plots** — how does monthly charge affect churn probability?
- **LIME** — local linear explanation for any individual prediction
- **Partial Dependence Plots** — marginal effect of single features

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/model/info` | GET | Model metadata |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |

Example:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Male","SeniorCitizen":0,"Partner":"Yes","Dependents":"No",
       "tenure":12,"PhoneService":"Yes","MultipleLines":"No",
       "InternetService":"Fiber optic","OnlineSecurity":"No",
       "OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No",
       "StreamingTV":"Yes","StreamingMovies":"No",
       "Contract":"Month-to-month","PaperlessBilling":"Yes",
       "PaymentMethod":"Electronic check",
       "MonthlyCharges":70.35,"TotalCharges":843.0}'
```

---

## Monitoring

Evidently-based drift detection compares feature distributions between
reference (training) data and incoming production data.

Run drift check:
```python
from src.monitoring.drift import check_drift
result = check_drift(reference_df, production_df)
# Opens reports/drift_report.html
```

---

## Skills Demonstrated

- End-to-end ML pipeline design
- Feature engineering (domain-driven)
- Class imbalance handling (SMOTE, class weights)
- Hyperparameter optimisation (Optuna, Bayesian search)
- Model explainability (SHAP, LIME)
- Business metric alignment (cost-sensitive threshold selection)
- MLOps basics (MLflow, model registry, Docker)
- REST API development (FastAPI + Pydantic)
- Data drift monitoring (Evidently)
- Survival analysis (lifelines)
- Reproducible pipelines (sklearn Pipeline, imblearn)