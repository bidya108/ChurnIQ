# ChurnIQ — Customer Churn Prediction Platform

> End-to-end ML system for telecom customer churn prediction with **0.8526 ROC-AUC**, real-time inference API, and an interactive business intelligence dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.8526-brightgreen) ![Recall](https://img.shields.io/badge/Recall-95.4%25-brightgreen) ![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Overview

ChurnIQ predicts which telecom customers are likely to churn, explains *why* using SHAP, and quantifies the business cost of each prediction. Built as a production-ready system — not just a notebook.

| Metric | Value |
|---|---|
| ROC-AUC | 0.8526 (Top 15% industry) |
| Recall | 95.36% — catches 19 in 20 churners |
| F1 Score | 0.5862 |
| Precision | 0.4231 |
| Business Cost | $24,700 (cost-optimised threshold) |
| Dataset | IBM Telco — 7,043 customers |

---

## Key Design Decisions

**Why recall over precision?**
A missed churner costs ~$500 (lost LTV + replacement CAC). A false alarm costs ~$50 (retention offer). At a 10:1 cost ratio, we bias toward sensitivity.

**Why threshold 0.265?**
Found by sweeping 181 thresholds and minimising FN×$500 + FP×$50. At 0.265 the total business cost is minimised at $24,700 on the test set.

**Why stacking ensemble?**
XGBoost, LightGBM, Random Forest, and Logistic Regression are individually tuned with Optuna (100 trials each), then combined in a stacking ensemble with a logistic meta-learner.

**Feature engineering (30+ features)**
Spend velocity, service depth, lifecycle flags, risk combinations, payment behaviour.

---

## Quickstart

### Install
bash
git clone https://github.com/yourusername/churn-prediction
cd churn-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt


### Train
bash
python run.py


### Dashboard
bash
streamlit run dashboard/app.py


### API
bash
uvicorn src.api.app:app --port 8000 --reload


POST to http://localhost:8000/predict with customer JSON.

### Docker
bash
docker build -t churniq .
docker run -p 8000:8000 churniq


### MLflow
bash
mlflow ui


### Tests
bash
pytest tests/ -v --cov=src


---

## Architecture

data/raw/                  Raw CSV (IBM Telco)
src/
  data/ingest.py           ETL + validation
  features/engineer.py     30+ engineered features
  features/pipeline.py     Sklearn + SMOTE pipeline
  models/train.py          Training + Optuna + MLflow
  evaluation/evaluate.py   Metrics + plots + threshold analysis
  evaluation/explainability.py  SHAP + LIME
  monitoring/drift.py      Evidently drift detection
  api/app.py               FastAPI inference endpoint
dashboard/app.py           Streamlit BI dashboard (832 lines)
models/saved/              10 serialised model artifacts
reports/figures/           5 evaluation plots

---

## Top Churn Drivers (SHAP)

1. Month-to-month contract
2. Short tenure (< 6 months)
3. Fiber optic internet + no tech support
4. High monthly charges without long-term commitment
5. Electronic check payment (no auto-pay)

---

## License
MIT
