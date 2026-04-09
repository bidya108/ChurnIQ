
import joblib, pandas as pd
from pathlib import Path
from loguru import logger
from typing import Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

MODEL_PATH = Path("models/saved/best_model.pkl")
pipeline = None

class CustomerFeatures(BaseModel):
    gender: str = "Male"; SeniorCitizen: int = 0; Partner: str = "Yes"
    Dependents: str = "No"; tenure: int = 12; PhoneService: str = "Yes"
    MultipleLines: str = "No"; InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"; OnlineBackup: str = "Yes"; DeviceProtection: str = "No"
    TechSupport: str = "No"; StreamingTV: str = "Yes"; StreamingMovies: str = "No"
    Contract: str = "Month-to-month"; PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"; MonthlyCharges: float = 70.35
    TotalCharges: Optional[float] = 843.0

class PredictionResponse(BaseModel):
    churn_probability: float; churn_prediction: int; risk_tier: str; confidence: str

@asynccontextmanager
async def lifespan(app):
    global pipeline
    if MODEL_PATH.exists(): pipeline = joblib.load(MODEL_PATH); logger.success("Model loaded")
    else: logger.warning("No model found - run training first")
    yield

app = FastAPI(title="Churn Prediction API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
def health(): return {"status":"ok","model_loaded": pipeline is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(c: CustomerFeatures):
    if pipeline is None: raise HTTPException(503,"Model not loaded")
    prob = float(pipeline.predict_proba(pd.DataFrame([c.model_dump()]))[0,1])
    tier = "High" if prob>=0.6 else "Medium" if prob>=0.3 else "Low"
    conf = "Prioritise retention" if tier=="High" else "Monitor" if tier=="Medium" else "Likely to stay"
    return PredictionResponse(churn_probability=round(prob,4),churn_prediction=int(prob>=0.5),risk_tier=tier,confidence=conf)
