import os
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

DEFAULT_ARTIFACT_PATH = Path(__file__).resolve().parent / "model_artifact.joblib"
ARTIFACT_PATH = Path(os.getenv("MODEL_ARTIFACT_PATH", DEFAULT_ARTIFACT_PATH))

if not ARTIFACT_PATH.exists():
    raise RuntimeError(f"Model artifact not found at: {ARTIFACT_PATH}")

artifact = joblib.load(ARTIFACT_PATH)
model = artifact["model"]
threshold = float(artifact["threshold"])
feature_names: list[str] = list(artifact["features"])
model_name: str = artifact.get("model_name", "XGBoost (Tuned)")
metrics: dict = artifact.get("metrics", {})

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for detecting fraudulent credit card transactions using XGBoost model.",
    version="1.0.0"
)


class Transaction(BaseModel):
    Time: float
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float

@app.get("/health")
def health_check():
    return {"status": "ok", "threshold": threshold}

@app.post("/predict")
def predict_fraud(transaction: Transaction):
    try:
        input_data = pd.DataFrame([transaction.model_dump()])[feature_names] # convert input to DataFrame and select features in the same order as training
        
        proba = float(model.predict_proba(input_data)[:, 1][0])
        is_fraud = int(proba >= threshold)
        
        return {
            "is_fraud": bool(is_fraud),
            "prediction": is_fraud,
            "fraud_probability": round(proba, 6),
            "threshold_used": round(threshold, 4)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))