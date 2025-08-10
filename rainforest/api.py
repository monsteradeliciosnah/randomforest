from __future__ import annotations
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from joblib import load
import pandas as pd, json

app = FastAPI(title="Random Forest Actuals")

class PredictRequest(BaseModel):
    row: dict = Field(..., description="A single record with columns matching the training schema.")

@app.on_event("startup")
def load_artifacts():
    try:
        app.state.model = load("artifacts/model.joblib")
        app.state.schema = json.load(open("artifacts/schema.json"))
    except Exception as e:
        app.state.model = None
        app.state.schema = None

@app.post("/predict")
def predict(req: PredictRequest):
    if app.state.model is None:
        raise HTTPException(503, "Model not loaded. Train first and place artifacts/model.joblib.")
    schema = app.state.schema
    df = pd.DataFrame([req.row])
    missing = [c for c in schema["columns"] if c not in df.columns]
    for m in missing:
        df[m] = None
    df = df[schema["columns"]]
    yhat = app.state.model.predict(df)[0]
    proba = None
    try:
        proba = float(app.state.model.predict_proba(df)[0].max())
    except Exception:
        pass
    return {"prediction": int(yhat) if hasattr(yhat, "item") else yhat, "confidence": proba}

@app.get("/health")
def health():
    return {"status": "ok"}
