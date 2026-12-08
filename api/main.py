import joblib, pandas as pd, shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="FraudShield AI API", version="1.0.0")
art = joblib.load("models/fraud_pipeline.joblib")
model, scaler, features, thresh = art["model"], art["scaler"], art["feature_names"], art["threshold"]
explainer = shap.TreeExplainer(model)

class TransactionRequest(BaseModel):
    Time: float; V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float; V15: float
    V16: float; V17: float; V18: float; V19: float; V20: float; V21: float; V22: float; V23: float
    V24: float; V25: float; V26: float; V27: float; V28: float; Amount: float = Field(..., ge=0)

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(tx: TransactionRequest):
    try:
        df = pd.DataFrame([tx.model_dump()])[features]
        df[["Time", "Amount"]] = scaler.transform(df[["Time", "Amount"]])
        prob = float(model.predict_proba(df)[0][1])
        risk = "HIGH RISK - BLOCK" if prob >= 0.75 else ("MEDIUM RISK - STEP-UP AUTH" if prob >= 0.35 else "LOW RISK - APPROVE")
        shap_vals = explainer.shap_values(df)[0]
        top = sorted(zip(features, shap_vals), key=lambda x: abs(x[1]), reverse=True)[:5]
        return {"is_fraud": prob >= thresh, "fraud_probability": round(prob, 4), "risk_level": risk, "top_risk_drivers": [{"feature": f, "impact": round(float(v), 4)} for f, v in top]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
