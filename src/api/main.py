import time
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel

from src.features.streaming_window import StreamingRiskWindow

app = FastAPI(title="FinGuard Real-Time Fraud Engine")

# 1. Load model artifact once at startup (zero disk I/O during live requests)
artifact = joblib.load("models/fraud_model.joblib")
model = artifact["model"]
BLOCK_THRESHOLD = artifact["threshold"]  # 0.15 from Phase 2 cost optimization
STEP_UP_THRESHOLD = 0.05                 # Medium-risk band for 2FA / OTP challenge
FEATURES = artifact["features"]

# 2. Initialize fast C++ TreeExplainer & live 1-hour sliding window
explainer = shap.TreeExplainer(model)
window = StreamingRiskWindow(window_sec=3600)


class TransactionRequest(BaseModel):
    time_elapsed_sec: int
    amount: float
    v1: float; v2: float; v3: float; v4: float; v5: float; v6: float; v7: float
    v8: float; v9: float; v10: float; v11: float; v12: float; v13: float; v14: float
    v15: float; v16: float; v17: float; v18: float; v19: float; v20: float; v21: float
    v22: float; v23: float; v24: float; v25: float; v26: float; v27: float; v28: float


def get_top_reasons(X: pd.DataFrame, top_k: int = 3) -> list[dict]:
    """Return top features pushing fraud risk upward using SHAP values."""
    shap_vals = explainer.shap_values(X)
    # LightGBM binary TreeExplainer returns either a 2D array or [class0, class1] list
    vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]

    top_idx = np.argsort(vals)[::-1][:top_k]
    return [
        {
            "feature": FEATURES[i],
            "value": round(float(X.iloc[0, i]), 4),
            "shap_impact": round(float(vals[i]), 4),
        }
        for i in top_idx
        if vals[i] > 0
    ]


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "step_up_threshold": STEP_UP_THRESHOLD,
        "block_threshold": BLOCK_THRESHOLD,
    }


@app.post("/score")
def score_transaction(tx: TransactionRequest):
    start = time.perf_counter()

    # 1. Compute live 1-hour sliding window features
    live_features = window.score_and_update(tx.time_elapsed_sec, tx.amount)

    # 2. Align all 34 features in exact training column order
    row = {**tx.model_dump(), **live_features}
    X = pd.DataFrame([row])[FEATURES]

    # 3. Predict fraud probability & assign 3-tier decision
    prob = float(model.predict_proba(X)[0, 1])
    if prob >= BLOCK_THRESHOLD:
        decision = "BLOCK"
    elif prob >= STEP_UP_THRESHOLD:
        decision = "STEP_UP_AUTH"
    else:
        decision = "APPROVE"

    # 4. Generate SHAP reason codes only when flagged (keeps APPROVE latency <2ms)
    reason_codes = get_top_reasons(X) if decision != "APPROVE" else []
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "decision": decision,
        "fraud_probability": round(prob, 4),
        "thresholds": {"step_up": STEP_UP_THRESHOLD, "block": BLOCK_THRESHOLD},
        "latency_ms": round(latency_ms, 2),
        "reason_codes": reason_codes,
        "live_features": live_features,
    }

