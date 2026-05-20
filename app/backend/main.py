# app/backend/main.py
"""
Credit Risk API — FastAPI Backend v3
"""
import sys
from pathlib import Path

# Ensure src/ is on path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.inference.schemas import ApplicationInput
from src.inference.model_loader import get_assets, SHAP_OK
from src.data.feature_enginnering import derive_features
from src.common.constants import RECOMMENDATIONS
from src.utils.scoring import pd_to_band

# ── App setup ───────────────────────────────────────────────────
app = FastAPI(title="CreditSense API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND = ROOT / "app" / "frontend"
if FRONTEND.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND), html=True), name="static")

_score_log = []

# ── Routes ──────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.post("/score")
def score(application: ApplicationInput):
    try:
        model, explainer, feat_names, thr = get_assets()

        raw = application.model_dump()
        if raw["loan_amnt"] <= 0:
            raise HTTPException(422, "loan_amnt must be > 0")
        if raw["annual_inc"] <= 0:
            raise HTTPException(422, "annual_inc must be > 0")

        X = derive_features(raw)
        for col in X.columns:
            try:
                X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
            except Exception:
                pass

        pd_val = float(model.predict_proba(X)[0])
        band   = pd_to_band(pd_val)
        rec    = RECOMMENDATIONS[band["grade"]]

        shap_increase, shap_decrease = [], []
        if SHAP_OK and explainer is not None:
            try:
                from src.common.constants import SHAP_DISPLAY_NAMES
                out = model.explain(X, explainer, feat_names, SHAP_DISPLAY_NAMES)
                shap_increase = out.get("increase_risk", [])
                shap_decrease = out.get("decrease_risk", [])
            except Exception as e:
                print(f"SHAP error (non-fatal): {e}")

        result = {
            **band,
            "binary":         int(pd_val >= thr),
            "threshold_pct":  round(thr * 100, 1),
            "decision":       rec["decision"],
            "decision_vn":    rec["decision_vn"],
            "decision_color": rec["color"],
            "reason":         rec["reason"],
            "action":         rec["action"],
            "shap_increase":  shap_increase,
            "shap_decrease":  shap_decrease,
            "timestamp":      datetime.now().isoformat(),
        }

        _score_log.append({
            "ts": result["timestamp"], "pd": pd_val,
            "grade": band["grade"], "decision": rec["decision"],
            "score": band["score"], "loan_amnt": raw["loan_amnt"],
            "purpose": raw["purpose"],
        })

        return result

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, str(e))


@app.get("/dashboard")
def dashboard():
    if not _score_log:
        return {"total": 0}

    df = pd.DataFrame(_score_log)
    return {
        "total":         len(df),
        "avg_pd":        round(df["pd"].mean() * 100, 2),
        "avg_score":     round(df["score"].mean(), 0),
        "approve_rate":  round((df["decision"] == "APPROVE").mean() * 100, 1),
        "reject_rate":   round((df["decision"].isin(["REJECT","DECLINE"])).mean() * 100, 1),
        "grade_dist":    df["grade"].value_counts().to_dict(),
        "decision_dist": df["decision"].value_counts().to_dict(),
        "recent":        _score_log[-20:][::-1],
        "pd_series":     [round(r["pd"] * 100, 2) for r in _score_log[-100:]],
    }