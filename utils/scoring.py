# src/utils/scoring.py
"""
Scoring utilities — convert calibrated PD to risk band, score, grade.
"""

from src.common.constants import RISK_BANDS, RECOMMENDATIONS


def pd_to_band(pd_value: float) -> dict:
    """
    Convert calibrated PD (0–1) to risk score + grade band.
    
    Score range: 300 (worst) – 850 (best), mirrors FICO convention.
    Formula: score = 850 - pd * 550
    
    Returns dict with: score, grade, label, color, pd_pct
    """
    score = int(round(850 - pd_value * 550))
    score = max(300, min(850, score))

    for lo, hi, grade, label, color in RISK_BANDS:
        if lo <= pd_value < hi:
            return {
                "score":  score,
                "grade":  grade,
                "label":  label,
                "color":  color,
                "pd_pct": round(pd_value * 100, 2),
            }

    # Fallback — Grade E (pd >= 1.0 edge case)
    return {
        "score":  300,
        "grade":  "E",
        "label":  "Very High Risk",
        "color":  "#ef4444",
        "pd_pct": round(pd_value * 100, 2),
    }


def get_recommendation(grade: str) -> dict:
    """
    Get decision recommendation for a given grade.
    Returns dict with: decision, decision_vn, color, reason, action
    """
    return RECOMMENDATIONS.get(grade, RECOMMENDATIONS["E"])


def score_to_grade(score: int) -> str:
    """
    Reverse lookup: numeric score → grade letter.
    Useful for display logic.
    """
    # score = 850 - pd * 550  →  pd = (850 - score) / 550
    pd_approx = (850 - score) / 550
    pd_approx = max(0.0, min(1.0, pd_approx))
    band = pd_to_band(pd_approx)
    return band["grade"]