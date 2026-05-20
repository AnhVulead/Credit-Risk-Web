# src/config/settings.py
import os

# ── Paths ─────────────────────────────────────────────────────
ROOT_DIR       = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTEFACTS_DIR  = os.path.join(ROOT_DIR, "artefacts")
MODELS_DIR     = os.path.join(ARTEFACTS_DIR, "models")
PREPROC_DIR    = os.path.join(ARTEFACTS_DIR, "preprocessors")
METRICS_DIR    = os.path.join(ARTEFACTS_DIR, "metrics")
PLOTS_DIR      = os.path.join(ARTEFACTS_DIR, "plots")
DATA_RAW_DIR   = os.path.join(ROOT_DIR, "data", "raw")

# ── Model params ───────────────────────────────────────────────
RANDOM_STATE   = 42
CV_N_SPLITS    = 5
OPTUNA_TRIALS  = 60

# ── Calibration ────────────────────────────────────────────────
PRECISION_FLOOR = 0.30

# ── API ────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000