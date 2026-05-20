"""
src/validators.py
=================
Validate tất cả artefacts sau khi export từ notebook.
Chạy: python src/validators.py
"""

import os, json, sys
import numpy as np
import pandas as pd

# Add src/ to path
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from src.common.constants import FEATURE_MANIFEST, TARGET_ENCODE_FEATURES

REQUIRED_FILES = {
    "models": [
        "credit_risk_model.pkl",
        "shap_explainer.pkl",
        "shap_feature_names.json",
        "shap_display_names.json",
        "risk_bands.json",
        "threshold.json",
    ],
    "preprocessors": [
        "feature_manifest.json",
        "target_encode_features.json",
        "derive_features.py",
    ],
}

def validate_artefacts(art_dir: str, verbose: bool = True) -> bool:
    """
    Validate all artefacts. Returns True if all checks pass.
    Raises AssertionError with details if any check fails.
    """
    errors = []
    warnings = []

    def log(msg):
        if verbose:
            print(msg)

    log(f"\n{'='*60}")
    log(f"  Validating artefacts: {art_dir}")
    log(f"{'='*60}")

    # ── 1. Check required files exist ─────────────────────────────
    log("\n[1] Checking required files...")
    for subdir, files in REQUIRED_FILES.items():
        for fname in files:
            rel_path = os.path.join(subdir, fname)
            path = os.path.join(art_dir, subdir, fname)
            if os.path.exists(path):
                size = os.path.getsize(path)
                log(f"  ✓ {rel_path:<45} ({size:>12,} bytes)")
            else:
                errors.append(f"Missing file: {rel_path}")
                log(f"  ✗ {rel_path} — MISSING")

    # ── 2. Validate feature_manifest.json ─────────────────────────
    log("\n[2] Validating feature_manifest.json...")
    manifest_path = os.path.join(art_dir, "preprocessors", "feature_manifest.json")
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path, encoding="utf-8"))
        expected = set(FEATURE_MANIFEST)
        actual   = set(manifest)

        missing_from_manifest = expected - actual
        extra_in_manifest     = actual - expected

        if missing_from_manifest:
            errors.append(f"feature_manifest missing: {sorted(missing_from_manifest)}")
            log(f"  ✗ Missing from manifest: {sorted(missing_from_manifest)}")
        if extra_in_manifest:
            warnings.append(f"Extra features in manifest: {sorted(extra_in_manifest)}")
            log(f"  ⚠ Extra in manifest (ok if intentional): {sorted(extra_in_manifest)}")
        if not missing_from_manifest and not extra_in_manifest:
            log(f"  ✓ feature_manifest: {len(manifest)} features — matches feature_config.py")

    # ── 3. Validate shap_feature_names.json ───────────────────────
    log("\n[3] Validating shap_feature_names.json...")
    shap_names_path = os.path.join(art_dir, "models", "shap_feature_names.json")
    if os.path.exists(shap_names_path):
        shap_names = json.load(open(shap_names_path, encoding="utf-8"))
        log(f"  ✓ shap_feature_names: {len(shap_names)} features")
        log(f"    First 3: {shap_names[:3]}")
        log(f"    Last  3: {shap_names[-3:]}")

    # ── 4. Validate threshold.json ────────────────────────────────
    log("\n[4] Validating threshold.json...")
    thr_path = os.path.join(art_dir, "models", "threshold.json")
    if os.path.exists(thr_path):
        thr_data = json.load(open(thr_path, encoding="utf-8"))
        thr = thr_data.get("threshold", None)
        if thr is None:
            errors.append("threshold.json missing 'threshold' key")
        elif not (0.1 <= thr <= 0.9):
            warnings.append(f"Threshold {thr} outside typical range [0.1, 0.9]")
            log(f"  ⚠ threshold={thr:.4f} — outside typical range")
        else:
            log(f"  ✓ threshold={thr:.4f}  precision_floor={thr_data.get('precision_floor', '?')}")

    # ── 5. Load model and run inference test ──────────────────────
    log("\n[5] Loading model and running inference test...")
    model_path = os.path.join(art_dir, "models", "credit_risk_model.pkl")
    if os.path.exists(model_path):
        try:
            import joblib, sys
            sys.path.insert(0, SRC_DIR)
            import model_classes  # noqa
            sys.modules["__main__"] = model_classes

            from src.data.feature_enginnering import derive_features

            model = joblib.load(model_path)

            # Override manifest with feature_config
            model.feature_manifest = FEATURE_MANIFEST

            # Sample input
            sample = {
                "loan_amnt": 10000, "term": "36 months", "purpose": "debt_consolidation",
                "initial_list_status": "w", "annual_inc": 60000, "dti": 15.0,
                "verification_status": "Verified", "emp_length": "5 years",
                "home_ownership": "RENT", "fico_range_low": 700, "fico_range_high": 704,
                "revol_util": 35.0, "revol_bal": 5000, "total_rev_hi_lim": 15000,
                "tot_hi_cred_lim": 40000, "bc_open_to_buy": 3000, "total_bc_limit": 10000,
                "bc_util": 45.0, "percent_bc_gt_75": 20.0, "delinq_2yrs": 0,
                "inq_last_6mths": 1, "mths_since_last_delinq": None, "delinq_amnt": 0,
                "open_acc": 7, "pub_rec": 0, "total_acc": 12, "mort_acc": 0,
                "num_actv_bc_tl": 2, "num_actv_rev_tl": 4, "num_accts_ever_120_pd": 0,
                "num_tl_90g_dpd_24m": 0, "num_tl_30dpd": 0, "num_tl_op_past_12m": 1,
                "acc_open_past_24mths": 2, "pub_rec_bankruptcies": 0, "tax_liens": 0,
                "num_bc_tl": 3, "num_il_tl": 4, "num_op_rev_tl": 5, "num_rev_accts": 6,
                "num_rev_tl_bal_gt_0": 3, "pct_tl_nvr_dlq": 95.0,
                "total_il_high_credit_limit": 20000, "mo_sin_old_il_acct": 80,
                "mo_sin_old_rev_tl_op": 100, "earliest_cr_line": "Jan-2010",
            }

            X   = derive_features(sample)

            # Cast to float
            for col in X.columns:
                try:
                    X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
                except Exception:
                    pass

            pd_val = float(model.predict_proba(X)[0])
            binary = int(model.predict(X)[0])

            if not (0 <= pd_val <= 1):
                errors.append(f"predict_proba out of range: {pd_val}")
            else:
                log(f"  ✓ Inference OK — PD={pd_val:.2%}  binary={binary}")

        except Exception as e:
            errors.append(f"Model inference failed: {e}")
            log(f"  ✗ Model inference failed: {e}")

    # ── Summary ───────────────────────────────────────────────────
    log(f"\n{'='*60}")
    if errors:
        log(f"  FAILED — {len(errors)} error(s):")
        for e in errors:
            log(f"    ✗ {e}")
        if warnings:
            log(f"  {len(warnings)} warning(s):")
            for w in warnings:
                log(f"    ⚠ {w}")
        log(f"{'='*60}\n")
        return False
    else:
        log(f"  ALL CHECKS PASSED ✓")
        if warnings:
            log(f"  {len(warnings)} warning(s):")
            for w in warnings:
                log(f"    ⚠ {w}")
        log(f"{'='*60}\n")
        return True


if __name__ == "__main__":
    # Default: look for artefacts/ relative to project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    art_dir = os.path.join(project_root, "artefacts")

    if len(sys.argv) > 1:
        art_dir = sys.argv[1]

    ok = validate_artefacts(art_dir, verbose=True)
    sys.exit(0 if ok else 1)
