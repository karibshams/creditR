"""Model monitoring: PSI drift, model metrics, calibration, and fairness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np

from src.config import DB_PATH, MATURITY_CUTOFF_DATE, MODELS_DIR
from src.features import APP_ALL_FEATURES, load_application_dataset, time_based_split
from src.metrics import compute_psi


def load_registry(models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Load model_registry.json."""
    with open(Path(models_dir) / "model_registry.json", "r", encoding="utf-8") as f:
        return json.load(f)


def compute_monitoring_drift(
    db_path: Path = DB_PATH,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Compute PSI between baseline training cohort and recent immature cohort."""
    models_dir = Path(models_dir)
    baseline_pd = np.load(models_dir / "baseline_train_pd.npy")
    lgbm_pipe = joblib.load(models_dir / "app_model_lgbm.joblib")

    all_df = load_application_dataset(db_path=db_path, mature_only=False)
    train_ref, _ = time_based_split(all_df[all_df["is_mature_6m"] == 1], cutoff_date="2025-03-01")
    recent_df = all_df[all_df["origination_date"] > MATURITY_CUTOFF_DATE].copy()

    recent_pd = lgbm_pipe.predict_proba(recent_df[APP_ALL_FEATURES])[:, 1]
    pd_psi = compute_psi(baseline_pd, recent_pd, bins=10)

    feature_psi = {}
    for feat in ["monthly_income_bdt", "installment_to_income_ratio", "mfs_monthly_inflow_bdt", "down_payment_pct"]:
        feature_psi[feat] = compute_psi(
            train_ref[feat].to_numpy(dtype=float),
            recent_df[feat].to_numpy(dtype=float),
            bins=10,
        )

    return {
        "pd_psi": pd_psi,
        "feature_psi": feature_psi,
        "baseline_mean_pd": round(float(np.mean(baseline_pd)), 4),
        "recent_mean_pd": round(float(np.mean(recent_pd)), 4),
        "recent_count": int(len(recent_df)),
    }
