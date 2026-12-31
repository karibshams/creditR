"""Tests for Phase 2: ML pipeline, no leakage, fairness, and SHAP."""

import json

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.features import (
    APP_ALL_FEATURES,
    EW_ALL_FEATURES,
    load_application_dataset,
    time_based_split,
)
from src.metrics import compute_ks, compute_psi
from src.train import explain_single_applicant


def test_no_gender_or_leakage_in_features():
    assert "gender" not in APP_ALL_FEATURES
    assert "gender" not in EW_ALL_FEATURES
    assert "default_60dpd_6m" not in APP_ALL_FEATURES
    assert "ew_30dpd_next_30d" not in EW_ALL_FEATURES


def test_time_based_split_ordering():
    df = load_application_dataset(mature_only=True)
    train_df, test_df = time_based_split(df, cutoff_date="2025-03-01")
    assert len(train_df) > 0 and len(test_df) > 0
    assert train_df["origination_date"].max() < "2025-03-01"
    assert test_df["origination_date"].min() >= "2025-03-01"


def test_saved_models_and_registry_metrics():
    reg_path = MODELS_DIR / "model_registry.json"
    assert reg_path.exists()
    reg = json.loads(reg_path.read_text(encoding="utf-8"))

    lr_m = reg["application_models"]["logistic_regression"]
    lgbm_m = reg["application_models"]["lightgbm"]
    ew_m = reg["early_warning_model"]["lightgbm"]

    assert lr_m["roc_auc"] > 0.65
    assert lgbm_m["roc_auc"] > 0.65
    assert lgbm_m["ks"] > 0.20
    assert ew_m["roc_auc"] > 0.70

    assert len(reg["fairness"]["by_gender"]) == 2
    assert len(reg["fairness"]["by_district"]) == 12
    assert len(reg["shap_global_importance"]) == len(APP_ALL_FEATURES)


def test_single_applicant_shap_explanation():
    lgbm_pipe = joblib.load(MODELS_DIR / "app_model_lgbm.joblib")
    df = load_application_dataset(mature_only=True).head(1)
    reasons = explain_single_applicant(lgbm_pipe, df, top_k=5)
    assert len(reasons) == 5
    assert all("feature" in r and "shap_impact" in r for r in reasons)


def test_ks_and_psi_helpers():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert compute_ks(y, p) == 1.0
    assert compute_psi(p, p) == 0.0
