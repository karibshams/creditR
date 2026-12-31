"""Model training, evaluation, SHAP explainability, and registry persistence."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DB_PATH, DEFAULT_PD_CUTOFF, MODELS_DIR
from src.features import (
    APP_ALL_FEATURES,
    APP_CATEGORICAL_FEATURES,
    APP_NUMERIC_FEATURES,
    EW_ALL_FEATURES,
    EW_CATEGORICAL_FEATURES,
    EW_NUMERIC_FEATURES,
    load_application_dataset,
    load_early_warning_dataset,
    time_based_split,
)
from src.metrics import (
    compute_binary_metrics,
    compute_calibration_bins,
    compute_fairness_table,
)

logger = logging.getLogger(__name__)


def _build_preprocessor(
    num_cols: List[str],
    cat_cols: List[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def build_lr_pipeline(
    num_cols: List[str] = APP_NUMERIC_FEATURES,
    cat_cols: List[str] = APP_CATEGORICAL_FEATURES,
) -> Pipeline:
    """Create Logistic Regression pipeline."""
    return Pipeline([
        ("prep", _build_preprocessor(num_cols, cat_cols, scale_numeric=True)),
        ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42)),
    ])


def build_lgbm_pipeline(
    num_cols: List[str] = APP_NUMERIC_FEATURES,
    cat_cols: List[str] = APP_CATEGORICAL_FEATURES,
) -> Pipeline:
    """Create LightGBM pipeline."""
    return Pipeline([
        ("prep", _build_preprocessor(num_cols, cat_cols, scale_numeric=False)),
        (
            "clf",
            LGBMClassifier(
                n_estimators=250,
                learning_rate=0.04,
                max_depth=5,
                num_leaves=23,
                reg_alpha=1.0,
                reg_lambda=2.0,
                subsample_for_bin=50000,
                colsample_bytree=0.85,
                subsample=0.85,
                min_child_samples=50,
                random_state=42,
                verbose=-1,
            ),
        ),
    ])


def compute_shap_summary(
    lgbm_pipeline: Pipeline,
    X_sample: pd.DataFrame,
    raw_feature_names: List[str] = APP_ALL_FEATURES,
) -> Dict[str, Any]:
    """Compute global SHAP feature importance aggregated back to raw feature names."""
    prep = lgbm_pipeline.named_steps["prep"]
    clf = lgbm_pipeline.named_steps["clf"]
    X_enc = prep.transform(X_sample)
    enc_names = list(prep.get_feature_names_out())

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_enc)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    mean_abs = np.abs(shap_vals).mean(axis=0)
    # Aggregate one-hot encoded columns back to original feature name
    agg: Dict[str, float] = {f: 0.0 for f in raw_feature_names}
    for col_name, val in zip(enc_names, mean_abs):
        clean = col_name.split("__", 1)[-1]
        matched = next((f for f in raw_feature_names if clean == f or clean.startswith(f + "_")), clean)
        agg[matched] = agg.get(matched, 0.0) + float(val)

    ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "global_importance": [
            {"feature": k, "mean_abs_shap": round(v, 5)} for k, v in ranked
        ]
    }


def explain_single_applicant(
    lgbm_pipeline: Pipeline,
    applicant_df: pd.DataFrame,
    raw_feature_names: List[str] = APP_ALL_FEATURES,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """Return top_k local SHAP reasons for a single applicant row."""
    prep = lgbm_pipeline.named_steps["prep"]
    clf = lgbm_pipeline.named_steps["clf"]
    X_enc = prep.transform(applicant_df[raw_feature_names])
    enc_names = list(prep.get_feature_names_out())

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_enc)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    row_shap = shap_vals[0]

    agg: Dict[str, float] = {}
    for col_name, val in zip(enc_names, row_shap):
        clean = col_name.split("__", 1)[-1]
        matched = next((f for f in raw_feature_names if clean == f or clean.startswith(f + "_")), clean)
        agg[matched] = agg.get(matched, 0.0) + float(val)

    ranked = sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    return [
        {
            "feature": feat,
            "value": applicant_df[feat].iloc[0],
            "shap_impact": round(val, 4),
            "direction": "increases_risk" if val > 0 else "reduces_risk",
        }
        for feat, val in ranked
    ]


def train_and_evaluate_all(
    db_path: Path = DB_PATH,
    models_dir: Path = MODELS_DIR,
    version: str = "v1.0.0",
) -> Dict[str, Any]:
    """Train Application (LR & LGBM) and Early Warning (LGBM) models, evaluate & save."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Application Credit Risk
    app_df = load_application_dataset(db_path=db_path, mature_only=True)
    assert "gender" not in APP_ALL_FEATURES, "Gender must NEVER be used as an ML feature"
    train_df, test_df = time_based_split(app_df, cutoff_date="2025-03-01")

    X_train, y_train = train_df[APP_ALL_FEATURES], train_df["default_60dpd_6m"].astype(int)
    X_test, y_test = test_df[APP_ALL_FEATURES], test_df["default_60dpd_6m"].astype(int)

    lr_pipe = build_lr_pipeline()
    lr_pipe.fit(X_train, y_train)
    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    lr_metrics = compute_binary_metrics(y_test, lr_probs)

    lgbm_pipe = build_lgbm_pipeline()
    lgbm_pipe.fit(X_train, y_train)
    lgbm_probs = lgbm_pipe.predict_proba(X_test)[:, 1]
    lgbm_metrics = compute_binary_metrics(y_test, lgbm_probs)
    lgbm_cal = compute_calibration_bins(y_test, lgbm_probs, n_bins=10)

    test_eval = test_df[["district", "gender", "default_60dpd_6m"]].copy()
    test_eval["pd_lgbm"] = lgbm_probs
    fairness_gender = compute_fairness_table(
        test_eval, "gender", "default_60dpd_6m", "pd_lgbm", cutoff=DEFAULT_PD_CUTOFF
    )
    fairness_district = compute_fairness_table(
        test_eval, "district", "default_60dpd_6m", "pd_lgbm", cutoff=DEFAULT_PD_CUTOFF
    )

    shap_sample = X_test.sample(n=min(1500, len(X_test)), random_state=42)
    shap_summary = compute_shap_summary(lgbm_pipe, shap_sample, APP_ALL_FEATURES)

    # Save baseline PD sample for PSI monitoring
    train_probs = lgbm_pipe.predict_proba(X_train)[:, 1]

    # 2. Early Warning Model
    ew_df = load_early_warning_dataset(db_path=db_path)
    ew_train, ew_test = time_based_split(ew_df, cutoff_date="2025-07-01")
    ew_pipe = build_lgbm_pipeline(num_cols=EW_NUMERIC_FEATURES, cat_cols=EW_CATEGORICAL_FEATURES)
    ew_pipe.fit(ew_train[EW_ALL_FEATURES], ew_train["ew_30dpd_next_30d"].astype(int))
    ew_probs = ew_pipe.predict_proba(ew_test[EW_ALL_FEATURES])[:, 1]
    ew_metrics = compute_binary_metrics(ew_test["ew_30dpd_next_30d"].astype(int), ew_probs)

    # Persist artifacts
    joblib.dump(lr_pipe, models_dir / "app_model_lr.joblib")
    joblib.dump(lgbm_pipe, models_dir / "app_model_lgbm.joblib")
    joblib.dump(ew_pipe, models_dir / "ew_model_lgbm.joblib")
    np.save(models_dir / "baseline_train_pd.npy", train_probs.astype(np.float32))

    registry: Dict[str, Any] = {
        "active_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": {
            "method": "time_based",
            "app_cutoff_date": "2025-03-01",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "ew_cutoff_date": "2025-07-01",
            "ew_train_rows": int(len(ew_train)),
            "ew_test_rows": int(len(ew_test)),
        },
        "application_models": {
            "logistic_regression": lr_metrics,
            "lightgbm": lgbm_metrics,
        },
        "early_warning_model": {
            "lightgbm": ew_metrics,
        },
        "calibration_bins": lgbm_cal,
        "shap_global_importance": shap_summary["global_importance"],
        "fairness": {
            "cutoff": DEFAULT_PD_CUTOFF,
            "by_gender": fairness_gender,
            "by_district": fairness_district,
        },
        "history": [
            {
                "version": version,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "lgbm_roc_auc": lgbm_metrics["roc_auc"],
                "lr_roc_auc": lr_metrics["roc_auc"],
                "action": "initial_train",
            }
        ],
    }

    with open(models_dir / "model_registry.json", "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    logger.info("Application LR metrics: %s", lr_metrics)
    logger.info("Application LGBM metrics: %s", lgbm_metrics)
    logger.info("Early Warning LGBM metrics: %s", ew_metrics)
    return registry


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_and_evaluate_all()
