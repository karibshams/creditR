"""Incremental data ingestion, validation, retraining, and safe model promotion."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.config import DB_PATH, INCOMING_DIR, MODELS_DIR
from src.features import APP_ALL_FEATURES, load_application_dataset, time_based_split
from src.metrics import compute_binary_metrics
from src.train import build_lgbm_pipeline

logger = logging.getLogger(__name__)

REQUIRED_INCOMING_COLS = set(APP_ALL_FEATURES) | {"origination_date", "default_60dpd_6m"}


def list_incoming_files(incoming_dir: Path = INCOMING_DIR) -> List[Path]:
    """Return sorted list of .parquet and .csv files in data/incoming/."""
    incoming_dir = Path(incoming_dir)
    if not incoming_dir.exists():
        return []
    files = list(incoming_dir.glob("*.parquet")) + list(incoming_dir.glob("*.csv"))
    return sorted(files)


def validate_incoming_dataframe(df: pd.DataFrame) -> None:
    """Validate schema, target values, and absence of missing required columns."""
    missing = REQUIRED_INCOMING_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(df) < 50:
        raise ValueError(f"Incoming batch too small ({len(df)} rows; need >= 50)")
    if df["default_60dpd_6m"].isna().any():
        raise ValueError("Incoming labelled file contains null default_60dpd_6m targets")
    unique_targets = set(df["default_60dpd_6m"].astype(int).unique())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Invalid target values: {unique_targets}")


def run_incremental_update(
    incoming_dir: Path = INCOMING_DIR,
    db_path: Path = DB_PATH,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Validate incoming labelled data, retrain LGBM, and promote ONLY if AUC improves."""
    models_dir = Path(models_dir)
    files = list_incoming_files(incoming_dir)
    if not files:
        return {
            "status": "no_files",
            "message": "No .parquet or .csv files found in data/incoming/.",
            "promoted": False,
        }

    frames = []
    for f in files:
        part = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        validate_incoming_dataframe(part)
        frames.append(part)
    new_df = pd.concat(frames, ignore_index=True)

    base_df = load_application_dataset(db_path=db_path, mature_only=True)
    train_base, test_holdout = time_based_split(base_df, cutoff_date="2025-03-01")

    # Combine historical training data with new labelled batch
    combined_train = pd.concat(
        [train_base[APP_ALL_FEATURES + ["default_60dpd_6m"]], new_df[APP_ALL_FEATURES + ["default_60dpd_6m"]]],
        ignore_index=True,
    )

    current_model = joblib.load(models_dir / "app_model_lgbm.joblib")
    X_holdout = test_holdout[APP_ALL_FEATURES]
    y_holdout = test_holdout["default_60dpd_6m"].astype(int)
    current_auc = compute_binary_metrics(y_holdout, current_model.predict_proba(X_holdout)[:, 1])["roc_auc"]

    candidate_model = build_lgbm_pipeline()
    candidate_model.fit(combined_train[APP_ALL_FEATURES], combined_train["default_60dpd_6m"].astype(int))
    cand_metrics = compute_binary_metrics(y_holdout, candidate_model.predict_proba(X_holdout)[:, 1])
    new_auc = cand_metrics["roc_auc"]

    reg_path = models_dir / "model_registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8"))
    next_ver_num = len(registry.get("history", [])) + 1
    cand_version = f"v1.{next_ver_num}.0"

    promoted = new_auc > current_auc
    if promoted:
        joblib.dump(candidate_model, models_dir / "app_model_lgbm.joblib")
        registry["active_version"] = cand_version
        registry["application_models"]["lightgbm"] = cand_metrics

    registry.setdefault("history", []).append({
        "version": cand_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "lgbm_roc_auc": new_auc,
        "previous_roc_auc": current_auc,
        "incoming_rows": int(len(new_df)),
        "action": "promoted" if promoted else "rejected_not_better",
    })
    reg_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    return {
        "status": "promoted" if promoted else "kept_existing",
        "promoted": promoted,
        "version": cand_version,
        "previous_auc": current_auc,
        "candidate_auc": new_auc,
        "incoming_rows": int(len(new_df)),
        "files_processed": [f.name for f in files],
    }
