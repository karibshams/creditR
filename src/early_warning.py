"""Early warning scoring for active loans currently under 30 DPD."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd

from src.config import DB_PATH, MODELS_DIR
from src.features import EW_ALL_FEATURES, load_early_warning_dataset


def get_early_warning_watchlist(
    db_path: Path = DB_PATH,
    models_dir: Path = MODELS_DIR,
    risk_threshold: float = 0.25,
    limit: int = 200,
) -> Tuple[pd.DataFrame, dict]:
    """Score active <30 DPD loans and return risky watchlist + summary KPIs."""
    df = load_early_warning_dataset(db_path=db_path)
    ew_model = joblib.load(Path(models_dir) / "ew_model_lgbm.joblib")
    df["ew_risk_prob"] = ew_model.predict_proba(df[EW_ALL_FEATURES])[:, 1]

    high_risk = df[df["ew_risk_prob"] >= risk_threshold].copy()
    summary = {
        "total_active_under_30dpd": int(len(df)),
        "flagged_high_risk": int(len(high_risk)),
        "flagged_pct": round(float(len(high_risk) / max(len(df), 1)) * 100, 2),
        "exposed_principal_bdt": float(high_risk["principal_bdt"].sum()),
    }

    cols = [
        "loan_id",
        "customer_id",
        "district",
        "retailer_id",
        "retailer_tier",
        "principal_bdt",
        "hist_last_dpd",
        "hist_late_cycles",
        "hist_paid_ratio",
        "ew_risk_prob",
    ]
    watchlist = (
        high_risk[cols]
        .sort_values("ew_risk_prob", ascending=False)
        .head(limit)
        .reset_index(drop=True)
    )
    return watchlist, summary
