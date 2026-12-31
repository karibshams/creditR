"""Portfolio cutoff & unit-economics simulator (Expected Loss, costs, recovery, profit)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DB_PATH,
    DEFAULT_FUNDING_COST_ANNUAL,
    DEFAULT_LGD,
    DEFAULT_OPERATING_COST_BDT,
    MODELS_DIR,
)
from src.features import APP_ALL_FEATURES, load_application_dataset, time_based_split


def load_simulation_cohort(
    db_path: Path = DB_PATH,
    models_dir: Path = MODELS_DIR,
) -> pd.DataFrame:
    """Load OOT mature test cohort with predicted PD for simulation."""
    df = load_application_dataset(db_path=db_path, mature_only=True)
    _, test_df = time_based_split(df, cutoff_date="2025-03-01")
    model = joblib.load(Path(models_dir) / "app_model_lgbm.joblib")
    test_df = test_df.copy()
    test_df["pd_pred"] = model.predict_proba(test_df[APP_ALL_FEATURES])[:, 1]
    return test_df


def simulate_cutoff_economics(
    cohort_df: pd.DataFrame,
    pd_cutoff: float,
    lgd: float = DEFAULT_LGD,
    funding_rate_annual: float = DEFAULT_FUNDING_COST_ANNUAL,
    operating_cost_bdt: float = DEFAULT_OPERATING_COST_BDT,
) -> Dict[str, Any]:
    """Simulate expected loss (PD*LGD*EAD), recovery, costs, and net profit at pd_cutoff."""
    approved = cohort_df[cohort_df["pd_pred"] <= pd_cutoff]
    n_total = len(cohort_df)
    n_approved = len(approved)
    approval_rate = n_approved / max(n_total, 1)

    if n_approved == 0:
        return {
            "pd_cutoff": round(pd_cutoff, 3),
            "n_approved": 0,
            "approval_rate_pct": 0.0,
            "total_ead_bdt": 0.0,
            "expected_loss_bdt": 0.0,
            "gross_default_loss_bdt": 0.0,
            "recovery_bdt": 0.0,
            "interest_revenue_bdt": 0.0,
            "funding_cost_bdt": 0.0,
            "operating_cost_bdt": 0.0,
            "net_profit_bdt": 0.0,
            "realized_default_rate_pct": 0.0,
        }

    ead = approved["principal_bdt"].to_numpy(dtype=float)
    pd_arr = approved["pd_pred"].to_numpy(dtype=float)
    y_true = approved["default_60dpd_6m"].to_numpy(dtype=float)
    tenor_yrs = approved["tenor_months"].to_numpy(dtype=float) / 12.0
    rate = approved["interest_rate_annual"].to_numpy(dtype=float)

    expected_loss = float(np.sum(pd_arr * lgd * ead))
    gross_default_loss = float(np.sum(y_true * ead))
    recovery_rate = 1.0 - lgd
    recovery = float(np.sum(y_true * ead * recovery_rate))
    net_realized_loss = gross_default_loss - recovery

    interest_revenue = float(np.sum((1.0 - y_true) * ead * rate * tenor_yrs))
    funding_cost = float(np.sum(ead * funding_rate_annual * tenor_yrs))
    operating_cost = float(n_approved * operating_cost_bdt)
    net_profit = interest_revenue - net_realized_loss - funding_cost - operating_cost

    return {
        "pd_cutoff": round(pd_cutoff, 3),
        "n_approved": int(n_approved),
        "approval_rate_pct": round(approval_rate * 100, 2),
        "total_ead_bdt": round(float(np.sum(ead)), 0),
        "expected_loss_bdt": round(expected_loss, 0),
        "gross_default_loss_bdt": round(gross_default_loss, 0),
        "recovery_bdt": round(recovery, 0),
        "interest_revenue_bdt": round(interest_revenue, 0),
        "funding_cost_bdt": round(funding_cost, 0),
        "operating_cost_bdt": round(operating_cost, 0),
        "net_profit_bdt": round(net_profit, 0),
        "realized_default_rate_pct": round(float(np.mean(y_true)) * 100, 2),
    }


def simulate_cutoff_curve(
    cohort_df: pd.DataFrame,
    lgd: float = DEFAULT_LGD,
    funding_rate_annual: float = DEFAULT_FUNDING_COST_ANNUAL,
    operating_cost_bdt: float = DEFAULT_OPERATING_COST_BDT,
) -> List[Dict[str, Any]]:
    """Evaluate economics across a grid of PD cutoffs for plotting."""
    cutoffs = np.round(np.linspace(0.06, 0.40, 18), 3)
    return [
        simulate_cutoff_economics(
            cohort_df,
            pd_cutoff=float(c),
            lgd=lgd,
            funding_rate_annual=funding_rate_annual,
            operating_cost_bdt=operating_cost_bdt,
        )
        for c in cutoffs
    ]
