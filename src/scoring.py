"""Applicant scoring, credit decisioning, offer generation, and sample profiles."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd

from src.config import DEFAULT_PD_CUTOFF, MODELS_DIR, REVIEW_PD_CUTOFF
from src.features import APP_ALL_FEATURES
from src.train import explain_single_applicant


@lru_cache(maxsize=2)
def load_app_model(models_dir: Path = MODELS_DIR):
    """Load cached active LightGBM application credit model."""
    return joblib.load(Path(models_dir) / "app_model_lgbm.joblib")


def make_credit_decision(
    pd_score: float,
    phone_price_bdt: float,
    down_payment_pct: float,
    tenor_months: int,
    approve_cutoff: float = DEFAULT_PD_CUTOFF,
    review_cutoff: float = REVIEW_PD_CUTOFF,
) -> Dict[str, Any]:
    """Map PD to Approve / Manual Review / Reject and compute recommended offer."""
    if pd_score <= approve_cutoff:
        decision = "Approve"
        rec_down = down_payment_pct
        rec_tenor = tenor_months
        interest_rate = 0.24
    elif pd_score <= review_cutoff:
        decision = "Manual Review"
        rec_down = max(down_payment_pct, 0.30)
        rec_tenor = min(tenor_months, 9)
        interest_rate = 0.27
    else:
        decision = "Reject"
        rec_down = 0.0
        rec_tenor = 0
        interest_rate = 0.0

    principal = round(phone_price_bdt * (1.0 - rec_down), 0) if decision != "Reject" else 0.0
    if rec_tenor > 0:
        total_payable = principal * (1.0 + interest_rate * (rec_tenor / 12.0))
        monthly_emi = round(total_payable / rec_tenor, 0)
    else:
        monthly_emi = 0.0

    return {
        "decision": decision,
        "pd": round(float(pd_score), 4),
        "recommended_down_payment_pct": round(rec_down, 2),
        "recommended_principal_bdt": float(principal),
        "recommended_tenor_months": int(rec_tenor),
        "recommended_interest_annual": interest_rate,
        "recommended_monthly_emi_bdt": float(monthly_emi),
    }


def score_applicant(
    applicant: Dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Score a single applicant dict and return PD, decision, offer, and SHAP reasons."""
    df = pd.DataFrame([applicant])
    # Derived fields if caller updated price/down/income
    if "principal_bdt" not in df or df["principal_bdt"].isna().any():
        df["principal_bdt"] = df["phone_price_bdt"] * (1.0 - df["down_payment_pct"])
    if "monthly_installment_bdt" not in df or df["monthly_installment_bdt"].isna().any():
        total = df["principal_bdt"] * (1.0 + df["interest_rate_annual"] * (df["tenor_months"] / 12.0))
        df["monthly_installment_bdt"] = total / df["tenor_months"]
    df["installment_to_income_ratio"] = (
        df["monthly_installment_bdt"] / df["monthly_income_bdt"].clip(lower=1.0)
    ).round(4)

    model = load_app_model(models_dir)
    pd_score = float(model.predict_proba(df[APP_ALL_FEATURES])[:, 1][0])

    offer = make_credit_decision(
        pd_score=pd_score,
        phone_price_bdt=float(df["phone_price_bdt"].iloc[0]),
        down_payment_pct=float(df["down_payment_pct"].iloc[0]),
        tenor_months=int(df["tenor_months"].iloc[0]),
    )
    shap_reasons = explain_single_applicant(model, df, APP_ALL_FEATURES, top_k=6)
    return {
        **offer,
        "shap_reasons": shap_reasons,
        "installment_to_income_ratio": float(df["installment_to_income_ratio"].iloc[0]),
    }


def get_sample_applicants() -> List[Dict[str, Any]]:
    """Return 3 realistic synthetic sample applicants (Low, Borderline, High risk)."""
    return [
        {
            "label": "Low Risk — Dhaka Salaried",
            "age": 31,
            "district": "Dhaka",
            "area_type": "Urban",
            "occupation": "Salaried Private",
            "monthly_income_bdt": 38000.0,
            "existing_mfs_loans": 0,
            "retailer_tier": "Tier-A",
            "shop_tenure_months": 48,
            "phone_brand": "Samsung",
            "phone_price_bdt": 24000.0,
            "down_payment_pct": 0.30,
            "tenor_months": 6,
            "interest_rate_annual": 0.24,
            "sim_tenure_months": 64,
            "mfs_active_months": 42,
            "mfs_monthly_inflow_bdt": 41000.0,
            "mfs_tx_count_30d": 32,
            "mfs_balance_volatility": 0.28,
            "topup_regularity_score": 0.88,
            "utility_bill_paid_mfs": 1,
            "device_app_diversity": 22,
        },
        {
            "label": "Borderline — Gazipur Ride/Delivery",
            "age": 26,
            "district": "Gazipur",
            "area_type": "Semi-Urban",
            "occupation": "Ride/Delivery",
            "monthly_income_bdt": 21000.0,
            "existing_mfs_loans": 1,
            "retailer_tier": "Tier-B",
            "shop_tenure_months": 18,
            "phone_brand": "Xiaomi",
            "phone_price_bdt": 22000.0,
            "down_payment_pct": 0.20,
            "tenor_months": 9,
            "interest_rate_annual": 0.26,
            "sim_tenure_months": 24,
            "mfs_active_months": 16,
            "mfs_monthly_inflow_bdt": 19500.0,
            "mfs_tx_count_30d": 15,
            "mfs_balance_volatility": 0.62,
            "topup_regularity_score": 0.55,
            "utility_bill_paid_mfs": 0,
            "device_app_diversity": 14,
        },
        {
            "label": "High Risk — Rural New SIM & Tier-C",
            "age": 21,
            "district": "Rangpur",
            "area_type": "Rural",
            "occupation": "Garment Worker",
            "monthly_income_bdt": 13500.0,
            "existing_mfs_loans": 3,
            "retailer_tier": "Tier-C",
            "shop_tenure_months": 5,
            "phone_brand": "Vivo",
            "phone_price_bdt": 28000.0,
            "down_payment_pct": 0.15,
            "tenor_months": 12,
            "interest_rate_annual": 0.29,
            "sim_tenure_months": 5,
            "mfs_active_months": 3,
            "mfs_monthly_inflow_bdt": 9000.0,
            "mfs_tx_count_30d": 5,
            "mfs_balance_volatility": 1.15,
            "topup_regularity_score": 0.22,
            "utility_bill_paid_mfs": 0,
            "device_app_diversity": 6,
        },
    ]
