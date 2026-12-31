"""Feature engineering for Application Credit Risk & Early Warning (no leakage, no gender)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import DB_PATH, EW_OBS_DATE, SNAPSHOT_DATE
from src.db import query_df

# Strictly application-time features. Gender is NEVER included.
APP_NUMERIC_FEATURES: List[str] = [
    "age",
    "monthly_income_bdt",
    "existing_mfs_loans",
    "shop_tenure_months",
    "phone_price_bdt",
    "down_payment_pct",
    "principal_bdt",
    "tenor_months",
    "interest_rate_annual",
    "monthly_installment_bdt",
    "installment_to_income_ratio",
    "sim_tenure_months",
    "mfs_active_months",
    "mfs_monthly_inflow_bdt",
    "mfs_tx_count_30d",
    "mfs_balance_volatility",
    "topup_regularity_score",
    "utility_bill_paid_mfs",
    "device_app_diversity",
]

APP_CATEGORICAL_FEATURES: List[str] = [
    "district",
    "area_type",
    "occupation",
    "retailer_tier",
    "phone_brand",
]

APP_ALL_FEATURES: List[str] = APP_NUMERIC_FEATURES + APP_CATEGORICAL_FEATURES

EW_NUMERIC_FEATURES: List[str] = APP_NUMERIC_FEATURES + [
    "cycles_elapsed",
    "hist_max_dpd",
    "hist_last_dpd",
    "hist_late_cycles",
    "hist_missed_cycles",
    "hist_paid_ratio",
]

EW_CATEGORICAL_FEATURES: List[str] = APP_CATEGORICAL_FEATURES
EW_ALL_FEATURES: List[str] = EW_NUMERIC_FEATURES + EW_CATEGORICAL_FEATURES


def load_application_dataset(
    db_path: Path = DB_PATH,
    mature_only: bool = True,
) -> pd.DataFrame:
    """Load joined application-level dataset from SQLite."""
    where_clause = "WHERE l.is_mature_6m = 1" if mature_only else ""
    sql = f"""
        SELECT
            l.loan_id,
            l.customer_id,
            l.retailer_id,
            l.origination_date,
            l.phone_brand,
            l.phone_price_bdt,
            l.down_payment_pct,
            l.principal_bdt,
            l.tenor_months,
            l.interest_rate_annual,
            l.monthly_installment_bdt,
            l.installment_to_income_ratio,
            l.is_mature_6m,
            l.default_60dpd_6m,
            c.age,
            c.gender,
            c.district,
            c.area_type,
            c.occupation,
            c.monthly_income_bdt,
            c.existing_mfs_loans,
            r.shop_tenure_months,
            r.retailer_tier,
            a.sim_tenure_months,
            a.mfs_active_months,
            a.mfs_monthly_inflow_bdt,
            a.mfs_tx_count_30d,
            a.mfs_balance_volatility,
            a.topup_regularity_score,
            a.utility_bill_paid_mfs,
            a.device_app_diversity
        FROM loans l
        JOIN customers c ON l.customer_id = c.customer_id
        JOIN retailers r ON l.retailer_id = r.retailer_id
        JOIN alternative_data a ON l.loan_id = a.loan_id
        {where_clause}
        ORDER BY l.origination_date, l.loan_id
    """
    df = query_df(sql, db_path=db_path)
    return df


def load_early_warning_dataset(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Build Early Warning dataset without temporal leakage.

    Observation point: EW_OBS_DATE (2025-12-01).
    Population: active loans with hist_last_dpd < 30 as of EW_OBS_DATE.
    Target: reaches 30+ DPD in (EW_OBS_DATE, SNAPSHOT_DATE].
    """
    app_df = load_application_dataset(db_path=db_path, mature_only=False)

    hist_sql = """
        SELECT
            loan_id,
            COUNT(*) AS cycles_elapsed,
            MAX(dpd_at_cycle) AS hist_max_dpd,
            MAX(CASE WHEN due_date <= ? THEN dpd_at_cycle ELSE 0 END) AS _tmp,
            SUM(CASE WHEN dpd_at_cycle > 0 THEN 1 ELSE 0 END) AS hist_late_cycles,
            SUM(CASE WHEN amount_paid_bdt = 0 THEN 1 ELSE 0 END) AS hist_missed_cycles,
            SUM(amount_paid_bdt) * 1.0 / NULLIF(SUM(amount_due_bdt), 0) AS hist_paid_ratio
        FROM repayments
        WHERE due_date <= ?
        GROUP BY loan_id
    """
    hist_df = query_df(hist_sql, params=(EW_OBS_DATE, EW_OBS_DATE), db_path=db_path).drop(columns=["_tmp"])

    last_sql = """
        SELECT r1.loan_id, r1.dpd_at_cycle AS hist_last_dpd
        FROM repayments r1
        JOIN (
            SELECT loan_id, MAX(installment_no) AS max_inst
            FROM repayments
            WHERE due_date <= ?
            GROUP BY loan_id
        ) r2 ON r1.loan_id = r2.loan_id AND r1.installment_no = r2.max_inst
    """
    last_df = query_df(last_sql, params=(EW_OBS_DATE,), db_path=db_path)

    fut_sql = """
        SELECT
            loan_id,
            MAX(CASE WHEN dpd_at_cycle >= 30 THEN 1 ELSE 0 END) AS ew_30dpd_next_30d
        FROM repayments
        WHERE due_date > ? AND due_date <= ?
        GROUP BY loan_id
    """
    fut_df = query_df(fut_sql, params=(EW_OBS_DATE, SNAPSHOT_DATE), db_path=db_path)

    merged = (
        app_df.merge(hist_df, on="loan_id", how="inner")
        .merge(last_df, on="loan_id", how="inner")
        .merge(fut_df, on="loan_id", how="inner")
    )
    # Only loans currently under 30 DPD at observation date
    merged = merged[merged["hist_last_dpd"] < 30].copy()
    merged["hist_paid_ratio"] = merged["hist_paid_ratio"].fillna(1.0).clip(0.0, 1.0)
    return merged.reset_index(drop=True)


def time_based_split(
    df: pd.DataFrame,
    cutoff_date: str = "2025-03-01",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame strictly by origination_date (no random shuffling)."""
    train_df = df[df["origination_date"] < cutoff_date].copy()
    test_df = df[df["origination_date"] >= cutoff_date].copy()
    return train_df, test_df
