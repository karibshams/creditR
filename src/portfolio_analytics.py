"""SQLite-backed portfolio analytics queries for the Portfolio dashboard page."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import DB_PATH, SNAPSHOT_DATE
from src.db import query_df


def get_portfolio_kpis(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Return high-level portfolio KPIs from SQLite."""
    sql = """
        SELECT
            COUNT(*) AS total_loans,
            SUM(principal_bdt) AS total_principal_bdt,
            AVG(phone_price_bdt) AS avg_phone_price_bdt,
            AVG(down_payment_pct) AS avg_down_payment_pct,
            SUM(CASE WHEN is_mature_6m = 1 THEN 1 ELSE 0 END) AS mature_loans,
            AVG(CASE WHEN is_mature_6m = 1 THEN default_60dpd_6m ELSE NULL END) AS mature_default_rate
        FROM loans
    """
    row = query_df(sql, db_path=db_path).iloc[0]
    return {
        "total_loans": int(row["total_loans"]),
        "total_principal_bdt": float(row["total_principal_bdt"]),
        "avg_phone_price_bdt": round(float(row["avg_phone_price_bdt"]), 0),
        "avg_down_payment_pct": round(float(row["avg_down_payment_pct"]) * 100, 1),
        "mature_loans": int(row["mature_loans"]),
        "mature_default_rate_pct": round(float(row["mature_default_rate"]) * 100, 2),
    }


def get_dpd_distribution(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return latest DPD bucket distribution across all loans as of SNAPSHOT_DATE."""
    sql = """
        WITH latest_rep AS (
            SELECT r1.loan_id, r1.dpd_at_cycle
            FROM repayments r1
            JOIN (
                SELECT loan_id, MAX(installment_no) AS max_inst
                FROM repayments
                WHERE due_date <= ?
                GROUP BY loan_id
            ) r2 ON r1.loan_id = r2.loan_id AND r1.installment_no = r2.max_inst
        )
        SELECT
            CASE
                WHEN COALESCE(lr.dpd_at_cycle, 0) = 0 THEN '0 DPD (Current)'
                WHEN lr.dpd_at_cycle BETWEEN 1 AND 29 THEN '1-29 DPD'
                WHEN lr.dpd_at_cycle BETWEEN 30 AND 59 THEN '30-59 DPD'
                ELSE '60+ DPD'
            END AS dpd_bucket,
            COUNT(*) AS loan_count
        FROM loans l
        LEFT JOIN latest_rep lr ON l.loan_id = lr.loan_id
        GROUP BY dpd_bucket
    """
    return query_df(sql, params=(SNAPSHOT_DATE,), db_path=db_path)


def get_vintage_default_rates(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return monthly origination volume and mature 60+ DPD default rate."""
    sql = """
        SELECT
            SUBSTR(origination_date, 1, 7) AS vintage_month,
            COUNT(*) AS total_loans,
            SUM(CASE WHEN is_mature_6m = 1 THEN 1 ELSE 0 END) AS mature_loans,
            ROUND(AVG(CASE WHEN is_mature_6m = 1 THEN default_60dpd_6m ELSE NULL END) * 100, 2) AS default_rate_pct
        FROM loans
        GROUP BY vintage_month
        ORDER BY vintage_month
    """
    return query_df(sql, db_path=db_path)


def get_retailer_risk_summary(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return default rate and volume by retailer tier."""
    sql = """
        SELECT
            r.retailer_tier,
            COUNT(DISTINCT r.retailer_id) AS retailer_count,
            COUNT(l.loan_id) AS total_loans,
            ROUND(AVG(CASE WHEN l.is_mature_6m = 1 THEN l.default_60dpd_6m ELSE NULL END) * 100, 2) AS default_rate_pct,
            ROUND(AVG(l.phone_price_bdt), 0) AS avg_phone_price_bdt
        FROM loans l
        JOIN retailers r ON l.retailer_id = r.retailer_id
        GROUP BY r.retailer_tier
        ORDER BY r.retailer_tier
    """
    return query_df(sql, db_path=db_path)


def get_top_risky_retailers(db_path: Path = DB_PATH, limit: int = 12) -> pd.DataFrame:
    """Return highest-default mature retailers with at least 50 mature loans."""
    sql = """
        SELECT
            r.retailer_id,
            r.district,
            r.retailer_tier,
            COUNT(l.loan_id) AS mature_loans,
            ROUND(AVG(l.default_60dpd_6m) * 100, 2) AS default_rate_pct
        FROM loans l
        JOIN retailers r ON l.retailer_id = r.retailer_id
        WHERE l.is_mature_6m = 1
        GROUP BY r.retailer_id, r.district, r.retailer_tier
        HAVING COUNT(l.loan_id) >= 50
        ORDER BY default_rate_pct DESC
        LIMIT ?
    """
    return query_df(sql, params=(limit,), db_path=db_path)
