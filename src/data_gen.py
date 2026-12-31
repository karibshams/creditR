"""Seeded synthetic data generator for SahajScore (100,000 loans over 24 months).

All data is 100% SYNTHETIC, grounded in public Bangladesh smartphone-financing,
BBS ICT survey, BTRC, and Bangladesh Bank MFS statistics (documented in DATA.md).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    DATA_END_DATE,
    DATA_START_DATE,
    EW_OBS_DATE,
    MATURITY_CUTOFF_DATE,
    SNAPSHOT_DATE,
    SYNTHETIC_LABEL,
)

logger = logging.getLogger(__name__)

DISTRICTS = [
    "Dhaka", "Chattogram", "Gazipur", "Narayanganj", "Sylhet", "Rajshahi",
    "Khulna", "Rangpur", "Mymensingh", "Cumilla", "Bogura", "Barishal",
]
DISTRICT_WEIGHTS = [0.26, 0.14, 0.09, 0.07, 0.06, 0.06, 0.06, 0.06, 0.06, 0.06, 0.04, 0.04]
DISTRICT_RISK_ADJ = {
    "Dhaka": -0.10, "Chattogram": -0.05, "Gazipur": 0.00, "Narayanganj": 0.02,
    "Sylhet": -0.08, "Rajshahi": 0.05, "Khulna": 0.06, "Rangpur": 0.14,
    "Mymensingh": 0.10, "Cumilla": 0.03, "Bogura": 0.07, "Barishal": 0.12,
}

OCCUPATIONS = [
    "Small Business", "Garment Worker", "Ride/Delivery",
    "Salaried Private", "Freelancer/Student", "Agriculture",
]
OCCUPATION_WEIGHTS = [0.25, 0.22, 0.18, 0.17, 0.10, 0.08]
OCCUPATION_INCOME_LOC = {
    "Small Business": 10.25,
    "Garment Worker": 9.75,
    "Ride/Delivery": 10.05,
    "Salaried Private": 10.35,
    "Freelancer/Student": 9.85,
    "Agriculture": 9.70,
}

PHONE_BRANDS = ["Xiaomi", "Samsung", "Realme", "Tecno", "itel", "Vivo", "Symphony"]
PHONE_BRAND_WEIGHTS = [0.24, 0.18, 0.16, 0.14, 0.10, 0.10, 0.08]
PHONE_PRICE_RANGE = {
    "Xiaomi": (14000, 34000),
    "Samsung": (16000, 42000),
    "Realme": (13000, 30000),
    "Tecno": (11000, 24000),
    "itel": (10000, 16000),
    "Vivo": (15000, 32000),
    "Symphony": (10000, 17000),
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def generate_retailers(rng: np.random.Generator, n_retailers: int = 400) -> pd.DataFrame:
    """Generate synthetic smartphone retail partner shops across Bangladesh."""
    districts = rng.choice(DISTRICTS, size=n_retailers, p=DISTRICT_WEIGHTS)
    area_types = rng.choice(["Urban", "Semi-Urban", "Rural"], size=n_retailers, p=[0.52, 0.30, 0.18])
    shop_tenure = rng.integers(3, 73, size=n_retailers)
    tiers = rng.choice(["Tier-A", "Tier-B", "Tier-C"], size=n_retailers, p=[0.40, 0.42, 0.18])
    fraud_flag = (rng.random(n_retailers) < np.where(tiers == "Tier-C", 0.12, 0.02)).astype(int)

    return pd.DataFrame({
        "retailer_id": [f"RET_{i:04d}" for i in range(1, n_retailers + 1)],
        "district": districts,
        "area_type": area_types,
        "shop_tenure_months": shop_tenure,
        "retailer_tier": tiers,
        "historical_fraud_flag": fraud_flag,
        "data_origin": SYNTHETIC_LABEL,
    })


def generate_customers(rng: np.random.Generator, n_customers: int = 65000) -> pd.DataFrame:
    """Generate synthetic borrowers. Gender is stored ONLY for fairness auditing."""
    ages = np.clip(rng.normal(30.5, 7.5, size=n_customers).round().astype(int), 19, 60)
    genders = rng.choice(["Male", "Female"], size=n_customers, p=[0.68, 0.32])
    districts = rng.choice(DISTRICTS, size=n_customers, p=DISTRICT_WEIGHTS)
    area_types = rng.choice(["Urban", "Semi-Urban", "Rural"], size=n_customers, p=[0.48, 0.32, 0.20])
    occupations = rng.choice(OCCUPATIONS, size=n_customers, p=OCCUPATION_WEIGHTS)

    loc = np.array([OCCUPATION_INCOME_LOC[o] for o in occupations])
    loc = loc + np.where(area_types == "Urban", 0.12, np.where(area_types == "Rural", -0.10, 0.0))
    monthly_income = np.clip(rng.lognormal(mean=loc, sigma=0.35), 11000, 95000).round(-2)
    existing_mfs_loans = rng.choice([0, 1, 2, 3], size=n_customers, p=[0.55, 0.28, 0.12, 0.05])

    return pd.DataFrame({
        "customer_id": [f"CUST_{i:06d}" for i in range(1, n_customers + 1)],
        "age": ages,
        "gender": genders,
        "district": districts,
        "area_type": area_types,
        "occupation": occupations,
        "monthly_income_bdt": monthly_income,
        "existing_mfs_loans": existing_mfs_loans,
        "data_origin": SYNTHETIC_LABEL,
    })


def generate_loans_and_alt_data(
    rng: np.random.Generator,
    customers: pd.DataFrame,
    retailers: pd.DataFrame,
    n_loans: int = 100000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate 100,000 loans over 24 months, application-time alt data, and repayments."""
    cust_idx = rng.integers(0, len(customers), size=n_loans)
    cust_sample = customers.iloc[cust_idx].reset_index(drop=True)

    # Match ~75% of loans to a retailer in the same district for realism
    ret_by_dist = {d: retailers.index[retailers["district"] == d].to_numpy() for d in DISTRICTS}
    all_ret_idx = retailers.index.to_numpy()
    ret_idx = np.empty(n_loans, dtype=int)
    for i, d in enumerate(cust_sample["district"].to_numpy()):
        pool = ret_by_dist.get(d, all_ret_idx)
        if len(pool) > 0 and rng.random() < 0.78:
            ret_idx[i] = rng.choice(pool)
        else:
            ret_idx[i] = rng.choice(all_ret_idx)
    ret_sample = retailers.iloc[ret_idx].reset_index(drop=True)

    # Origination dates over 24 months (slight growth trend in 2025)
    start_ts = pd.Timestamp(DATA_START_DATE)
    end_ts = pd.Timestamp(DATA_END_DATE)
    total_days = (end_ts - start_ts).days + 1
    day_probs = np.linspace(0.75, 1.30, total_days)
    day_probs /= day_probs.sum()
    day_offsets = rng.choice(total_days, size=n_loans, p=day_probs)
    origination_dates = start_ts + pd.to_timedelta(day_offsets, unit="D")

    # Phone & loan terms
    brands = rng.choice(PHONE_BRANDS, size=n_loans, p=PHONE_BRAND_WEIGHTS)
    lows = np.array([PHONE_PRICE_RANGE[b][0] for b in brands], dtype=float)
    highs = np.array([PHONE_PRICE_RANGE[b][1] for b in brands], dtype=float)
    phone_prices = (rng.uniform(lows, highs) / 500.0).round() * 500.0

    down_pct = np.round(rng.uniform(0.15, 0.35, size=n_loans), 2)
    principal = np.round(phone_prices * (1.0 - down_pct), 0)
    tenor_months = rng.choice([6, 9, 12], size=n_loans, p=[0.42, 0.33, 0.25])
    interest_annual = np.round(rng.uniform(0.22, 0.30, size=n_loans), 4)
    total_payable = principal * (1.0 + interest_annual * (tenor_months / 12.0))
    monthly_installment = np.round(total_payable / tenor_months, 2)
    inst_to_inc = np.round(monthly_installment / cust_sample["monthly_income_bdt"].to_numpy(), 4)

    # Application-time alternative data (no future leakage)
    income = cust_sample["monthly_income_bdt"].to_numpy()
    sim_tenure = np.clip((cust_sample["age"].to_numpy() - 16) * 2.2 + rng.normal(0, 14, n_loans), 2, 120).round().astype(int)
    mfs_active = np.clip(sim_tenure * rng.uniform(0.35, 0.90, n_loans), 1, 72).round().astype(int)
    mfs_inflow = np.clip(income * rng.uniform(0.45, 1.35, n_loans) + rng.normal(0, 2500, n_loans), 2500, 150000).round(-1)
    mfs_tx_30d = np.clip(rng.poisson(lam=np.clip(mfs_inflow / 1400.0, 4, 45)), 2, 85).astype(int)
    mfs_vol = np.clip(rng.beta(2.2, 4.0, n_loans) * 1.4 + 0.08, 0.08, 1.50).round(3)
    topup_reg = np.clip(rng.beta(3.5, 2.0, n_loans), 0.05, 0.99).round(3)
    utility_paid = (rng.random(n_loans) < np.where(cust_sample["area_type"] == "Urban", 0.62, 0.35)).astype(int)
    app_div = np.clip(rng.integers(3, 28, n_loans) + (cust_sample["area_type"] == "Urban").astype(int) * 4, 3, 35)

    # Latent credit risk score (log-odds) — gender is EXCLUDED from risk generation
    dist_adj = np.array([DISTRICT_RISK_ADJ[d] for d in cust_sample["district"].to_numpy()])
    ret_tier_adj = np.where(
        ret_sample["retailer_tier"].to_numpy() == "Tier-A", -0.40,
        np.where(ret_sample["retailer_tier"].to_numpy() == "Tier-B", 0.05, 0.55),
    )
    macro_drift = np.where(origination_dates >= pd.Timestamp("2025-07-01"), 0.18, 0.0)

    # Non-linear interactions typical in smartphone financing
    stress_interaction = (
        np.where((inst_to_inc > 0.22) & (mfs_vol > 0.65), 0.75, 0.0)
        + np.where((down_pct < 0.20) & (ret_sample["retailer_tier"].to_numpy() == "Tier-C"), 0.65, 0.0)
        + np.where((sim_tenure < 12) & (mfs_active < 8), 0.55, 0.0)
    )

    log_odds = (
        -2.25
        + 4.50 * np.clip(inst_to_inc - 0.14, -0.10, 0.50)
        - 2.20 * (down_pct - 0.22)
        + 0.055 * (tenor_months - 6)
        + 0.40 * cust_sample["existing_mfs_loans"].to_numpy()
        - 0.015 * np.clip(sim_tenure, 0, 60)
        - 0.018 * np.clip(mfs_active, 0, 48)
        - 0.022 * np.clip(mfs_tx_30d, 0, 50)
        + 1.15 * (mfs_vol - 0.45)
        - 1.45 * (topup_reg - 0.55)
        - 0.30 * utility_paid
        + dist_adj
        + ret_tier_adj
        + 1.10 * ret_sample["historical_fraud_flag"].to_numpy()
        + stress_interaction
        + macro_drift
        + rng.normal(0.0, 0.42, size=n_loans)  # realistic unobserved noise
    )
    true_pd = _sigmoid(log_odds)

    # Realized 60+ DPD within 6 months
    realized_default_60_6m = (rng.random(n_loans) < true_pd).astype(int)
    is_mature_6m = (origination_dates <= pd.Timestamp(MATURITY_CUTOFF_DATE)).astype(int)
    default_60dpd_6m = np.where(is_mature_6m == 1, realized_default_60_6m, np.nan)

    loan_ids = [f"LN_{i:06d}" for i in range(1, n_loans + 1)]

    loans_df = pd.DataFrame({
        "loan_id": loan_ids,
        "customer_id": cust_sample["customer_id"].to_numpy(),
        "retailer_id": ret_sample["retailer_id"].to_numpy(),
        "origination_date": origination_dates.strftime("%Y-%m-%d"),
        "phone_brand": brands,
        "phone_price_bdt": phone_prices,
        "down_payment_pct": down_pct,
        "principal_bdt": principal,
        "tenor_months": tenor_months,
        "interest_rate_annual": interest_annual,
        "monthly_installment_bdt": monthly_installment,
        "installment_to_income_ratio": inst_to_inc,
        "is_mature_6m": is_mature_6m,
        "default_60dpd_6m": default_60dpd_6m,
        "data_origin": SYNTHETIC_LABEL,
    })

    alt_df = pd.DataFrame({
        "loan_id": loan_ids,
        "customer_id": cust_sample["customer_id"].to_numpy(),
        "sim_tenure_months": sim_tenure,
        "mfs_active_months": mfs_active,
        "mfs_monthly_inflow_bdt": mfs_inflow,
        "mfs_tx_count_30d": mfs_tx_30d,
        "mfs_balance_volatility": mfs_vol,
        "topup_regularity_score": topup_reg,
        "utility_bill_paid_mfs": utility_paid,
        "device_app_diversity": app_div,
        "data_origin": SYNTHETIC_LABEL,
    })

    repayments_df = _generate_repayments_vectorized(
        rng=rng,
        loans_df=loans_df,
        origination_dates=origination_dates,
        realized_default=realized_default_60_6m,
        true_pd=true_pd,
    )

    return loans_df, alt_df, repayments_df


def _generate_repayments_vectorized(
    rng: np.random.Generator,
    loans_df: pd.DataFrame,
    origination_dates: pd.DatetimeIndex,
    realized_default: np.ndarray,
    true_pd: np.ndarray,
) -> pd.DataFrame:
    """Build monthly installment schedule up to SNAPSHOT_DATE (vectorized)."""
    snapshot_ts = pd.Timestamp(SNAPSHOT_DATE)
    n_loans = len(loans_df)
    tenors = loans_df["tenor_months"].to_numpy()
    installments = loans_df["monthly_installment_bdt"].to_numpy()
    loan_ids = loans_df["loan_id"].to_numpy()

    # Repeat each loan by its tenor (max 12)
    loan_idx = np.repeat(np.arange(n_loans), tenors)
    inst_no = np.concatenate([np.arange(1, t + 1) for t in tenors])

    orig_rep = origination_dates.to_numpy()[loan_idx]
    due_dates = orig_rep + (inst_no * 30).astype("timedelta64[D]")
    due_ts = pd.to_datetime(due_dates)

    # Keep only installments due on or before SNAPSHOT_DATE
    mask_due = due_ts <= snapshot_ts
    loan_idx = loan_idx[mask_due]
    inst_no = inst_no[mask_due]
    due_ts = due_ts[mask_due]

    m = len(loan_idx)
    def_flag = realized_default[loan_idx]
    pd_rep = true_pd[loan_idx]
    amt_due = installments[loan_idx]

    # Defaulting loans show warning signs (10-28 DPD) one cycle before slipping to 30+ DPD
    slip_cycle = rng.integers(3, 7, size=n_loans)[loan_idx]
    is_pre_slip = (def_flag == 1) & (inst_no == slip_cycle - 1)
    is_bad_cycle = (def_flag == 1) & (inst_no >= slip_cycle)

    # Non-defaulting loans occasionally pay 1-18 days late with small probability
    mild_late = (def_flag == 0) & (rng.random(m) < (0.03 + 0.12 * pd_rep))
    dpd = np.zeros(m, dtype=int)
    dpd[mild_late] = rng.integers(2, 19, size=mild_late.sum())
    dpd[is_pre_slip] = rng.integers(10, 28, size=is_pre_slip.sum())

    # Bad cycles accumulate 30-90+ DPD
    cycles_past_slip = np.maximum(inst_no - slip_cycle, 0)
    dpd[is_bad_cycle] = np.clip(
        32 + cycles_past_slip[is_bad_cycle] * 28 + rng.integers(0, 20, size=is_bad_cycle.sum()),
        30,
        120,
    )

    # Paid amount & paid date
    unpaid = is_bad_cycle & (rng.random(m) < 0.72)
    partial = (is_bad_cycle & (~unpaid)) | (is_pre_slip & (rng.random(m) < 0.45))
    amt_paid = amt_due.copy()
    amt_paid[unpaid] = 0.0
    amt_paid[partial] = np.round(amt_due[partial] * rng.uniform(0.25, 0.70, size=partial.sum()), 2)

    paid_ts = due_ts + pd.to_timedelta(dpd, unit="D")
    paid_str = np.where(unpaid, "", paid_ts.strftime("%Y-%m-%d"))

    return pd.DataFrame({
        "repayment_id": [f"REP_{i:07d}" for i in range(1, m + 1)],
        "loan_id": loan_ids[loan_idx],
        "installment_no": inst_no.astype(int),
        "due_date": due_ts.strftime("%Y-%m-%d"),
        "paid_date": paid_str,
        "amount_due_bdt": amt_due,
        "amount_paid_bdt": amt_paid,
        "dpd_at_cycle": dpd,
        "data_origin": SYNTHETIC_LABEL,
    })


def generate_all_datasets(
    output_dir: Path = DATA_DIR,
    seed: int = 42,
    n_loans: int = 100000,
    n_customers: int = 65000,
    n_retailers: int = 400,
) -> Dict[str, Path]:
    """Generate all synthetic tables and save compressed Parquet (<50 MB each)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "incoming").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    retailers = generate_retailers(rng, n_retailers=n_retailers)
    customers = generate_customers(rng, n_customers=n_customers)
    loans, alt_data, repayments = generate_loans_and_alt_data(
        rng, customers=customers, retailers=retailers, n_loans=n_loans
    )

    tables = {
        "customers": customers,
        "retailers": retailers,
        "loans": loans,
        "alternative_data": alt_data,
        "repayments": repayments,
    }

    paths: Dict[str, Path] = {}
    for name, df in tables.items():
        path = output_dir / f"{name}.parquet"
        df.to_parquet(path, index=False, compression="zstd")
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb >= 50.0:
            raise ValueError(f"{path.name} exceeded 50 MB limit ({size_mb:.2f} MB)")
        paths[name] = path
        logger.info("Saved %s: %d rows (%.2f MB)", path.name, len(df), size_mb)

    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    generate_all_datasets()
