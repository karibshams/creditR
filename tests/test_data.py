"""Tests for Phase 1: Synthetic data generation and SQLite database build."""

from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, DB_PATH, SYNTHETIC_LABEL
from src.data_gen import generate_all_datasets
from src.db import TABLES, build_sqlite_from_parquet, query_df


def test_parquet_files_exist_and_under_50mb():
    for table in TABLES:
        p = DATA_DIR / f"{table}.parquet"
        assert p.exists(), f"Missing {p}"
        size_mb = p.stat().st_size / (1024 * 1024)
        assert size_mb < 50.0, f"{p.name} is {size_mb:.2f} MB (>= 50 MB)"


def test_loans_volume_and_maturity_rules():
    loans = pd.read_parquet(DATA_DIR / "loans.parquet")
    assert len(loans) == 100000
    assert (loans["data_origin"] == SYNTHETIC_LABEL).all()
    assert loans["origination_date"].min() >= "2024-01-01"
    assert loans["origination_date"].max() <= "2025-12-31"

    immature = loans[loans["is_mature_6m"] == 0]
    mature = loans[loans["is_mature_6m"] == 1]
    assert len(immature) > 0 and len(mature) > 0
    assert immature["default_60dpd_6m"].isna().all()
    assert mature["default_60dpd_6m"].notna().all()
    default_rate = mature["default_60dpd_6m"].mean()
    assert 0.05 < default_rate < 0.25, f"Unexpected default rate: {default_rate:.3f}"


def test_sqlite_db_tables_and_joins():
    assert DB_PATH.exists(), "SQLite DB missing"
    counts = {}
    for table in TABLES:
        df = query_df(f"SELECT COUNT(*) AS n FROM {table}")
        counts[table] = int(df["n"].iloc[0])
    assert counts["loans"] == 100000
    assert counts["customers"] == 65000
    assert counts["retailers"] == 400
    assert counts["alternative_data"] == 100000
    assert counts["repayments"] > 500000


def test_small_seeded_generation_reproducible(tmp_path: Path):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    generate_all_datasets(output_dir=out1, seed=123, n_loans=500, n_customers=300, n_retailers=20)
    generate_all_datasets(output_dir=out2, seed=123, n_loans=500, n_customers=300, n_retailers=20)
    df1 = pd.read_parquet(out1 / "loans.parquet")
    df2 = pd.read_parquet(out2 / "loans.parquet")
    pd.testing.assert_frame_equal(df1, df2)
    db_test = tmp_path / "test.db"
    build_sqlite_from_parquet(data_dir=out1, db_path=db_test)
    assert db_test.exists()
