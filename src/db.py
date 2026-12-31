"""SQLite database builder and query helpers for SahajScore."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from src.config import DATA_DIR, DB_PATH

logger = logging.getLogger(__name__)

TABLES = ("customers", "retailers", "loans", "alternative_data", "repayments")

INDEX_STATEMENTS = [
    "CREATE INDEX IF NOT EXISTS idx_customers_id ON customers(customer_id);",
    "CREATE INDEX IF NOT EXISTS idx_customers_district ON customers(district);",
    "CREATE INDEX IF NOT EXISTS idx_retailers_id ON retailers(retailer_id);",
    "CREATE INDEX IF NOT EXISTS idx_loans_id ON loans(loan_id);",
    "CREATE INDEX IF NOT EXISTS idx_loans_cust ON loans(customer_id);",
    "CREATE INDEX IF NOT EXISTS idx_loans_ret ON loans(retailer_id);",
    "CREATE INDEX IF NOT EXISTS idx_loans_orig ON loans(origination_date);",
    "CREATE INDEX IF NOT EXISTS idx_alt_loan ON alternative_data(loan_id);",
    "CREATE INDEX IF NOT EXISTS idx_rep_loan ON repayments(loan_id);",
    "CREATE INDEX IF NOT EXISTS idx_rep_due ON repayments(due_date);",
]


def build_sqlite_from_parquet(
    data_dir: Path = DATA_DIR,
    db_path: Path = DB_PATH,
) -> Path:
    """Build SQLite database from compressed Parquet files in data_dir."""
    data_dir = Path(data_dir)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        for table in TABLES:
            parquet_path = data_dir / f"{table}.parquet"
            if not parquet_path.exists():
                raise FileNotFoundError(f"Missing parquet file: {parquet_path}")
            df = pd.read_parquet(parquet_path)
            df.to_sql(table, conn, if_exists="replace", index=False, chunksize=25000)
            logger.info("Loaded table %s (%d rows) into SQLite", table, len(df))

        for stmt in INDEX_STATEMENTS:
            conn.execute(stmt)
        conn.commit()

    return db_path


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a read-friendly SQLite connection."""
    return sqlite3.connect(db_path)


def query_df(
    sql: str,
    params: Optional[Sequence[Any]] = None,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Execute a SQL query and return a pandas DataFrame."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_sqlite_from_parquet()
