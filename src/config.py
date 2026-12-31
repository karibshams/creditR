"""Central configuration and constants for SahajScore."""

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data"
INCOMING_DIR = DATA_DIR / "incoming"
MODELS_DIR = ROOT_DIR / "models"
DB_PATH = DATA_DIR / "sahajscore.db"

SYNTHETIC_LABEL = "SYNTHETIC"
DISCLAIMER = (
    "SYNTHETIC DATA — SahajScore is an independent portfolio project "
    "for smartphone-financing credit risk. Not SahajMobile's system."
)

# Timeline constants
DATA_START_DATE = "2024-01-01"
DATA_END_DATE = "2025-12-31"
SNAPSHOT_DATE = "2026-01-01"
MATURITY_CUTOFF_DATE = "2025-07-01"  # 6 months prior to SNAPSHOT_DATE
EW_OBS_DATE = "2025-12-01"           # Early-warning observation date (next 30d -> 2026-01-01)

# Default economics for Portfolio Simulator (BDT)
DEFAULT_LGD = 0.65                   # Loss Given Default after MDM lock & partial recovery
DEFAULT_FUNDING_COST_ANNUAL = 0.105  # 10.5% annual cost of funds
DEFAULT_OPERATING_COST_BDT = 650.0   # Origination + KYC + servicing cost per loan
DEFAULT_RECOVERY_RATE = 0.35         # 1 - LGD
DEFAULT_PD_CUTOFF = 0.15             # Approve threshold
REVIEW_PD_CUTOFF = 0.25              # Above this -> Reject; between -> Manual Review

# Groq LLM config (never alters score/decision)
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
