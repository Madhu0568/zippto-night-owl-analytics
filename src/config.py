"""Central configuration, paths, constants, and cost sheet loader."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_PARENT = REPO_ROOT.parent

# Resolve raw data directory cleanly: prefer repo data/raw, fallback to parent extract folder
RAW_DATA_CANDIDATES = [
    REPO_ROOT / "data" / "raw",
    WORKSPACE_PARENT,
]


def get_raw_data_dir() -> Path:
    for candidate in RAW_DATA_CANDIDATES:
        if (candidate / "orders.csv").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate raw Zippto dataset (orders.csv). "
        "Download and extract zippto_night_owl_v1.1.zip into data/raw/."
    )


PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUTS_DIR = REPO_ROOT / "outputs"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SQL_DIR = REPO_ROOT / "sql"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

DB_PATH = PROCESSED_DIR / "zippto.db"
CLEAN_ORDERS_PATH = PROCESSED_DIR / "clean_orders.parquet"
DELIVERED_ORDERS_PATH = PROCESSED_DIR / "delivered_orders.parquet"
DASHBOARD_AGG_DIR = PROCESSED_DIR / "dashboard"

DATASET_URL = (
    "https://d2ufls9ug2ki79.cloudfront.net/uploaded/"
    "1797833337810-zippto_night_owl_v1.1.zip"
)

# Business definitions (from questions.md)
STUDY_START_IST = pd.Timestamp("2026-08-03 00:00:00")
LAUNCH_IST = pd.Timestamp("2026-09-28 00:00:00")
STUDY_END_EXCLUSIVE_IST = pd.Timestamp("2026-11-23 00:00:00")
NIGHT_HOURS = (0, 1, 2, 3)  # 00:00 inclusive to 04:00 exclusive IST

CITY_NORMALIZATION_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

HOUR_BAND_ORDER = [
    "00:00-01:59 (Early Night)",
    "02:00-03:59 (Late Night)",
    "06:00-11:59 (Morning)",
    "12:00-16:59 (Afternoon)",
    "17:00-21:59 (Evening Peak)",
    "22:00-23:59 (Late Evening)",
]


def assign_hour_band(hour: int) -> str:
    if hour in (0, 1):
        return "00:00-01:59 (Early Night)"
    if hour in (2, 3):
        return "02:00-03:59 (Late Night)"
    if 6 <= hour <= 11:
        return "06:00-11:59 (Morning)"
    if 12 <= hour <= 16:
        return "12:00-16:59 (Afternoon)"
    if 17 <= hour <= 21:
        return "17:00-21:59 (Evening Peak)"
    if hour in (22, 23):
        return "22:00-23:59 (Late Evening)"
    return f"{hour:02d}:00-{hour:02d}:59 (Off-Hours)"


def load_cost_sheet() -> dict:
    cost_path = get_raw_data_dir() / "cost_sheet.json"
    with open(cost_path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs() -> None:
    for d in [PROCESSED_DIR, DASHBOARD_AGG_DIR, OUTPUTS_DIR, REPORTS_DIR, FIGURES_DIR, SQL_DIR, NOTEBOOKS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
