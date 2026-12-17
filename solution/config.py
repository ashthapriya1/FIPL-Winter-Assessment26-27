"""Default paths for the assignment data."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SCHEMA_DIR = DATA_DIR / "schema"
MODULE_NOTES_DIR = DATA_DIR / "modules"
HISTORICAL_TICKETS_PATH = DATA_DIR / "tickets" / "past_tickets.json"
PRACTICE_TICKETS_PATH = DATA_DIR / "tickets" / "practice_tickets.json"
RETRIEVAL_INDEX_PATH = PROJECT_ROOT / "index" / "retrieval.npz"
VIEWER_ROLES = ("client", "support", "functional", "developer")
