"""Project paths and fixed settings.

Data is kept OUTSIDE OneDrive (the h5ad files are ~20 GB and should not sync).
Override the location with the environment variable SKIN_DATA_DIR (e.g. on Colab).
"""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SKIN_DATA_DIR", Path.home() / "bmde521_data"))
RAW_DIR = DATA_DIR / "raw"            # downloaded zip + extracted h5ad files
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = REPO_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# Age groups (code_agent_handoff.md, section 6b): donors aged 40-59 are masked.
YOUNG_MAX = 40   # young: age < 40
OLD_MIN = 60     # old: age >= 60

SEED = 0

for d in (PROCESSED_DIR, FIG_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)


def h5ad_files():
    """All h5ad files under RAW_DIR (searched recursively, sorted)."""
    return sorted(RAW_DIR.rglob("*.h5ad"))
