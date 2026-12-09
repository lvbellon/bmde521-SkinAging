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

# Gene-set variant of the Gur evaluation data (2026-12-07). Unset = the 3,000-HVG files used so far.
# SKIN_GUR_VARIANT=pv -> combined_pv_gur.h5ad (HVG + person-variable genes) and embeddings_gur_pv/.
GUR_VARIANT = os.environ.get("SKIN_GUR_VARIANT", "")
GUR_DATA = PROCESSED_DIR / (f"combined_{GUR_VARIANT}_gur.h5ad" if GUR_VARIANT else "combined_hvg_gur.h5ad")
GUR_EMB = PROCESSED_DIR / (f"embeddings_gur_{GUR_VARIANT}" if GUR_VARIANT else "embeddings_gur")

# Age groups (code_agent_handoff.md, section 6b): donors aged 40-59 are masked.
ADULT_MIN = 18   # pediatric: age < 18 (neonatal foreskin in Skin Explorer), masked
YOUNG_MAX = 40   # young: 18 <= age < 40
OLD_MIN = 60     # old: age >= 60

# Datasets whose age labels are masked in the main analysis (decision 2026-11-25):
# skin next to a squamous cell carcinoma (Ji) or removed in Mohs skin-cancer
# surgery (Boothby); all donors are old, so "old" would be confounded with
# tumour-adjacent skin. Their cells are still used for integration.
# A sensitivity analysis re-includes them.
AGE_LABEL_EXCLUDED_DATASETS = [
    "Ji_Khavari_Cell_2020",
    "Boothby_Rosenblum_Nature_2021",
]

# Age coverage of a dataset (young / old = donors with a usable age label)
WIDE_AGE_MIN = 2   # wide-age: >= 2 young AND >= 2 old donors (main evaluation)
SOME_AGE_MIN = 1   # some-age: >= 1 young AND >= 1 old donor (extra evaluation only)

# A dataset enters the fibroblast analysis only with at least this many fibroblasts
MIN_FIBROBLASTS = 100

SEED = 0

for d in (PROCESSED_DIR, FIG_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)


def h5ad_files():
    """All h5ad files under RAW_DIR (searched recursively, sorted)."""
    return sorted(RAW_DIR.rglob("*.h5ad"))
