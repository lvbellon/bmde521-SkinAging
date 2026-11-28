"""No integration (PCA) and Harmony on the combined dataset (see src/baselines.py).
Usage: python scripts/run_local_baselines.py [--d10]   (--d10: only the 10-dimension versions; needs CellANOVA)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import baselines  # noqa: E402

if __name__ == "__main__":
    if "--d10" in sys.argv:
        baselines.run_d10()
    else:
        baselines.run_all()
