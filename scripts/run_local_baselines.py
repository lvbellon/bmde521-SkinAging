"""No integration (PCA) and Harmony on the combined dataset (see src/baselines.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import baselines  # noqa: E402

if __name__ == "__main__":
    baselines.run_all()
