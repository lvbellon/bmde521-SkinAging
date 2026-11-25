"""Build <data>/processed/combined_hvg.h5ad (see src/combine.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import combine  # noqa: E402

if __name__ == "__main__":
    combine.build()
