# Phase 2 S deviations

| Date | Deviation | Effect |
|---|---|---|
| 2026-12-15 | First launch crashed before any prediction: the raw files keep counts in `layers["raw_counts"]` (`.X` is empty). Fixed to read that layer, as `src/combine.py` does. | none |
| 2026-12-15 | xgboost (imported by CellSexID) needs libomp: a copy from another venv is placed in xgboost/lib and found via DYLD_FALLBACK_LIBRARY_PATH | none |
