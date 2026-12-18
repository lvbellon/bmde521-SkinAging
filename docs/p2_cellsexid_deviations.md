# Phase 2 S deviations

| Date | Deviation | Effect |
|---|---|---|
| 2026-12-15 | First launch crashed before any prediction: the raw files keep counts in `layers["raw_counts"]` (`.X` is empty). Fixed to read that layer, as `src/combine.py` does. | none |
| 2026-12-15 | xgboost (imported by CellSexID) needs libomp: a copy from another venv is placed in xgboost/lib and found via DYLD_FALLBACK_LIBRARY_PATH | none |
| 2026-12-15 | Second launch crashed at the first fit (no prediction): macOS strips DYLD_* variables when starting the protected `caffeinate` binary; the variable is now set inside the launched shell | none |
