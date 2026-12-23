# Phase 2 A: deviations from the pre-registration

Written 2026-12-22, before the results were read.

## No change to design or analysis

- **Embeddings:** all 600 arm × fold embeddings were built, with no MNN failures (fewer than 100 pairs never
  occurred). Run log: `results/tables/p2_young_anchor_runs.csv`.
- **Scheduling only:** scoring ran in parallel with the Phase 2 B CD4 training queue (`scripts/p2_combo_cd4.py`). It
  used 5 workers instead of the default 6. This does not change results; the probe and the bootstrap are
  deterministic.
