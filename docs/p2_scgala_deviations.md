# Phase 2 G (scGALA booster): deviations

| Date | Deviation | Why | Effect on the design |
|---|---|---|---|
| 2026-12-15 | scGALA runs in a new environment `~/.venvs/scgala` (Python 3.12, **torch 2.4.1** as in scGALA's README, torch_geometric 2.8.1, scGALA 1.x from PyPI) | torch 2.15 removed `ReduceLROnPlateau(verbose=...)`, which scGALA passes | none (version pin only) |
| 2026-12-15 | `devices=1` passed to `get_alignments` | Lightning rejects `devices=None` on Apple GPUs | none |
| 2026-12-15 | `PYTORCH_ENABLE_MPS_FALLBACK=1` | `scatter_reduce` is not implemented on the Apple GPU in torch 2.4; those operations run on the CPU | slower; same results |
| 2026-12-15 | Smoke test on random numbers (800 vs 600 cells): MNN-only 2 s, scGALA 52 s | allowed by the pre-registration | none |
| 2026-12-15 | Shared eval code: Arrow-string crash fix and pair-outcome cache (from p2/fibro-integration, before G was evaluated) | none |
