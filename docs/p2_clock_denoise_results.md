# Results (2026-12-18), pre-registered 18 December

| Arm (264-gene clock) | AUC [95 % CI] | p | Adjusted AUC |
|---|---|---|---|
| RAW | 0.81 [0.59, 0.96] | 0.009 | 0.82 |
| DENOISE (70-PC reconstruction, no batch correction) | 0.66 [0.41, 0.88] | 0.12 | 0.69 |
| CellANOVA corrected genes | 0.91 [0.74, 1.00] | 0.0006 | 0.95 |

| Comparison | Difference [95 % CI] | Adjusted |
|---|---|---|
| DENOISE − RAW | −0.14 [−0.47, +0.16] | −0.13 [−0.40, +0.15] |
| CELLANOVA − DENOISE | +0.24 [+0.03, +0.50] | +0.26 [+0.04, +0.51] |

**Pre-registered reading: correction-specific.** DENOISE (0.66) is not above RAW + 0.05, and CellANOVA − DENOISE ≥ 0.05.
Denoising alone lowered the clock's AUC (the 70 components explain 24 % of the scaled variance). CellANOVA's gain is
therefore not a denoising artefact.

**Caveat:** DENOISE approximates CellANOVA's main-effect step (plain PCA instead of a Harmony-integrated space), not
its exact internals.
