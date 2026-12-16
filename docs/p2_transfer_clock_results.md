# Phase 2 TC: confirmation results (2026-12-16)

## Primary rule (AIDA women, 200 draws of 17 young + 7 old): NOT MET

| Criterion | Transfer clock (TC) | Probe trained on the small cohort (A1) | Met? |
|---|---|---|---|
| Mean AUC above A1 | 0.869 | 0.915 | no |
| Wins in ≥ 60 % of draws | 25.5 % | – | no |
| Power above A1 (20 permutations, all methods) | 0.895 | 0.875 | yes |
| False-positive rate ≤ 0.07 | 0.060 | 0.040 | yes |

**Verdict: the transfer clock does not beat a probe trained on the small cohort in AIDA blood.**

## Replication and other comparisons

| Cohort / sex | TC | A1 | A2 (no standardisation) | A3 (Peters 2015 signature) | R (clock from OneK1K single cell) |
|---|---|---|---|---|---|
| AIDA men, mean AUC (power) | 0.83 (0.78) | 0.89 (0.86) | 0.82 (0.77) | 0.72 (0.37) | 0.83 (0.78) |
| Lupus women, mean AUC (power) | 0.86 (0.89) | 0.85 (0.73) | 0.82 (0.76) | 0.84 (0.84) | 0.86 (0.85) |

- **Calibration:** with ages shuffled, every method's false-positive rate was 0.02–0.06.
- **A1** is strongest in AIDA, both sexes. In the lupus controls, TC matches A1 on AUC (wins 53 % of draws) and has higher power.
- **TC vs A2:** TC scores above A2 in every cohort (+0.01 to +0.03). The quantile standardisation helps, modestly.
- **TC vs A3:** TC scores at or above A3 in every cohort, and far above it in AIDA men (0.83 vs 0.72).
- **TC vs R:** TC ≈ R everywhere. A bulk-tissue source loses nothing against a single-cell source of the same cell type.
- **Full cohorts:**
  - AIDA: TC 0.87 [0.81, 0.93] in women and 0.83 [0.73, 0.92] in men.
  - A1 (10-fold): 0.94 in women and 0.96 in men.
  - Lupus women: TC 0.86 [0.74, 0.96], A1 0.84.

## Reading

In CD8 T cells, age is a large, easy signal (the naive-to-memory shift). A probe trained on only 24 people already
reaches about 0.9, so the transfer clock has little room to help. What the transfer clock did show:
- it is calibrated;
- it needs no target labels;
- its power is equal or higher;
- it is better than a published signature;
- a bulk-tissue source is enough.

It was not more accurate. Whether it helps where training on the small cohort is weak (as in skin) was **not tested
here**. Gur cannot test it, because it was seen first. Any such test needs a new pre-registration that states it
follows this failed primary test.
