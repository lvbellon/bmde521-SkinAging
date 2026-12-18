# Results (2026-12-17), pre-registered 17 December

264-gene GTEx clock (CV Spearman 0.61); 17 young vs 7 old Gur women.

| Arm | AUC [95 % CI] | p | Adjusted AUC [95 % CI] | Spearman (53 people) |
|---|---|---|---|---|
| RAW (before integration) | 0.81 [0.59, 0.96] | 0.009 | 0.82 [0.59, 0.97] | 0.38 |
| scVI, seed 0 | 0.72 [0.45, 0.95] | 0.046 | 0.63 [0.37, 0.86] | 0.32 |
| CellANOVA, corrected genes | 0.91 [0.74, 1.00] | 0.0006 | 0.95 [0.83, 1.00] | 0.45 |

| Comparison | Difference [95 % CI] | Adjusted |
|---|---|---|
| CellANOVA − RAW (primary) | +0.10 [−0.14, +0.35] | +0.13 [−0.02, +0.34] |
| CellANOVA − scVI | +0.18 [0.00, +0.43] | +0.32 [+0.08, +0.58] |

**Pre-registered reading (primary): no detected loss.** The CI includes 0, so this is not evidence of a gain either.

**Secondary:**
- CellANOVA's corrected genes scored above scVI's decoded expression. The unadjusted CI touches 0; the adjusted CI
  excludes 0 (one secondary comparison, not corrected for multiplicity).
- **Contrast:** CellANOVA's *embedding* scored lowest in Table 1 (0.45). The age signal the clock reads survived in its
  corrected genes, not in its embedding. This matches the simulation result that CellANOVA kept the added effect "in
  corrected genes, not in its embedding".
