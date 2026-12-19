# Results (2026-12-18, 19:08): CellANOVA corrected genes vs raw in blood

The run was complete: all 15 subsamples, 150 of 150 CellANOVA folds, and no fold failed. Four folds needed retries after
ARPACK error 3 (strong_s2 f8, balanced_s1 f3, partial_s3 f1 and f4), each with at most 3 attempts. Scheduling deviations
are in `p2_clock_cnova_blood_deviations.md`.

## Mean within-dataset, within-sex AUC (GTEx whole-blood clock), 5 draws per level

| Level | RAW | CELLANOVA | DENOISE |
|---|---|---|---|
| Balanced (50/50) | 0.845 | 0.838 | 0.869 |
| Partial (75/25) | 0.841 | 0.821 | 0.876 |
| Strong (90/10) | 0.833 | 0.793 | 0.861 |

## Primary contrast: CELLANOVA − RAW [95 % CI]

| Level | Δ [95 % CI] | Women | Men | Status |
|---|---|---|---|---|
| Balanced | −0.006 [−0.026, +0.013] | −0.022 | +0.010 | keeps |
| Partial | −0.020 [−0.043, +0.003] | −0.044 | +0.004 | keeps |
| Strong | −0.040 [−0.065, −0.014] | −0.061 | −0.018 | **loses** |

**Pre-registered verdict: CONTRADICTED.** CellANOVA's corrected genes lost age at the strong confounding level. The loss
grows with confounding (−0.01, −0.02, −0.04) and is larger in women.

## Secondary
- **CELLANOVA − DENOISE** was negative at every level: −0.030, −0.055 and −0.067, with every CI excluding 0. Denoising
  alone (70 PCs, no correction) **raised** the clock's AUC over RAW (+0.02 to +0.03, with every CI excluding 0). This is
  the opposite of skin, where denoising lowered it and CellANOVA beat it by +0.24.
- The size of the effect is modest: CELLANOVA still scored 0.79–0.84.

## Reading
- In blood, with 100 old people per draw, CellANOVA's correction removes some age signal, and removes more as age
  follows dataset. This is the same pattern the benchmark found for embeddings.
- The skin result (one cohort, 7 old women) did not generalise.
