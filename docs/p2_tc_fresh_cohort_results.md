# Phase 2 C results (2026-12-22): transfer-clock power on the fresh Sound Life cohort

- **Cohort:** 52 people at their earliest visit: women 18 young / 3 old, men 12 young / 7 old.
- **Deviations:** `p2_tc_fresh_cohort_deviations.md`. There were 3 old women instead of 5, and an environment fix.
- **Tables:** `results/tables/p2_tc_fresh_*`.

## Primary (CD4, women, 17 young + 3 old): CONSISTENT BUT NOT CONFIRMED

| Rule | Result | Met? |
|---|---|---|
| 1. TC − A1 power, Wald 95 % CI > 0 | 0.89 − 0.005 = +0.885 [+0.84, +0.93] | yes |
| 2. TC false-positive rate <= 0.07 | 0.04 | yes |
| 3. TC >= A1 in >= 8 of 10 old sets | only 1 set exists (the same 3 old women in every draw) | no |

The large gap rests on 3 people. TC's mean AUC was 0.94, so those three women score as old on the clock.

## Secondary (descriptive)

| Cell type | Group | TC power | A1 power | A3 power | TC mean AUC | TC FPR |
|---|---|---|---|---|---|---|
| CD4 | women, k = 2 | 0.62 | 0.00 | 0.29 | 0.94 | 0.04 |
| CD4 | men (12 young), k = 2 / 3 / 5 | 0.08 / 0.08 / 0.05 | 0.01 / 0.08 / 0.08 | 0.30 / 0.34 / 0.46 | 0.62–0.64 | <= 0.04 |
| CD8 | women, k = 2 / 3 | 0.47 / 0.76 | 0.13 / 0.46 | 0.37 / 0.74 | 0.90–0.91 | <= 0.04 |
| CD8 | men (12 young), k = 2 / 3 / 5 | 0.40 / 0.63 / 0.88 | 0.12 / 0.22 / 0.44 | 0.32 / 0.61 / 0.90 | 0.89–0.91 | <= 0.06 |

- **CD4 men do not support the claim.** The clock separated age poorly (AUC 0.63), and its power equalled A1's (low).
  The published Peters signature (A3) did better (AUC 0.80). In the 35 distinct old sets at k = 3, TC >= A1 in 30,
  but both mostly failed to detect age.
- **CD8 repeats the earlier CD8 pattern** in a cohort the clock has never seen. TC had more power than A1 in all 5
  settings, at equal or similar AUC, and stayed calibrated.
- **Depth is not the explanation.** The median UMI per cell was similar for young and old people:

  | Cell type | Young | Old |
  |---|---|---|
  | CD4 women | 4,963 | 5,077 |
  | CD4 men | 5,136 | 4,716 |

  Age group is still confounded with Census dataset by design, and this cannot be fully excluded.

## Reading

- **The CD4 power claim is neither confirmed nor refuted.** In women it rests on 3 people. In men the clock barely
  works.
- **CD8 is the stronger result.** On fresh data, with a configuration frozen on OneK1K, the transferred clock detected
  age more often than a probe trained on the small cohort.
- **Not counted as a claim:** this CD8 result is secondary here. CD8 was the development cell type, but Sound Life is
  a new cohort.
