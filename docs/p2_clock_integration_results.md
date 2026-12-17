# Results (2026-12-17), pre-registered 17 December

## L: leave-one-out on the reported clock AUC (0.824, reproduced exactly)

| Score | Min AUC | Median | Max | Person at min | p at min |
|---|---|---|---|---|---|
| Clock | 0.784 | 0.818 | 0.873 | Gur-22-Ctrl056 (old) | 0.021 |
| Adjusted | 0.794 | 0.812 | 0.863 | Gur-22-Ctrl037 (old) | 0.020 |

No single person drives the result.

## I: clock before vs after scVI (264-gene clock, GTEx CV Spearman 0.61)

The comparison is informative: RAW AUC 0.81, above the pre-stated 0.70 floor.

| Arm | AUC [95 % CI] | p | Adjusted AUC | Δ vs RAW [95 % CI] |
|---|---|---|---|---|
| RAW | 0.81 [0.59, 0.96] | 0.009 | 0.82 | – |
| scVI, seed 0 (primary) | 0.72 [0.45, 0.95] | 0.046 | 0.63 | −0.08 [−0.45, +0.29] |
| scVI, seed 1 | 0.61 [0.32, 0.89] | 0.21 | 0.59 | −0.19 [−0.60, +0.21] |
| scVI, seed 2 | 0.80 [0.58, 0.96] | 0.013 | 0.74 | −0.01 [−0.33, +0.31] |
| scVI seed 0, decoded into Dunlap | 0.71 [0.47, 0.92] | 0.055 | 0.68 | −0.09 [−0.40, +0.23] |

**Pre-registered reading: no detected loss.** The primary CI includes 0, and the CIs are wide (about 0.7).
Descriptively, every scVI arm scored at or below RAW. The adjusted gaps are larger (−0.08 to −0.23). Seed-to-seed
spread (0.61–0.80) is as large as the gap itself.
