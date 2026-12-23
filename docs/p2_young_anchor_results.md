# Phase 2 A results (2026-12-22): young-anchored correction

All 600 corrections were built (none failed) and all 15 subsamples were scored. Deviations (scheduling only):
`p2_young_anchor_deviations.md`. Tables: `results/tables/p2_young_anchor*.csv` and `.md`.

## Pre-registered verdict: NOT SUPPORTED

Strong level (90/10), linear probe; the first two columns are the difference with its Bonferroni CI.

| ID | Comparison | Women | Men |
|---|---|---|---|
| A1 | MNN young anchors − MNN all anchors | +0.005 [−0.020, +0.027] | −0.019 [−0.047, +0.008] |
| A2 | MNN young anchors − MNN random anchors | +0.007 [−0.026, +0.039] | −0.022 [−0.056, +0.007] |
| A3 | MNN young anchors − scVI | −0.206 [−0.275, −0.150] | −0.253 [−0.349, −0.160] |

- **Choosing young anchors made no difference.** The three MNN arms are within 0.02 of each other at every level.
- **All three MNN arms lost much of the age signal** at partial and strong confounding:

  | Arm at strong | Women | Men |
  |---|---|---|
  | MNN (any anchors) | 0.70 | 0.54–0.56 |
  | No integration (PCA) | 0.91 | 0.86 |
  | scVI | 0.91 | 0.80 |

- **Mixing:** MNN barely mixed the datasets. iLISI was 0.000 to three decimals, the same as no integration;
  scVI scored 0.57.

## Why MNN lost age (checked; not a bug)

- **OneK1K is untouched.** MNN moves only AIDA cells, and the OneK1K cells are bit-for-bit unchanged.
- **Yet OneK1K's AUC fell too,** from 0.92 to 0.72 in women. A change that only moves AIDA cells can affect OneK1K's
  scores only through the probe direction.
- **MNN moved AIDA about halfway.** In the 10-PC space, MNN pairs form only at the edges of the two clouds. AIDA moved
  by 8 units, while a full overlay needs 17.
- **The probe then learns the dataset axis.** With AIDA halfway across and the old people concentrated in OneK1K, the
  probe trained on both datasets learns the dataset axis instead of age.

## Secondary

- **The rigid shift from young anchors kept age at no-integration level,** as the plan predicted. Shift − PCA, with
  every CI including 0 except balanced women:

  | Level | Women | Men |
  |---|---|---|
  | Balanced | +0.016 | +0.003 |
  | Partial | +0.004 | −0.013 |
  | Strong | −0.005 | −0.035 |

- **The rigid shift overlays the dataset centres but leaves the datasets unmixed** (iLISI 0.000).
- **At balanced, young and all anchors are equal** (±0.001), as the plan expected.

## Reading

- In this benchmark, which people anchor the correction matters less than how the correction is applied:
  - a rigid move keeps age but does not mix;
  - a partial, local move (MNN in PC space) neither mixes nor keeps age.
- The report's "Next" idea was to estimate the dataset effect only from people of overlapping ages. It is not
  supported in this simple form. A full model of the dataset effect fitted only on young people is still untested.
- **Limit:** this used MNN in the 10-PC space without cosine normalisation, as the plan specified. fastMNN-style
  normalisation could behave differently.
