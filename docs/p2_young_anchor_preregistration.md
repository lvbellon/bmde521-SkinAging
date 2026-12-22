# Phase 2 A: young-anchored correction — pre-registration

Written 2026-12-22, **before any code for it ran**. Branch `p2/young-anchor`. Script: `scripts/p2_young_anchor.py`.

## Question

The report's "Next" paragraph proposes estimating the dataset effect only from people of overlapping ages. In the
blood benchmark, every dataset has young people, while the old people follow the dataset (90/10 at the strong
level). **If the correction is learned only from young people in both datasets, does it keep more age than the same
correction learned from everyone?**

CellANOVA already restricts its control pool to young people, but it starts from a Harmony integration of all cells,
which may remove age before the pool is used. This experiment isolates the anchor choice inside one simple method.

## Data

- **Benchmark:** the Amendment 15 designed-confounding benchmark. Blood CD8 T cells from OneK1K and AIDA. Each level
  has 5 draws of 316 people, with the same people, folds and HVG as Amendment 15.
- **Starting space:** each subsample's `pca_d10`, the label-free 10-PC space of the No-integration arm.

## Arms

All arms are trained per CV fold (repeat 0, 10 folds). Anchors come **only from training-fold people**. AIDA
(dataset 2) is corrected onto OneK1K (dataset 1).

| Arm | Anchor people (training folds only) | Correction |
|---|---|---|
| `mnn_young` | young people (18–39) of both datasets | MNN, below |
| `mnn_all` | all people | same |
| `mnn_random` | random people, same number per dataset as `mnn_young`, ages ignored (seed = fold) | same |
| `shift_young` | young people | one rigid shift: OneK1K mean minus AIDA mean of the anchor people's person means |

**MNN correction:**
1. Find mutual nearest neighbours (k = 20, Euclidean) between the anchor cells of the two datasets.
2. For each anchored AIDA cell, compute one vector: the mean of (OneK1K partner − AIDA cell).
3. Every AIDA cell moves by a Gaussian-kernel average of the vectors of its 50 nearest anchored AIDA cells
   (bandwidth = median distance). This is the same `correct()` as `scripts/p2_scgala_eval.py`.

**Comparators** are already scored in Amendment 15 and are not rerun: No integration (PCA), Harmony and scVI.

## Readout

Same as Amendment 15:
- within-dataset person AUC, per sex, averaged over the two datasets;
- linear probe as primary, kNN as sensitivity;
- 4,000 bootstraps resampling draws and people (seed 22);
- mixing (iLISI) and robust k-means ARI on fold 0.

## Pre-registered comparisons

Strong level, linear probe, each sex. Bonferroni over 3 (two-sided level 0.05/3).

| ID | Comparison | Reading |
|---|---|---|
| **A1** | `mnn_young` − `mnn_all` | young anchors keep more age than all anchors |
| **A2** | `mnn_young` − `mnn_random` | the gain is due to the anchors' ages, not their number |
| **A3** | `mnn_young` − scVI | the young-anchored correction keeps more age than scVI |

## Decision rule

- **Supported** ("young anchors protect age"): A1 and A2 have Bonferroni CIs above 0 in **both sexes**, and
  `mnn_young` mixes datasets better than no integration (mean iLISI above PCA's at the strong level).
- **Partly supported:** the same holds in one sex only. This is reported as such, not as support.
- **Not supported:** otherwise.
- A3 is reported in every case. "Better than scVI" requires A3's Bonferroni CI above 0 in both sexes.

## Secondary (descriptive, no claims)

- The balanced and partial levels. At balanced, the young-anchor and all-anchor arms are **expected to be similar**,
  because the ages are not confounded with dataset.
- The kNN probe.
- `shift_young`.
- `mnn_young` − PCA, the cost relative to no integration.

## Expected limitation, stated now

A rigid shift (`shift_young`) leaves each dataset's internal geometry unchanged. Its within-dataset AUC can change
only through the probe direction, so it is expected to score close to PCA. It is included as the simplest anchored
baseline, not as a candidate method.

## Failures and deviations

- **Too few anchors:** if a fold finds fewer than 100 MNN pairs, that fold's arm is marked failed. The arm is scored
  only if all 150 folds succeed.
- **Deviations** go to `docs/p2_young_anchor_deviations.md`.
- **Reporting:** results are reported whichever way they point (Amendment R). They are a Phase 2 follow-up and are
  not edited into the submitted report.

## Note added 2026-12-22, before any run

The author decided that this result **may enter the report**, whichever way it points (Amendment R). It enters as a
pre-registered follow-up, labelled with this file's date. This replaces any sentence above that says results stay out
of the report.
