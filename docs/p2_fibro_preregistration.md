# Phase 2, F: fibroblast-only integration — pre-registration

Written 2026-12-15, **before any integration in this file ran**. Branch `p2/fibro-integration`.

**Status:** Phase 2 only. **No result from this file enters the Dec 22 report** (user decision, 2026-12-15). One attempt per method. Deviations go in `docs/p2_fibro_deviations.md`.

## Question

In the full-tissue integration, scCobra placed only 5 % of Gur cells next to fibroblasts and scored −0.17 [−0.34, −0.01] vs scVI on the Gur endpoint. CellANOVA scored −0.30. Gur holds only fibroblasts, while the other datasets hold every cell type. Under this label shift, aligning datasets can push Gur cells onto other cell types (Zhao et al. 2019).

**Does the loss shrink when every dataset holds only fibroblasts?**

## Data

| Item | Value |
|---|---|
| Cells | `combined_hvg_gur.h5ad`, `cell_type == "Fibroblasts"`: 26,284 cells, 201 donors, 22 datasets |
| Gur's share | Gur is 15,393 of the cells (59 %; it was 18 % in full tissue). The design accepts this and records it as a difference from full tissue. |
| Genes | the same 3,000 HVG; genes missing in Gur stay at 0 |
| Batch | dataset; Gur ages never enter training |

## Methods (10 dimensions, same code as `scripts/run_gur_external.py`)

| Method | Runs |
|---|---|
| No integration (PCA, 10 PCs) | 1 |
| Harmony on 10 PCs | seeds 0–2 |
| scVI (2 layers, NB, early stopping) | seeds 0–9 |
| CellANOVA | 1; control pool rule `gpu_baselines.cellanova_control_pool`, computed on the non-Gur fibroblast datasets |
| scCobra | seeds 0–2 (seed = 124 + i), max_iteration 30,000 |

Embeddings are saved to `~/bmde521_data/processed/embeddings_gur_fibro/`.

## Evaluation (identical to the frozen endpoint)

| Measure | How |
|---|---|
| Main | Gur women, 17 young vs 7 old; leave-pair-out donor AUC; linear probe (kNN as sensitivity) |
| CI | person bootstrap with fixed pair outcomes (4,000), families over seeds, as `scripts/gur_person_ci.py` |
| p | 119-pair null with 200 within-women permutations (engine of `scripts/p2_eval_checks.py`, same permutation seeds) |
| Continuous age | leave-one-person-out ridge, Spearman over 53 people, ages permuted within sex (200) |
| Mixing | iLISI (`metrics.scib_table`); Gur mixing = share of each Gur cell's 30 nearest neighbours from other datasets (mean over Gur cells) |

## Pre-stated reading rules

- **F1 (label shift):** the label-shift explanation is supported for scCobra if **both** hold:
  - (a) scCobra fibroblast-only minus scCobra full tissue ≥ 0 (point estimate; same people);
  - (b) the fibroblast-only scCobra − scVI CI includes 0.
- **F2 (CellANOVA):** no prediction. Report the CellANOVA − scVI difference as is.
- **F3 (whole picture):** report every method's fibroblast-only minus full-tissue difference. Full-tissue values come from `gur_person_ci.csv` (frozen). Differences are paired over people, but the two settings come from different runs. The differences are descriptive.
- With 7 old women, a null result is uninformative. Write "not detected", never "no effect".
