# Phase 2, G: scGALA as a booster on scVI and scCobra — pre-registration

Written 2026-12-15, **before any scGALA alignment on project data ran**. A smoke test on random numbers is allowed. Branch `p2/scgala-booster`.

**Status:** Phase 2 only. **No result from this file enters the Dec 22 report** (user decision, 2026-12-15). One attempt. Deviations go in `docs/p2_scgala_deviations.md`.

## Question

The proposal listed scGALA (Jiang et al. 2025) among the over-correction-aware methods of H1. It was never run, because scGALA improves the cell alignment (anchors) of other pipelines rather than producing an embedding of its own.

**When scGALA's anchors, instead of plain MNN anchors, are used to align Gur onto the other fibroblasts in a scVI or scCobra embedding, do they change mixing and the Gur age endpoint?**

## Design

| Item | Value |
|---|---|
| Data | fibroblast-only cells (`combined_hvg_gur_fibro.h5ad`, from branch `p2/fibro-integration`). Reference R = Skin Explorer fibroblasts (10,891 cells). Query Q = Gur (15,393 cells). |
| Base embeddings | `fibro_scvi_seed0..2` and `fibro_sccobra_s0..2` (10-d) from the F experiment |
| scGALA input | X = the base embedding, standardised per dimension within R and within Q, as in scGALA's own MNN replacement `find_mutual_nn_new`. The initial MNN (k = 20) is computed on the L2-normalised base embedding (`transformed=True`). |
| Arm MNN (control) | `get_alignments(..., only_mnn=True)`: the initial mutual nearest neighbours only |
| Arm scGALA | `get_alignments(...)` with the same inputs and scGALA defaults otherwise (out_dim 32, lamb 0.3, min_value 0.9, max_epochs 30) |
| Correction (both arms) | For each anchor (r, q), v = z_R[r] − z_Q[q]. Each Gur cell receives the Gaussian-kernel-weighted mean of the vectors of its 50 nearest anchored Gur cells (distance in the base embedding). Bandwidth = the median of those 50 distances over all Gur cells. R is unchanged. |
| Arms evaluated | base, base + MNN, base + scGALA, for scVI and for scCobra (3 seeds each) |

## Evaluation

Uses `scripts/p2_eval_common.evaluate`, which is the same as in F:
- frozen Gur women endpoint;
- 119-pair permutation p;
- person-bootstrap CIs, paired over people;
- continuous age;
- iLISI and Gur mixing.

The reference family is "scVI (base)". The paired differences that matter are scGALA − MNN and scGALA − base, for each base method.

## Pre-stated reading rules

- **G1 (mixing):** report the Gur mixing and iLISI of the three arms. scGALA "improves alignment" if its Gur mixing is above the MNN arm's for both base methods.
- **G2 (age):** scGALA "keeps more age than MNN" only if the scGALA − MNN CI (linear) is above 0. It "loses age" only if that CI is below 0. Otherwise: not detected (7 old women).
- **Feasibility:** if scGALA fails to install or run on the Mac, or takes more than 2 h per alignment, record it as a deviation. That counts as a result about scale.
