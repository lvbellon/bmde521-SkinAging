# Phase 2, H: CellANOVA recovery on top of scVI, scCobra and the scCobra dataset adversary — pre-registration

Written 2026-12-21, about 21:30, **before any combined embedding was computed on project data**. A smoke test on a tiny
subsample is allowed and its output is thrown away. Branch `p2/cellanova-combo`. Deviations go in
`docs/p2_cellanova_combo_deviations.md`.

**Status:** this runs after the Dec 14 experiment stop and the night before the Dec 22 deadline. **Amendment R applies.**
The results go into the report whichever direction they point, if they finish in time and the author decides they fit.
If they don't, they are reported in the repository as Phase 2. One attempt per arm.

## Question

The report compares integration methods side by side. CellANOVA (Zhang et al. 2025) always ran on its own Harmony step.
Two questions follow:
- Does CellANOVA's signal recovery keep more donor age when it starts from a different integration?
- In blood, scCobra's dataset adversary mixed datasets better than scVI at equal age AUC (Amendment 17). Does adding
  CellANOVA's recovery to it keep more age when age follows dataset?

## The combination (all arms)

CellANOVA's `calc_ME` does three things:
1. It runs Harmony.
2. It sets the cell-state matrix `Cmat` to the left singular vectors of the Harmony reconstruction.
3. It fits the main effect `Mmat` by per-batch regression of the scaled data on `Cmat`.

Here only steps 1 and 2 change: `Cmat` = the left singular vectors of the column-centred **external embedding**, all 10
dimensions (`numpy.linalg.svd`, thin). Step 3 uses CellANOVA's own `fit_M`. Everything after that is unchanged:
`calc_BE`, `calc_TE`, preprocessing, the control pool and the output (PCA, 10 components, of the `denoised` layer). The
code path is `src/gpu_baselines.run_cellanova(..., cell_state=Z)`. With `cell_state=None` it is byte-for-byte the old
function.

**Known deviation from CellANOVA's design:** its default `Cmat` has 70 linear dimensions. Here `Cmat` has 10, and it
spans a nonlinear embedding's coordinates. A fold that fails with ARPACK error 3 is retried with a new random start
(`np.random.seed(attempt)`, attempts 1–5), as in the exploratory blood CellANOVA run of 2026-12-11.

## Skin arms (Gur endpoint)

| Arm | Cmat from | Members |
|---|---|---|
| CellANOVA on scVI | `scvi_seed0..9` (the frozen scVI family) | 10 |
| CellANOVA on scCobra | `sccobra_s0..2` | 3 |
| Comparators (not rerun) | scVI (10 seeds), scCobra (3 seeds), CellANOVA (Harmony; `cellanova_d10`) | |

Data, control pool and settings are those of the frozen CellANOVA Gur run (`scripts/run_gur_external.py`):
- data `combined_hvg_gur.h5ad`, batch = dataset;
- control pool = `cellanova_control_pool` on the Skin Explorer datasets;
- Gur ages are never used.

**Evaluation** is the frozen Gur women endpoint (17 young vs 7 old women, leave-pair-out donor AUC, linear main, kNN
sensitivity), computed with `scripts/p2_eval_common.evaluate`:
- 119-pair null, 200 within-women permutations;
- 4,000 person bootstraps with pair outcomes fixed, paired over people;
- iLISI and Gur mixing.

The bootstrap that retrains the probe (500 draws, `p2_eval_checks.boot_task`, the same draws as E3) is added for the
comparisons below.

**Comparisons** (linear; kNN reported alongside):
- **S1:** CellANOVA on scVI − scVI
- **S2:** CellANOVA on scCobra − scCobra
- **S3:** CellANOVA on scVI − CellANOVA (Harmony)

**Reading rule (frozen rule of the report):** a difference counts only if **both** CIs exclude 0, the fixed-outcome one
and the retrained one. Otherwise it is "not detected (7 old women)".

## Blood arms (designed confounding, CD8 T cells, OneK1K + AIDA)

| Arm | What | Runs |
|---|---|---|
| scCobra-adv | Amendment 17 code (`blood_sccobra_ca.run_ca`, `conditional=False`, λ_adv = 1, same seed). Uses no age. | strong: the existing A17 embeddings, not retrained. **New:** balanced and partial, 5 draws each |
| CellANOVA on scCobra-adv | per CV fold, as in the blood CellANOVA run (integrate_key = person, control pool = training-fold young people), `Cmat` = the draw's scCobra-adv embedding | 3 levels × 5 draws × 10 folds |
| Comparators (not rerun) | scVI (Amendment 15 scores), CellANOVA (Harmony; exploratory 2026-12-11 embeddings) | |

**Scoring** is the Amendment 15/17 code:
- out-of-fold person scores (`blood_confounding.cached_oof`);
- within-dataset AUC per sex;
- 4,000 bootstraps of draws and people within dataset × sex (seed 21), all arms on the same resamples.

**Comparisons** (per sex; linear main, kNN alongside; Bonferroni over the 3):
- **B1:** CellANOVA on scCobra-adv − scCobra-adv, at strong
- **B2:** CellANOVA on scCobra-adv − scVI, at strong
- **B3:** the loss from balanced to strong (strong − balanced), CellANOVA on scCobra-adv minus scCobra-adv. This asks
  whether the combination loses less age as confounding rises.

**Reading rule:** "keeps more age" only if the Bonferroni CI is above 0 **in both sexes**. "Loses age" only if it is below
0 in both. One sex alone is reported as one sex. Mixing (iLISI, robust ARI; fold 0 for fold arms) is reported against
scVI's, with the selection rule as in A15–A17.

## Order and stop rules

1. Blood strong-level CellANOVA on scCobra-adv first, so that B1 and B2 exist early. It runs in parallel with the skin
   arms and with the new scCobra-adv runs (balanced, partial).
2. Then CellANOVA on the new scCobra-adv embeddings. Then scoring.
3. **Deadline: 2026-12-22, 09:00.** Anything unfinished is reported as not done, with the draws that did finish. A blood
   fold over 1 h or a skin run over 1 h drops that arm, with a note.
4. No settings are tuned after any result is seen. Any change goes in the deviations file before it runs.
