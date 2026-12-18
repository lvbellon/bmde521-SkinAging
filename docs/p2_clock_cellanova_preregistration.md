# Phase 2: GTEx clock on CellANOVA-corrected expression. Pre-registered 2026-12-17, before running

Under Amendment R this goes in the Dec 22 report whichever way it points, labelled "pre-registered 17 December". If it is
not finished by Dec 19, the report says "not finished".

**Why.** It extends `p2_clock_integration` (scVI: 0.81 before vs 0.72 after, −0.08 [−0.45, +0.29]) to CellANOVA. CellANOVA
is the over-correction-aware method in H1, and the only one that outputs corrected genes.

**Fixed (identical to `p2_clock_integration`):**
- the same 264-gene GTEx sun-exposed clock;
- the same RAW arm and person scores (read from `results/tables/p2_clockint_person.csv`);
- the same 17 young vs 7 old women, bootstrap (4,000) and permutations (10,000).

**CELLANOVA arm.**
- Run `src/gpu_baselines.run_cellanova` once on `combined_hvg_gur.h5ad` (all 86,522 cells), with the control pool of the
  reported CellANOVA run (`embeddings_gur/cellanova_d10.json`) and `return_denoised=True, denoised_lognorm=True` (log1p
  counts per 1e4).
- For the Gur cells: expm1 × 100 (counts per million), mean per person over cells, log1p on the clock genes, each gene
  z-scored across Gur people, then the clock.

**Primary estimand.** ΔAUC = AUC(CellANOVA) − AUC(RAW), paired person bootstrap 95 % CI.
- **Integration removed age:** if the CI lies entirely below 0.
- **No detected loss:** if the CI includes 0.
- **Increased:** if the CI lies above 0.

**Secondary:**
- CellANOVA − scVI seed 0;
- covariate-adjusted versions of both;
- Spearman with age over 53 people.

**One run.** No seeds: CellANOVA's correction is deterministic given the control pool. Deviations are logged before
results are read.
