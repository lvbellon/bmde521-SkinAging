# Phase 2: does integration remove the clock's age signal? + leave-one-out. Pre-registered 2026-12-17, before running

Under Amendment R: results go in the Dec 22 report whichever way they point, labelled "pre-registered 17 December".
If they are not finished by Dec 19, the report says "not finished".

## Experiment I: GTEx clock before vs after scVI integration (Gur, 17 young vs 7 old women)

**Why.** The GTEx sun-exposed skin clock is the one readout that detects age in Gur (AUC 0.82). Applying it to Gur's
expression before and after scVI integration asks directly whether integration removes age that an external model
can read.

**Clock.** Same as R1 (elastic net, l1_ratio 0.5, 5-fold CV over 50 alphas, GTEx v8 sun-exposed lower leg, decade
midpoints), refitted on the genes in the integration's 3,000 genes that also have GTEx mean CPM >= 1 and are detected
in >= 10 % of Gur cells (264 genes). The clock is fitted on GTEx only, never on Gur. GTEx CV Spearman is reported.

**Arms** (same Gur cells, same 264 genes, same clock; per person: mean over cells of per-cell CPM over the 3,000 genes,
log1p, each gene z-scored across Gur people):
- **RAW:** Gur counts from `combined_hvg_gur.h5ad`.
- **SCVI:** scVI retrained with the project's unchanged settings (`src/gpu_baselines.run_scvi`, batch = dataset,
  10 latent dims, 2 layers, NB), seeds 0, 1 and 2. Expression is decoded for Gur cells with
  `get_normalized_expression(transform_batch="Gur_2022_external", library_size=1e6, n_samples=25, return_mean=True)`,
  so the only difference from RAW is passing through the integrated latent space.
- **SCVI-REF (secondary):** as SCVI, seed 0, decoded into the largest Skin Explorer dataset
  (Dunlap_Rao_JCIInsight_2022), i.e. fully moved into another dataset's frame.

**Primary estimand.** ΔAUC = AUC(SCVI, seed 0) − AUC(RAW), with a paired person-bootstrap 95 % CI (4,000 resamples of
young and old women). Each arm also gets a one-sided permutation p (10,000).

**Reading.**
- **Uninformative:** if RAW AUC < 0.70, because the 264-gene clock is too weak (stated before running).
- **Integration removed age:** if the Δ CI lies entirely below 0.
- **No detected loss:** if the CI includes 0. Report the CI width; this is not proof of no loss.
- **Integration increased it:** if the CI lies above 0.

**Secondary:**
- the seeds 1–2 Δ;
- SCVI-REF;
- every arm after adjusting for the technical covariates (log median UMI, log cells, samples per person), as R1;
- Spearman with age over all 53 people.

**Not done:** the retrained scVI is checked against nothing else, because the saved run kept only its embedding. It
uses the same code and seed, but training on MPS is not bit-for-bit reproducible.

## Experiment L: leave-one-out of the reported clock AUC (R1, full 1,284-gene clock, unchanged)

For each of the 24 tested women: remove her, redo the within-Gur gene standardisation without her, rescore, and
recompute AUC on the remaining 23 (7 + 16 or 6 + 17). Report:
- the min, median and max AUC;
- which person gives the min;
- the permutation p at the min (10,000);
- the same for the adjusted score.

Descriptive only, no pass/fail.

**One run.** Deviations are logged in `docs/p2_clock_integration_deviations.md` before results are read.
