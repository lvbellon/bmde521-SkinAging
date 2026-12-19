# Phase 2 Q3: transfer-clock power in CD4 T cells and monocytes. Pre-registered 2026-12-18, before any data download

**Not part of the BMDE 521 report.** The transfer clock is not in the report, and this tests no claim in it.

## Background and the claim under test
- Both pre-registered **accuracy** tests in CD8 T cells failed (docs/p2_transfer_clock_results.md,
  docs/p2_tc_small_old_results.md). This study does not retest accuracy as a claim.
- The CD8 small-old test suggested a **power** advantage: higher detection rate with 2–3 old people, in 11 of 12
  settings. That was secondary, on cohorts already seen. This is its confirmation, on cell types never analysed with the
  transfer clock.

## Data (downloaded after this file is committed)
- **Source:** CELLxGENE Census 2025-11-08, same datasets and rules as `scripts/blood_download.py` (OneK1K, AIDA, lupus
  controls; normal; primary data; at most 100 cells per person, seed 0; people with < 20 cells dropped).
- **CD4:** cell type contains "CD4" and "T cell".
- **Monocytes:** cell type contains "monocyte".

## Method, frozen; nothing is tuned on these cell types
- **TC:** the configuration frozen on CD8 OneK1K (`docs/p2_transfer_clock_frozen.md`): GTEx whole blood, genes detected
  in >= 5 % of the target cohort's cells, ridge, quantile standardisation.
- **A1:** the probe trained on the small cohort, exactly as before (leave-pair-out, PCA <= 50 on 2,000 most variable
  genes, logistic C = 0.1).
- **A3:** the Peters 2015 signature, as before.
- **Draws:** 17 young (< 40) + k old (>= 60), k in {2, 3, 5, 7}, 200 draws each, each repeated with ages shuffled within
  sex; seeds `default_rng([2028, cell type, cohort, sex, k, shuffled, d])`. Every method uses the same 20 label
  permutations per draw (p < 0.05 = beats all 20).

## Primary (per cell type): AIDA women, k = 3
The power claim is **confirmed** for a cell type if both hold:
- TC power − A1 power > 0, with its 95 % CI excluding 0 (Wald interval for a difference of two proportions over 200
  independent draws);
- TC false-positive rate <= 0.07.

**Overall:**
- confirmed in both cell types → "confirmed";
- in one → "partly confirmed";
- in none → "not confirmed".

## Secondary (descriptive)
- k = 2, 5, 7;
- AIDA men, OneK1K women and men, lupus-control women;
- mean AUC and wins vs A1;
- A3.

**One run per cell type.** Deviations are logged in `docs/p2_tc_celltypes_deviations.md` before results are read.
