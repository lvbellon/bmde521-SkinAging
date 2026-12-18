# Phase 2 Q1: does CellANOVA keep age in its corrected genes in blood? Pre-registered 2026-12-18, before any run

**Report rule (Amendment R) applies.** The result goes into the BMDE 521 report whichever way it points, with the
wording fixed in section 6. If it is not finished by the end of 19 December, the report says "not finished".

## 1. Claim under test
The report says that in Gur skin (7 old women), CellANOVA's corrected genes kept the external clock's age signal:
- 0.91 vs 0.81 before integration;
- +0.24 [+0.03, +0.50] over denoising alone.

This tests the claim where there are many old people: the blood designed-confounding benchmark of Amendment 15.

## 2. Data, all fixed earlier
- **Samples:** the 15 benchmark subsamples `~/bmde521_data/blood/conf/{balanced,partial,strong}_s{0..4}.csv`:
  - 316 people (OneK1K + AIDA, CD8 T cells, ≤ 100 cells each);
  - old people split 50/50, 75/25 or 90/10 between the datasets.
- **Genes:** each subsample's raw counts and 3,000 HVGs, exactly as `blood_confounding.load_subsample`.

## 3. Arms: corrected expression per person, all on the subsample's 3,000 HVGs
| Arm | Expression |
|---|---|
| RAW | per-cell counts normalised to 1e4 (no correction) |
| CELLANOVA | CellANOVA corrected genes (`gb.run_cellanova(..., return_denoised=True, denoised_lognorm=True)`), settings of Amendment 15 / section 9 |
| DENOISE | as `p2_clock_denoise.py` (normalize 1e5, log1p, per-gene standardise, PCA 70 fitted on all cells of the subsample, reconstruct, unscale, clip ≥ 0, to per 1e4); no correction |

**CELLANOVA settings (Amendment 15):**
- `integrate_key` = person;
- 10 folds (column `r0`); for fold f, the control pool is the young people **not** in fold f;
- the corrected expression is kept only for fold-f people, so no person's own age chooses their correction.

**Per person:** the mean per-cell expression on the linear scale (expm1 of log1p per 1e4), for each arm.

## 4. Clock (frozen transfer-clock configuration, nothing tuned here)
- GTEx v8 whole blood, ridge, quantile standardisation (`docs/p2_transfer_clock_frozen.md`).
- **Genes:** GTEx genes ∩ the subsample's 3,000 HVGs ∩ genes detected in ≥ 5 % of the subsample's cells.
- **One clock per subsample,** used by all three arms, which each score the same people.

## 5. Endpoint and decision rule
- **AUC:** within-dataset and within-sex AUC of old (≥ 60) vs young (< 40), exactly the benchmark's `within_auc`. Women
  and men are averaged equally, then averaged over the 5 draws of a level.
- **Primary contrast:** Δ = CELLANOVA − RAW, per level.
- **CI:** 95 % percentile CI from 2,000 bootstrap replicates. Each replicate resamples people within each
  dataset × sex × age-group stratum of each draw, then averages over draws.

**Per level:**
- **keeps** if the lower CI bound of Δ > −0.05;
- **loses** if the upper CI bound < 0;
- otherwise **inconclusive**.

**Overall:**
- **confirmed in blood** if "keeps" at all 3 levels;
- **contradicted** if "loses" at any level;
- otherwise **inconclusive**.

**Secondary (descriptive):**
- CELLANOVA − DENOISE and DENOISE − RAW, per level;
- each sex separately;
- the AUC of every arm.

## 6. Report wording, fixed now; numbers filled in from the run
- **Confirmed:** "In blood (316 people per draw), CellANOVA's corrected genes also kept the clock's age signal at every
  confounding level (Δ from x to y; pre-registered 18 Dec.)."
- **Contradicted:** "In blood, its corrected genes lost age at the <level> level (Δ x [lo, hi]; pre-registered 18 Dec.),
  so the skin result did not generalise."
- **Inconclusive:** "In blood the same comparison was inconclusive (Δ x to y; pre-registered 18 Dec.)."
- **Not finished by end of 19 Dec.:** "A blood replication (pre-registered 18 Dec.) was not finished."

## 7. Failures
- **Known issue:** CellANOVA's `calc_TE` can stop with "ARPACK error 3" (Amendment 15, section 9.1). As in the
  exploratory blood run, a failed fold is retried with a new random start (`np.random.seed(attempt)`, attempts 1–5).
  The code is not patched otherwise.
- **A fold that fails 5 times:** that subsample is dropped from CELLANOVA comparisons.
- **A level with fewer than 3 usable draws:** reported as "not run" and does not count towards "confirmed".
- **One run.** Deviations go in `docs/p2_clock_cnova_blood_deviations.md` before any result is read.
