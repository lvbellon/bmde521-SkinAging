# Phase 2: is CellANOVA's clock gain from correction or from denoising? Pre-registered 2026-12-18, before running

Under Amendment R this goes in the Dec 22 report whichever way it points, labelled "pre-registered 18 December". If it is
not finished by Dec 19, the report says "not finished".

**Why.** On CellANOVA's corrected genes the GTEx clock scored 0.91, against 0.81 on raw expression
(`p2_clock_cellanova`). CellANOVA both removes dataset effects and denoises: it reconstructs cells from 70 main
components. Denoising alone could raise a person-level score. The report now says CellANOVA's corrected genes kept the
clock's age signal, so this checks that the claim is not a denoising artefact.

**DENOISE arm (denoising without batch correction):**
- CellANOVA's own preprocessing on all 86,522 cells of `combined_hvg_gur.h5ad`: per-cell normalise to 1e5, log1p,
  scale each gene (scanpy `pp.scale`).
- PCA with 70 components (CellANOVA's `dim_ME`; randomized solver, seed 0), fitted on all cells.
- Reconstruct, undo the scaling, clip at 0.
- Then exactly CellANOVA's conversion and our pipeline: log1p per 1e4, then expm1 × 100 (per 1e6), mean per person, log1p
  on the same 264 clock genes, z-score across Gur people, same clock.

This approximates CellANOVA's main-effect step. It is not its exact internals: CellANOVA computes the main effect in a
Harmony-integrated space.

**Comparisons** (paired person bootstrap, 4,000; same RAW, scVI s0 and CELLANOVA scores, read from
`p2_clockcnova_person.csv`):
- DENOISE − RAW;
- CELLANOVA − DENOISE (key);
- the same after covariate adjustment.

**Reading (point estimates; every CI will be wide with 7 old women, so it is reported too):**
- **Denoising explains the gain:** DENOISE ≥ CELLANOVA − 0.05.
- **Correction-specific:** DENOISE ≤ RAW + 0.05 and CELLANOVA − DENOISE ≥ 0.05.
- **Mixed:** anything else.

**One run.** Deviations are logged before results are read.
