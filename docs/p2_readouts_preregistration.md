# Phase 2, A: ageing read out from its biology, not from a probe trained on Gur — pre-registration

Written 2026-12-15, **before any of the three readouts was computed**. Branch `p2/ageing-readouts`. One attempt.
Deviations go in `docs/p2_readouts_deviations.md`. **Amendment R applies:** the results enter the Dec 22 report whichever
way they point (Results: 2–3 sentences; Methods: one paragraph).

## Why

The main probe is retrained on about 22 Gur people for each held-out pair, and E3 showed this is the main source of
uncertainty. These readouts use **no Gur age label to build the score**: Gur is used only to test it.

## Readouts (one score per person)

| # | Readout | Built from | Expected in old people |
|---|---|---|---|
| R1 (main) | **External transcriptomic clock** | elastic net trained on GTEx v8 sun-exposed skin (lower leg), all people, age = decade midpoint | higher |
| R2 | **Fibroblast identity** (loss of priming, Solé-Boldo et al. 2020) | per cell, margin between distance to the nearest other subtype centroid and distance to its own subtype centroid | lower |
| R3 | **Transcriptional noise** (Enge et al. 2017) | mean pairwise distance between a person's cells within a subtype | higher |

### R1 details

- **Genes:** symbols present in both GTEx and the Gur full-gene counts. A gene is kept if detected in ≥ 10 % of Gur fibroblasts **and** has a GTEx mean CPM ≥ 1.
- **Features:** log1p(CPM), standardised per gene **within each cohort**. GTEx is scaled on GTEx. Gur pseudobulks are scaled across the 53 Gur people. This removes the shift between bulk tissue and fibroblast pseudobulk; only ranks are interpreted.
- **Model:** `ElasticNetCV(l1_ratio=0.5, cv=5, n_alphas=50, max_iter=5000)`.
  - Sanity check: 5-fold cross-validated Spearman in GTEx.
  - Sensitivity: the same clock trained on not-sun-exposed skin.
- **Gur pseudobulk:** the counts of all the person's fibroblasts (all samples), summed.

### R2 and R3 details

- **Preprocessing:**
  - Each Gur fibroblast is downsampled to 500 UMIs (seed 0); cells with fewer are dropped. This removes depth differences.
  - Then log1p(normalised), 2,000 HVGs, and 30 PCs fitted on all kept cells.
  - Subtypes: the atlas labels (12).
- **R2:** subtype centroids are computed **without the person's own cells** (leave-person-out). Margin per cell = (d_other − d_own) / max(d_other, d_own). The person's score is the mean margin within each subtype with ≥ 5 of the person's cells, then the equal-weighted mean over those subtypes.
- **R3:** mean pairwise Euclidean distance between the person's cells within each subtype with ≥ 10 of the person's cells, then the equal-weighted mean over subtypes.

## Tests (same people as the frozen endpoint)

| Test | How |
|---|---|
| **Main:** women, 17 young (< 40) vs 7 old (≥ 60) | AUC (Mann–Whitney) oriented to the expected direction; one-sided p from 10,000 permutations of the labels among the 24 women; 95 % CI from 4,000 bootstraps of people within each group |
| Continuous age | Spearman over the 53 people (oriented); one-sided p from 10,000 permutations of ages within sex |
| **Adjusted** | the score's residual from OLS on log median UMI per cell (before downsampling), log cells per person and samples per person, over the 53 people; then the same two tests |
| Multiplicity | Holm over R1–R3 on the main p |

## Reading rules (stated in advance)

- A readout **detects ageing** only if all three hold:
  - Holm-adjusted main p < 0.05;
  - main AUC CI excludes 0.5;
  - adjusted AUC CI excludes 0.5.
- Otherwise: "not detected". With 7 old women, never "no effect".
- If R1's GTEx cross-validated Spearman is below 0.3, the clock is reported as too weak to apply, and R1 is not interpreted.
- **Report:**
  - The Results get the three AUCs [CI], the p values and the conclusion per rule, labelled "pre-registered 15 December, after the experiment stop".
  - If R1 detects ageing, the Discussion notes that an external clock avoids training on the few old people. Otherwise, it notes that it did not help.
