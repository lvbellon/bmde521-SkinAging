# Phase 2, eval checks (E1–E3): pre-registration

Written 2026-12-15, **before any code for these checks ran**. Branch `eval/p2-eval-checks`.

**Status:** Phase 2 work. The user decided on 2026-12-15 that **no result from this file enters the Dec 22 report**.
The analyses use embeddings that already exist; no model is retrained. Each check runs once. Any deviation is recorded
in `docs/p2_eval_deviations.md`.

## Common setup (identical to the frozen main endpoint)

| Item | Value |
|---|---|
| Data | `combined_hvg_gur.h5ad`, Gur cells at the person level (`src/gur.to_person_level`) |
| People | 17 young women and 7 old women (test pairs, 119). Training uses every other young or old person, including the 6 young men. |
| Probes | linear (logistic regression, C = 0.1) and kNN (k = 30), from `src.metrics`; donor- and group-balanced weights |
| Embeddings | `reference_gur_pca50`, `reference_gur_pca10`, `unintegrated_pca_d10`, `harmony_d10_s0..2`, `cellanova_d10`, `sccobra_s0..2`, `scvi_seed0..9`, `scvi_age2_la10_ad0` (+ `_s1.._s9`) |
| Families | a family = the seeds of one method, as in `scripts/gur_person_ci.py` |

## E1. Permutation null on all 119 pairs

- **Why:** the frozen-plan null scored each permutation on 30 random pairs, which makes the p-value conservative.
- **How:** use 200 within-women permutations of the "old" label. Choose 7 of the 24 women as old; the men stay young. Use the same permutation seeds for every method. For each permutation, score the donor AUC on all 119 pairs of that permutation, exactly as the observed AUC.
- **Family statistic:** the mean AUC over the family's seeds. The family null applies the same permutation to every seed and averages over seeds.
- **p-value:** (1 + #null ≥ observed) / (1 + 200).
- **Output:** `results/tables/p2_null119.csv`.
- **Reading rule:** the main endpoint "passes" a method only if p < 0.05 **and** the frozen person-bootstrap CI excludes 0.5. Report every method whatever the result.

## E2. Probe adjusted for per-person technical covariates

- **Why:** samples per person (ρ 0.49), cells per person (0.35) and median UMI (0.30) rise with age in Gur. scVI's kNN AUC (0.92) is above Gur alone (0.69).
- **Covariates (no age information):**
  - per cell: log1p(`n_counts`);
  - per person: log(number of the person's Gur cells) and the number of the person's samples.
- **How:**
  - **E2a, adjusted embedding:** within the Gur young-and-old cells, replace each embedding dimension by its residual from an OLS fit on the 3 covariates plus an intercept. The fit uses all those cells and no labels. Then score the main endpoint as usual, with the E1 null (119 pairs, 200 permutations).
  - **E2b, covariates only:** use the 3 covariates as the "embedding". This measures how much old vs young separation the technical covariates carry on their own.
- **Methods:** `reference_gur_pca50`, `reference_gur_pca10`, `unintegrated_pca_d10`, `harmony_d10_s0`, `cellanova_d10`, `sccobra_s0`, `scvi_seed0..2`.
- **Output:** `results/tables/p2_adjusted.csv`.
- **Reading rule (stated in advance):**
  - If the scVI − Gur alone (50 PCs) kNN gap (+0.23 unadjusted) shrinks to a CI that includes 0 after adjustment (E3 bootstrap of the adjusted embeddings, scVI seeds 0–2), part of scVI's advantage was technical.
  - If E2b reaches AUC ≥ 0.70, the endpoint is sensitive to technical covariates.

## E3. Bootstrap that retrains the probe

- **Why:** the frozen CI held the pair outcomes fixed, so it left out the variability of the training set.
- **How:** B = 500 draws. In each draw:
  - Resample the 17 young women, the 6 young men and the 7 old women with replacement, separately by group.
  - Test pairs are the distinct (young woman, old woman) pairs in the draw. Each pair is weighted by the product of its two people's multiplicities.
  - For each pair, train the probe on all drawn people except the two held-out people (every copy is removed). Each copy of a person counts as one person in the balanced weights, so a person drawn m times has weight m.
  - Draw AUC = weighted mean of the pair outcomes.
- **Families:** in each draw, one seed is drawn at random per family.
- **Differences vs scVI:** paired, using the same people in each draw.
- **Methods:** `reference_gur_pca50`, `reference_gur_pca10`, `unintegrated_pca_d10`, Harmony, CellANOVA, scCobra, scVI, scVI-Age v2 (families as above); linear and kNN.
- **Output:** `results/tables/p2_retrain_boot.csv` (percentile 95 % CI per method and per difference vs scVI).
- **Reading rule:** compare the CI widths with the frozen fixed-pair CIs. A difference vs scVI "holds" only if its retrained CI excludes 0.

## Amendment R (2026-12-15, 09:25): results enter the Dec 22 report

Written before any summary of results was computed or read. At this time E1 had written raw arrays that nobody had opened; F and G had only produced embeddings.

**What changed:** the user changed the earlier decision ("Phase 2 only"). The results now go into the Dec 22 report.

**Rule:** every pre-registered result below goes in **whichever direction it points**. It is labelled "pre-registered on 2026-12-15, after the Dec 14 experiment stop".

| Result | Where in the report | Wording rule |
|---|---|---|
| E1, 119-pair p | next to every main-endpoint AUC (text and Table 1); replaces the 30-pair p | "kept / detected" only if the frozen CI excludes 0.5 **and** the 119-pair p < 0.05 |
| E3, retraining CI | the "Diff. vs scVI" column of Table 1 also shows the retrained CI | "lower / higher than scVI" only if **both** CIs exclude 0; otherwise "not confirmed" |
| E2, adjusted probe | one sentence (adjusted scVI − Gur alone kNN gap; covariates-only AUC) | as pre-registered; the Limitations sentence is updated to match |
| F, fibroblast-only | 1–2 sentences in the skin Results; the label-shift sentence becomes "supported" or "not supported" per rule F1 | as pre-registered |
| G, scGALA | 1 sentence; "scGALA was not run" in the Methods and the proposal paragraph is replaced | as pre-registered (G1, G2) |
| Unfinished by 2026-12-19 | reported as "not finished" | – |

The 5-page limit holds: other text is cut to make room. Results are never dropped for space.
