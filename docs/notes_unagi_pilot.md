# UNAGI pilot ("virtual skin ageing"): analysis notes for the report

Written 2026-12-03 (branch `unagi/pilot`). **Note 2026-12-05: Gur's 91 "donors" are 91 samples from 53 people (see notes_weak_age_signal.md, correction); stage shuffles and per-donor composition tests below are at sample level.** Design C (see handoff): main run A on Gur 2022 (one study, 91 donors,
fibroblasts, 3 stages young 18-39 / middle 40-59 / old >= 60), then the same pipeline on integrated inputs B0 raw,
B1 CellANOVA, B2 scVI-Age (fibroblasts of our datasets). Same UNAGI settings for every run (`scripts/run_unagi.py`).
Framed as a pilot / Phase 2 preview.

## 1. Runs

| Run | Cells | Genes | Status |
|---|---|---|---|
| A `gur` | Gur, 15,393 cells, 91 donors, 12 fibroblast subtypes (atlas `cluster_robust`) | 2,500 HVG chosen in Gur | done |
| B0 `int_raw` / B1 `int_cellanova` / B2 `int_scviage` | fibroblasts of our datasets (no Gur, Ji, Boothby) | our 3,000 HVG | done |
| A' `gur_hvg3000` | same Gur cells as A | our 3,000 HVG (as B) | done (added 2026-12-03: A and B share only 449 genes) |
| Control `gur_shuffled` | A with donor stages permuted across donors (same counts per stage) | as A | done (`scripts/unagi_make_shuffled.py`; 38% of donors keep their true stage by chance) |

## 2. Does an integrated input reproduce the Gur run? (`scripts/unagi_compare.py`, `results/tables/unagi_compare.csv`)

A and B share only 449 of their genes, so most compounds / pathways are scored on different gene sets. Comparable =
same in-data target genes (compounds) or >= 50% overlap of in-data genes (pathways).

| Pair | Compounds comparable | Spearman of scores | Significant in both / either-run | Pathways comparable | Spearman | Significant in both |
|---|---|---|---|---|---|---|
| A vs B0 raw | 18 | 0.80 | 4 (A 5, B 5) | 96 | 0.86 | 23 (A 25, B 27) |
| A vs B1 CellANOVA | 18 | 0.66 | 4 (5, 5) | 96 | 0.85 | 23 (25, 30) |
| A vs B2 scVI-Age | 18 | 0.66 | 5 (5, 6) | 96 | 0.78 | 21 (25, 27) |
| B0 vs B1 | 217 | 0.90 | 36 (42, 36) | 2,304 | 0.94 | 330 (441, 435) |
| B0 vs B2 | 217 | 0.92 | 30 (42, 33) | 2,304 | 0.92 | 364 (441, 525) |

Reading: where the gene sets match, integrated inputs reproduce the Gur ranking well (rho 0.66-0.86); the low overlap
of the raw top-50 lists comes from the different gene universes, not from disagreement. Integration method changes the
ranking little (B0/B1/B2 rho 0.88-0.94), but the very top of the pathway list is unstable (top-20 Jaccard 0.08-0.25
among 2,304 pathways with near-equal scores): report rank correlations and sets of significant items, not top-k lists.
Caveat: many items are "significant" (Gur: 222 of 2,352 pathways; B: 435-525); the shuffled control (pending) tells
whether these p-values mean an ageing effect: they do not (section 4). Section 5 compares on identical genes.

## 3. Trajectory: subtype composition shifts with age (`scripts/unagi_composition.py`)

Gur subtype shares per donor vs age (91 donors, 2,000 permutations, BH q):

| Subtype | Share young -> middle -> old | rho with age | q |
|---|---|---|---|
| A1 | 15% -> 19% -> 22% | +0.37 | 0.018 |
| A4 | 7% -> 8% -> 12% | +0.30 | 0.032 |
| C3 | 3.6% -> 2.0% -> 1.3% | -0.30 | 0.021 |
| C2, C1 | 5.0 -> 2.8%; 8.4 -> 5.2% | -0.26, -0.23 | 0.05, 0.08 |
| B4 (largest, 35%) | 35% -> 36% -> 31% | -0.19 | 0.15 |

A1 has the highest CTSK, MMP2 and DCN of all subtypes (`unagi_gur_subtype_markers.csv`). This resolves the direction
puzzle (`unagi_gur_direction_check.csv`): over all fibroblasts these genes RISE with age (donor-level rho 0.22-0.26)
because A1 expands, while inside A1 / A3 they FALL (rho -0.03 to -0.19), which is what UNAGI's within-path (iDREM)
tendencies report (Simpson's paradox). So UNAGI's drug directions refer to within-state change, not to bulk change.
Report both levels. Consistent with the nonlinear-probe result (`docs/notes_weak_age_signal.md`): ageing acts as
local, subpopulation-level shifts more than along one axis.

## 4. Shuffled-age control: UNAGI's scores do not depend on age (`scripts/unagi_label_check.py`)

Same Gur cells and settings as A, but donor stages permuted across donors. Tables: `unagi_compare_gur_gur_shuffled.csv`,
`unagi_label_dependence.csv`. Note: the run was killed once at the final step (two analyses in parallel on 24 GB);
training had finished, so the analysis was rerun alone with `--skip-training`.

| | Compounds (138) | Pathways (2,352) |
|---|---|---|
| Significant (padj < 0.05), real ages / shuffled | 9 / 11 | 222 / 264 |
| Significant in both | 9 | 204 |
| Spearman of scores, real vs shuffled | 0.89 | 0.97 |
| Same, after removing gene-set size | 0.88 | 0.93 |
| Top-20 overlap (Jaccard) | 0.60 | 1.00 |
| Spearman of score with gene-set size (real / shuffled) | 0.21 / 0.23 | 0.72 / 0.73 |
| Same `drug_regulation` column | 100% | 100% |
| Same `idrem_suggestion` column (direction along the trajectory) | 44% | 11% |

Reading:
- The perturbation scores, their ranking and their significance are essentially the same with random ages. They
  measure how strongly perturbing a gene set moves cells in the latent space (a property of the gene set and of the
  cell states), not an effect of ageing. Pathway scores also largely follow the number of genes (rho 0.72).
- The p-values are tested against random gene sets, not against random age labels, so "significant" does not mean
  "age-related". With shuffled ages there are as many (or more) significant items.
- The only age-dependent output is the direction (`idrem_suggestion`: which way the genes change along the young ->
  old trajectory), which changes for most items when ages are shuffled. That is where any age information sits.
- Consequence for the report: UNAGI's "anti-ageing" compound / pathway rankings cannot be read as age-specific in this
  pilot. Any claim needs (a) a shuffled-label null for every run and (b) the trajectory directions, not the scores.
- Caveat (first run): one permutation only, and 38% of donors kept their true stage.

### 4b. Four shuffles (2026-12-05, `scripts/unagi_shuffled_null.py`)

Shuffles with seeds 0-3 (`gur_shuffled`, `gur_shuffled_1..3`), identical settings. Baseline = how much two shuffled
runs agree with each other. Tables: `unagi_null_pairs.csv`, `unagi_null_items.csv`, `unagi_null_summary.csv`.

| Mean over pairs | Real vs shuffled | Shuffled vs shuffled |
|---|---|---|
| Spearman, compounds | 0.88 | 0.87 |
| Spearman, pathways | 0.98 | 0.98 |
| Pathways, gene-set size removed | 0.95 | 0.94 |
| Jaccard of significant pathways | 0.75 | 0.76 |
| Jaccard of top-20 pathways | 0.83 | 0.72 |

- Significant (padj < 0.05): real 9 compounds / 222 pathways; shuffles 8-11 / 187-264.
- 8 of 9 real compounds and all top-20 pathways are significant in every shuffle; the real score is never the highest
  of the 5 runs for the top-20 pathways.
- 15 pathways are significant only with real ages and score above all shuffles (several complement / immune), all
  borderline (padj 0.015-0.045): expected from selection at the threshold; with 4 shuffles the smallest empirical p
  is 0.2, and the real score exceeds all shuffles for 13% of all pathways (20% expected by chance).
- Conclusion confirmed: UNAGI's compound and pathway outputs are not age-specific.
- Caveat: stages were permuted across the 91 samples, not the 53 people (see the note at the top). A sample-level
  shuffle is an easier null (it breaks person identity), and the real labels still showed no advantage.

## 5. Same genes: A' (Gur on our 3,000 HVG) (`unagi_compare_gur_gur_hvg3000.csv`, `unagi_compare_gur_hvg3000_int_raw_int_cellanova_int_scviage.csv`)

| Pair | Compounds: n, Spearman, significant both (A' / other) | Pathways: n, Spearman, significant both (A' / other) |
|---|---|---|
| A vs A' (comparable items only) | 18, 0.93, 5 (5 / 5) | 96, 0.92, 24 (26 / 25) |
| A' vs B0 raw | 217, 0.71, 28 (29 / 42) | 2,304, 0.87, 246 (293 / 441) |
| A' vs B1 CellANOVA | 217, 0.61, 25 (29 / 36) | 2,304, 0.87, 241 (293 / 435) |
| A' vs B2 scVI-Age | 217, 0.66, 22 (29 / 33) | 2,304, 0.86, 243 (293 / 525) |
| B runs among themselves | 217, 0.88-0.92 | 2,304, 0.92-0.94 |

Reading: the gene panel barely changes A (rho 0.92-0.93 on comparable items), so the A vs B gap in section 2 came from
the different gene universes plus the different cells. On identical genes, Gur-only vs integrated fibroblasts agree at
rho 0.61-0.71 (compounds) and 0.86-0.87 (pathways), below the agreement among integration methods (0.88-0.94). The
choice of cells and studies matters more than the integration method. Given section 4, this agreement mostly reflects
shared gene-set and cell-state structure, not shared ageing biology.

## 6. Conclusion for the report ("Phase 2 preview: virtual skin ageing")

1. UNAGI runs end to end on our integrated fibroblasts, and its output is stable across integration methods.
2. The trajectory is informative: with age, A1 (CTSK/MMP2/DCN-high) and A4 fibroblasts expand and C subtypes shrink
   (section 3), which explains why bulk and within-state directions disagree.
3. The in-silico perturbation scores are not age-specific: four shuffled-age runs reproduce them as well as they
   reproduce each other (pathways rho 0.98 vs 0.98; section 4b). A Phase 2 virtual-ageing study must calibrate against
   label permutations and use trajectory directions.
4. Contrast (2026-12-05): MrVI's counterfactual cell states DO carry a calibrated age signal (per-cell age effect
   z 2.9-3.5 vs shuffled ages, 3 seeds; `docs/notes_mrvi_gur.md`), so the virtual-ageing preview should build on a
   model whose counterfactuals depend on age, not on UNAGI's perturbation scores.

## 7. Correction 2026-12-08: composition at person level (`scripts/composition_person.py`, `composition_person.csv`)

Section 3 treated Gur's 91 samples as donors (pseudo-replication: 24 people gave 2-7 samples). Redone on 53 people
(samples pooled per person), null = ages permuted within sex, and on the 42 women alone:

| Subtype | rho with age, 91 samples (old) | 53 people, q | 42 women, q | Share young -> old women |
|---|---|---|---|---|
| A1 (CTSK/MMP2/DCN-high) | +0.37 (q 0.018) | +0.33 (q 0.37) | +0.24 (q 0.30) | 19% -> 23% |
| A4 | +0.30 (q 0.032) | +0.23 (q 0.38) | +0.25 (q 0.30) | 7.7% -> 12.6% |
| C3 | -0.30 (q 0.021) | -0.22 (q 0.38) | -0.29 (q 0.30) | 2.8% -> 1.3% |
| C2 / C1 | -0.26 / -0.23 | -0.20 / -0.27 | -0.26 / -0.23 (q 0.30) | 4.6 -> 3.1% / 6.9 -> 4.7% |

Reading: same directions and similar sizes, but no subtype survives multiple testing at person level; the q < 0.05 of
section 3 came from counting samples as people. Men (all young) have less A1 (12%) than young women (19%), so part
of the all-people A1 trend is sex. Report as a direction consistent with the Simpson's-paradox explanation, not as a
significant composition change.
