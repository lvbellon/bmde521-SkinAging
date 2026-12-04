# UNAGI pilot ("virtual skin ageing"): analysis notes for the report

Written 2026-12-03 (branch `unagi/pilot`). Design C (see handoff): main run A on Gur 2022 (one study, 91 donors,
fibroblasts, 3 stages young 18-39 / middle 40-59 / old >= 60), then the same pipeline on integrated inputs B0 raw,
B1 CellANOVA, B2 scVI-Age (fibroblasts of our datasets). Same UNAGI settings for every run (`scripts/run_unagi.py`).
Framed as a pilot / Phase 2 preview.

## 1. Runs

| Run | Cells | Genes | Status |
|---|---|---|---|
| A `gur` | Gur, 15,393 cells, 91 donors, 12 fibroblast subtypes (atlas `cluster_robust`) | 2,500 HVG chosen in Gur | done |
| B0 `int_raw` / B1 `int_cellanova` / B2 `int_scviage` | fibroblasts of our datasets (no Gur, Ji, Boothby) | our 3,000 HVG | done |
| A' `gur_hvg3000` | same Gur cells as A | our 3,000 HVG (as B) | running (added 2026-12-03: A and B share only 449 genes) |
| Control `gur_shuffled` | A with donor stages permuted across donors (same counts per stage) | as A | running (`scripts/unagi_make_shuffled.py`) |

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
whether these p-values mean an ageing effect. A' will give a comparison on identical genes.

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

## 4. Pending

- Shuffled control: number of significant compounds / pathways with permuted ages vs real ages; overlap with A.
- A' (Gur on our 3,000 HVG) vs A and vs B0-B2 on identical genes.
- Then: final table for the report section "Phase 2 preview: virtual skin ageing".
