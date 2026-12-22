# Phase 2 H: results (CellANOVA recovery on other integrations)

Pre-registration: `p2_cellanova_combo_preregistration.md`. Tables: `results/tables/p2_cnova_combo_*`. All arms finished
by 2026-12-22, 01:40, before the 09:00 cutoff. The comparator rows reproduce the report's numbers (scVI 0.755,
CellANOVA 0.454, scCobra 0.585 on Gur).

## Skin (Gur women, 17 young vs 7 old): not detected

| ID | Comparison (linear) | Diff | Fixed CI | Retrained CI | Counts |
|---|---|---|---|---|---|
| S1 | CellANOVA on scVI − scVI | −0.044 | [−0.230, +0.133] | [−0.361, +0.257] | no |
| S2 | CellANOVA on scCobra − scCobra | +0.003 | [−0.106, +0.118] | [−0.223, +0.265] | no |
| S3 | CellANOVA on scVI − CellANOVA (Harmony) | +0.254 | [+0.108, +0.403] | [−0.109, +0.542] | no |

With the 10-dimensional cell-state matrix, CellANOVA's correction kept Gur apart from the other datasets: Gur mixing
fell from 0.092 (scVI) to 0.006.

## Blood (CD8 T cells, OneK1K + AIDA, 5 draws per level): men only, linear probe only

| ID | Comparison (linear) | Women | Men |
|---|---|---|---|
| B1 | CellANOVA on scCobra-adv − scCobra-adv, strong | +0.002, Bonferroni [−0.027, +0.026] | +0.049, Bonferroni [+0.010, +0.092] |
| B2 | CellANOVA on scCobra-adv − scVI, strong | +0.006, Bonferroni [−0.032, +0.051] | +0.074, Bonferroni [+0.010, +0.147] |
| B3 | loss from balanced to strong, combination minus adversary | +0.005, Bonferroni [−0.026, +0.032] | +0.040, 95 % [+0.005, +0.076], Bonferroni [−0.001, +0.085] |

Mixing at strong: iLISI 0.64 for the combination, 0.68 for the adversary alone and 0.57 for scVI.

**Reading (pre-stated rule):** the rule needs a Bonferroni CI above 0 in both sexes, so there is **no claim** that the
combination keeps more age. In men, it keeps more linearly readable age at strong confounding than either the adversary
alone or scVI. With the kNN probe every difference is null, so the combination makes age easier to read linearly rather
than adding age information, as with the blood losses in Amendment 15. In the report: one sentence in the Discussion.
