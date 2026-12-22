# Phase 2 H2: results (CellANOVA recovery on scVI in blood)

Pre-registration: `p2_cnova_scvi_blood_preregistration.md`. Table: `results/tables/p2_cnova_scvi_blood.md`. All 100
folds ran by 10:44 on 2026-12-22, with no ARPACK retries and no deviations.

| ID | Comparison (linear) | Women | Men |
|---|---|---|---|
| C1 | CellANOVA on scVI − scVI (`scvi_s0`), strong | −0.000, Bonferroni [−0.015, +0.011] | +0.003, Bonferroni [−0.030, +0.045] |
| C2 | CellANOVA on scVI − CellANOVA on scCobra-adv (H), strong | −0.008 | −0.065, Bonferroni [−0.154, +0.022] |
| C3 | loss from balanced to strong, combination minus scVI | −0.008 | +0.005, Bonferroni [−0.035, +0.051] |

The kNN probe was null everywhere.

**Reading:** CellANOVA's recovery on top of scVI does not restore the age scVI lost in men at strong confounding
(0.806 vs 0.802). H's men-only gain (0.869) therefore needs the dataset adversary and CellANOVA together; it is not a
general property of CellANOVA's recovery. This comparison was chosen after H's result was seen
(pre-registration, Status).
