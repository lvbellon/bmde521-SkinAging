# Phase 2 B: CellANOVA on scCobra-adv, CD4 replication — results

Pre-registration: `docs/p2_combo_cd4_preregistration.md` (2026-12-22, committed before any CD4 run).
Script: `scripts/p2_combo_cd4.py`. Tables: `results/tables/p2_combo_cd4{,_tradeoff_runs,_diff}.csv`, `p2_combo_cd4.md`.

## Run checks

- 5 of 5 strong draws scored; 50 of 50 CellANOVA folds finished; no `FAILED` or `Error` lines in the logs.
- scCobra-adv took 801–2,329 s per draw (61 epochs each), under the 2 h limit. No deviations.

## Verdict (pre-stated rule): NOT REPLICATED

R1 in men (CellANOVA on scCobra-adv − scCobra-adv, linear probe) is −0.002, Bonferroni CI [−0.018, +0.013].
The CD8 finding (Phase 2 H, B1 men +0.049, Bonferroni [+0.010, +0.092]) does not repeat in CD4 T cells.

| ID | Comparison | Sex | Probe | Diff | Bonferroni CI |
|---|---|---|---|---|---|
| R1 | combo − scCobra-adv | women | linear | +0.006 | [−0.006, +0.018] |
| R1 | combo − scCobra-adv | men | linear | −0.002 | [−0.018, +0.013] |
| R2 | combo − scVI | women | linear | −0.015 | [−0.080, +0.052] |
| R2 | combo − scVI | men | linear | +0.053 | [−0.022, +0.130] |
| R1 | combo − scCobra-adv | women / men | kNN | +0.014 / −0.013 | both include 0 |
| R2 | combo − scVI | women / men | kNN | −0.027 / −0.023 | both include 0 |

Person AUC (linear) at strong: men scVI 0.73, scCobra-adv 0.79, combination 0.79; women 0.79, 0.77, 0.78.
Mixing: iLISI 0.65 (scVI), 0.72 (scCobra-adv), 0.69 (combination).

## Reading

CellANOVA added nothing on top of the adversary in CD4 T cells, in either sex or probe. In men the adversary alone
already read age better than scVI (0.79 vs 0.73), but that comparison was not pre-registered for CD4 and its CI is not
computed here. Together with the CD8 result, the gain from the combination is specific to one cell type and one sex,
so the report should not present it as a general effect.
