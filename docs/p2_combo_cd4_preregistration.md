# Phase 2 B: does the CellANOVA-on-adversary gain replicate in CD4 T cells? — pre-registration

Written 2026-12-22, **before any code for it ran**. Branch `p2/combo-cd4`. Script: `scripts/p2_combo_cd4.py`.

## Finding to replicate

Phase 2 H (`docs/p2_cellanova_combo_results.md`), in blood CD8 T cells at strong confounding (90/10), linear probe.
CellANOVA's recovery on top of the scCobra dataset adversary (scCobra-adv) kept more age **in men only**:

| Comparison | Men | Bonferroni CI |
|---|---|---|
| over scCobra-adv | +0.049 | [+0.010, +0.092] |
| over scVI | +0.074 | [+0.010, +0.147] |

Women, the kNN probe and skin showed no gain. The report states this result, so the question is whether it holds in
a second cell type with fresh draws.

## Data

- **Cells:** CD4 T cells of the same three Census datasets (`blood_cd4.h5ad`, `blood_people_cd4.csv`). These were
  downloaded for the transfer clock and have never been used for integration.
- **Design:** **strong level only** (90/10), 5 new draws. The sizes, sex split, fold rule and HVG rule are the same as
  Amendment 15 (`level_counts`, `make_folds` and `load_subsample` of `scripts/blood_confounding.py`). The draw seeds
  follow the same formula; the drawn people differ because the person tables differ.

## Arms

These are the same code and settings as Phase 2 H.

| Arm | What |
|---|---|
| scVI | seeds 0–2 (`gpu_baselines.run_scvi`) |
| scCobra-adv | `blood_sccobra_ca.run_ca(a, conditional=False)`, one run per draw |
| CellANOVA on scCobra-adv | per CV fold (repeat 0): CellANOVA with integrate_key = person, control pool = training-fold young people, cell states = scCobra-adv; up to 6 attempts after ARPACK errors |

## Readout and comparisons

The readout is the same as Phase 2 H: within-dataset person AUC per sex, 4,000 bootstraps (seed 23), and iLISI and
robust ARI on fold 0.

The comparisons use the linear probe at the strong level, with Bonferroni over 2:

| ID | Comparison |
|---|---|
| **R1** | CellANOVA on scCobra-adv − scCobra-adv |
| **R2** | CellANOVA on scCobra-adv − scVI |

## Decision rule

- **Replicated:** R1 in **men** has a Bonferroni CI above 0. This is the original finding's sex.
- **Not replicated:** R1 in men has a CI that includes 0 or lies below it.
- **Also reported:** R1 and R2 in both sexes, and the kNN probe.
- **Stronger result:** if R1 is also above 0 in women, it is reported as a stronger result than the original. It is
  not counted as a replication of it.

## Failures and deviations

- **Time limits:** a CellANOVA fold that takes more than 1 hour stops the arm, as in Phase 2 H. scCobra-adv that
  takes more than 2 hours for one draw is reported as a deviation.
- **Deviations** go to `docs/p2_combo_cd4_deviations.md`.
- **Reporting:** results are reported whichever way they point. They are a Phase 2 follow-up and are not edited into
  the submitted report.

## Note added 2026-12-22, before any run

The author decided that this result **may enter the report**, whichever way it points (Amendment R). It enters as a
pre-registered follow-up, labelled with this file's date. This replaces any sentence above that says results stay out
of the report.
