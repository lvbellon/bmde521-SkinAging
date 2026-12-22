# Phase 2 H2: CellANOVA recovery on scVI in blood — pre-registration

Written 2026-12-22, about 10:15, **before any CellANOVA-on-scVI blood embedding was computed**. Branch
`p2/cellanova-on-scvi-blood`, built on `p2/cellanova-combo` (Phase 2 H). Deviations go in
`docs/p2_cnova_scvi_blood_deviations.md`.

**Status:** a follow-up to H, asked for after H's results were seen (2026-12-22). It is a new comparison chosen
knowing that H found a men-only, linear-only gain on top of the scCobra adversary. Its results are therefore
**confirmatory only of H's pattern, not independent evidence for it**. Amendment R applies: the results enter the
report whichever way they point, if the author decides they fit. One attempt.

## Question

In H, CellANOVA's recovery on top of the scCobra dataset adversary kept more linearly readable age in men at strong
confounding. Does the same recovery on top of **scVI**, the report's main method, restore the age scVI lost in men at
strong confounding? In other words, is the gain a property of CellANOVA's recovery itself, rather than of the
adversary?

## Design

| Item | Value |
|---|---|
| Arm | CellANOVA on scVI: `run_cellanova(..., cell_state=scvi_s0)`, per CV fold, integrate_key = person, control pool = training-fold young people. Same code and settings as H's blood arm, with only the base embedding changed |
| Base embedding | `scvi_s0` of each draw (Amendment 15). One seed, fixed now |
| Levels | strong and balanced, 5 draws each (partial not run) |
| Scoring | as in H (`p2_cnova_combo_blood.score`): out-of-fold person scores, within-dataset AUC per sex, 4,000 bootstraps (seed 21) |

## Comparisons (per sex; linear main, kNN alongside; Bonferroni over 3)

- **C1:** CellANOVA on scVI − scVI (`scvi_s0`, the same base, so the comparison is paired), at strong
- **C2:** CellANOVA on scVI − CellANOVA on scCobra-adv (H), at strong
- **C3:** loss from balanced to strong, CellANOVA on scVI minus `scvi_s0`

**Reading rule (as in H):** "keeps more age" only if the Bonferroni CI is above 0 in both sexes. A result in one sex
is reported as one sex. kNN is reported next to every linear result. Mixing is reported as iLISI and robust ARI
(fold 0).

## Stop rules

- A fold over 1 h drops the arm.
- An ARPACK error is retried as in H (attempts 1–5).
- Anything unfinished by 13:00 on 2026-12-22 is reported as not done.
- No settings change after a result is seen.
