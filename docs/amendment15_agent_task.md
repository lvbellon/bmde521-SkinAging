# Task for the coding agent: Amendment 15 (designed confounding in blood)

Read first: `CLAUDE.md` (branch `docs/claude-md`), `docs/amendment15_preregistration.md`, `scripts/blood_age.py` (Amendment 14), `src/simulate.py`, `scripts/scorecard.py`.

## Rules

- Follow `docs/amendment15_preregistration.md` exactly. If something in it cannot be done as written, **stop and tell me**; do not change the design yourself.
- New branch `eval/blood-confounding` from `eval/blood-age`. Commit the pre-registration doc **first**, before any code that produces a result.
- Reuse `blood_age.py` functions (probe, CV, bootstrap) instead of rewriting them. Bootstrap over fixed out-of-fold scores only; never retrain inside the bootstrap.
- Same environments and data paths as `CLAUDE.md`. Long runs with `caffeinate -i`, logs in `~/bmde521_data/logs/`.
- Use the same terms as the docs: integration, age signal, confounding level, person-level AUC.

## Steps

| # | Step | Output | Stop and report to me? |
|---|---|---|---|
| 0 | People table: dataset x sex x age group from `blood_people.csv`. Choose the dataset pair and level sizes by the rule in section 3 | `results/tables/blood_conf_people.csv` + sizes written into the pre-registration doc, committed | **Yes**: show me the table and the sizes before step 1 |
| 1 | `scripts/blood_confounding.py subsample`: 3 levels x 5 draws, saved person lists | `~/bmde521_data/blood/conf/<level>_s<draw>.csv` | No |
| 2 | `embed`: every method in section 5 on every subsample | `<data>/blood/conf/emb/...` | Only if scCobra or CellANOVA hits the drop rule |
| 3 | `score`: within-dataset AUC, iLISI, robust ARI, null (200 within-sex permutations at "strong", linear probe, seed 0) | `results/tables/blood_conf.csv` | No |
| 4 | `compare`: comparisons 1-3 with CIs, Bonferroni, decision rule outcome | `results/tables/blood_conf_diff.csv`, `blood_conf_decision.md` | **Yes** |
| 5 | Design B: `simulate` + `score_sim` (section 4) | `results/tables/blood_conf_sim.csv` | No |
| 6 | One figure: x = iLISI, y = within-dataset AUC, one panel per level, arrows from balanced to strong per method | `results/figures/fig_report5_blood_confounding.png` (use the `dataviz` skill, same style as figures 2-4) | **Yes** |
| 7 | Tests in `tests/test_blood_confounding.py`: the subsample keeps totals equal across levels; AUC inside one dataset is unchanged by adding a constant to all its scores | passing tests | No |

## Order and time

Thu: step 0 (wait for my OK), step 1, start step 2. Fri: finish 2, step 3. Sat: steps 4-5. Sun Dec 13: step 6, freeze. If a step will not finish by Sun, tell me which one and skip it.

## Final message to me

A short table: decision rule outcome; comparison 1 per method (diff and CI, women / men); comparison 2 per method; which methods were dropped and why; paths of all new files.
