# docs: pre-registrations, deviations and results

Every analysis after the first skin benchmark was written down **before it ran**. This folder holds those plans, the
deviations logged while running them, and the result notes. File names are cited inside scripts and other docs, so
they are kept as they were written (nothing here is edited after its result exists).

Amendments 1–14 were pre-registered in the report outline (a shared document, dated entries); their scripts and
result tables are in `scripts/` and `results/tables/`, and `results_summary.md` lists the claims.

## Report analyses (BMDE 521 final report)

| Analysis | Pre-registration | Deviations | Result table(s) | Script |
|---|---|---|---|---|
| Amendment 15: designed confounding in blood | `amendment15_preregistration.md` | in the same file, section 9 | `blood_conf*.csv`, `blood_conf_decision.md` | `scripts/blood_confounding.py` |
| Amendment 16: scVI-AgeCov (age as a decoder covariate) | `amendment16_17_preregistration.md` | `amendment16_17_deviations.md` | `blood_agecov*.csv`, `blood_agecov_decision.md` | `scripts/blood_agecov.py` |
| Amendment 17: scCobra-CA (age-conditioned adversary) | `amendment16_17_preregistration.md` | `amendment16_17_deviations.md` | `blood_sccobra_ca*.csv`, `blood_sccobra_ca_decision.md` | `scripts/blood_sccobra_ca.py` |
| Amendment 18: sex head as a positive control | `amendment18_preregistration.md` | `amendment18_deviations.md` | `a18_*.csv`, `a18_decision.md` | `scripts/a18_sex_heads.py` |
| Technical covariates, retrained-probe bootstrap, all-pairs null | `p2_eval_preregistration.md` | – | `p2_null119.csv`, `p2_retrain_boot.csv`, `p2_adjusted.csv` | `scripts/p2_eval_checks.py` |
| Sex check of Gur women (CellSexID) | `p2_cellsexid_preregistration.md` | `p2_cellsexid_deviations.md` | `p2_sex_calls.csv`, `p2_sex_summary.csv` | `scripts/p2_cellsexid.py` |
| Ageing readouts: GTEx clock, subtype identity, noise | `p2_readouts_preregistration.md` | `p2_readouts_deviations.md` | `p2_readouts*.csv` | `scripts/p2_readouts.py` |
| Clock after integration (+ leave-one-out) | `p2_clock_integration_preregistration.md` | – | `p2_clockint_*.csv` | `scripts/p2_clock_integration.py` |
| Clock on CellANOVA-corrected genes | `p2_clock_cellanova_preregistration.md` | – | `p2_clockcnova_*.csv` | `scripts/p2_clock_cellanova.py` |
| Clock: denoising vs correction | `p2_clock_denoise_preregistration.md` | – | `p2_clockdenoise_*.csv` | `scripts/p2_clock_denoise.py` |
| Clock on CellANOVA genes in blood | `p2_clock_cnova_blood_preregistration.md` | `p2_clock_cnova_blood_deviations.md` | `p2_clockq1_*` | `scripts/p2_clock_cnova_blood.py` |
| Fibroblast-only integration | `p2_fibro_preregistration.md` | `p2_fibro_deviations.md` | `p2_fibro*.csv` | `scripts/p2_fibro.py` |
| scGALA as a booster | `p2_scgala_preregistration.md` | `p2_scgala_deviations.md` | `p2_scgala*.csv` | `scripts/p2_scgala_anchors.py`, `scripts/p2_scgala_eval.py` |
| scSemiProfiler with 4 references | `p2_ssp_multiref_preregistration.md` | `p2_ssp_multiref_deviations.md` | `p2_semiprofiler_multiref*.csv` | `scripts/ssp_multiref_*.py` |
| TEMPO age ordering | `p2_tempo_preregistration.md` | – | `p2_tempo_*.csv` | `scripts/p2_tempo_age.py` |
| CellANOVA recovery on scVI, scCobra and the scCobra adversary | `p2_cellanova_combo_preregistration.md` | `p2_cellanova_combo_deviations.md` | `p2_cnova_combo_skin*.csv`, `p2_cnova_combo_blood*.csv`, `p2_cnova_combo_blood.md` | `scripts/p2_cnova_combo_skin.py`, `scripts/p2_cnova_combo_blood.py` |
| Follow-up: CellANOVA recovery on scVI in blood | `p2_cnova_scvi_blood_preregistration.md` | `p2_cnova_scvi_blood_deviations.md` | `p2_cnova_scvi_blood*.csv`, `p2_cnova_scvi_blood.md` | `scripts/p2_cnova_scvi_blood.py` |
| Replication in CD4 T cells: CellANOVA recovery on the scCobra adversary | `p2_combo_cd4_preregistration.md` | – | `p2_combo_cd4*.csv`, `p2_combo_cd4.md` | `scripts/p2_combo_cd4.py` |
| MNN correction anchored on young people (blood) | `p2_young_anchor_preregistration.md` | `p2_young_anchor_deviations.md` | `p2_young_anchor*.csv`, `p2_young_anchor.md` | `scripts/p2_young_anchor.py` |

Each `*_results.md` file holds the reading of the matching analysis.

## Phase 2 (method work started on 15 December; the transfer clock is summarised in the report's Discussion)

| Topic | Files |
|---|---|
| Plan and skin-cohort search | `phase2_plan.md` |
| Transfer clock (`tools/transferclock`) | `p2_transfer_clock_design.md`, `p2_transfer_clock_frozen.md`, `p2_transfer_clock_deviations.md`, `p2_transfer_clock_results.md` |
| Transfer clock, follow-ups | `p2_tc_small_old_*`, `p2_tc_celltypes_*` |
| Transfer clock on a fresh cohort (Sound Life) | `p2_tc_fresh_cohort_preregistration.md`, `p2_tc_fresh_cohort_deviations.md`, `p2_tc_fresh_cohort_results.md` |

## Notes

| File | Content |
|---|---|
| `results_summary.md` | Numbered claims with their tables (the report's claim ids point here) |
| `literature_review_nature_aging.md` | How Nature Aging single-cell papers handled integration and age |
| `notes_weak_age_signal.md` | Why the real-age signal is weak (incl. the 91 samples vs 53 people correction) |
| `notes_age_module_math.md`, `notes_age_module_research.md` | Why the age head memorises people; ideas considered |
| `notes_mrvi_gur.md`, `notes_unagi_pilot.md`, `notes_sccobra_age_v3.md`, `sccobra_training_loop.md` | Method notes |
