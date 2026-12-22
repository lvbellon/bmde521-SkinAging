# Calibrated, person-level tests of donor-age signal after single-cell integration (BMDE 521)

Code, result tables and pre-registrations for the BMDE 521 (McGill, Fall 2026) final report
*Calibrated, person-level tests of donor-age signal after integration of skin and blood single-cell data*
(Laura V. Bellon-Padilla). Instructor: Dr. Jun Ding.

**Question.** Integration makes single-cell datasets comparable but can remove real biology, and donor age is often
confounded with dataset. Does an integrated embedding keep donor age, and how can that be measured honestly when age
belongs to people and old people are few?

**Main findings** (details and intervals in the report):

| Finding | Where |
|---|---|
| On an external skin cohort (Gur et al., 53 people; main test 17 young vs 7 old women), scVI scored as high as the cohort analysed alone (AUC 0.75 vs 0.78), but no difference between methods held up, and per-person technical covariates alone separated old from young | Table 1, Fig. 1 |
| An age clock trained only on bulk GTEx skin separated the 7 old women (AUC 0.82, Holm-adjusted p 0.023) | "Ageing readouts" |
| In blood (hundreds of old people), every method kept age when age was spread across datasets; when age followed dataset, Harmony lost the most, and scVI and scCobra lost signal in men | Fig. 2 |
| Strategies that protect age inside the model (age head, age as a covariate, age-conditioned adversary) gave no confirmed gain over scVI, and the same head did not protect sex | Fig. 3 |

## What is here

| Path | Content |
|---|---|
| `src/` | Shared code: configuration and paths (`config.py`), data reading, donor splits, metrics (person-level AUC, leave-pair-out), simulation (binomial thinning), baselines, scVI-Age (`scvi_age.py`, `age_module.py`), scCobra-Age |
| `scripts/` | One script per analysis; the tables below say which script makes which result, and `scripts/README.md` groups all of them by topic |
| `results/tables/` | Every result table (CSV / JSON / Markdown decision files) |
| `results/figures/` | Figures, including the report figures (`fig_report*.png`) |
| `docs/` | Pre-registrations, deviations and result notes; **index in `docs/README.md`** |
| `tests/` | Unit tests (`python -m pytest tests`) |
| `tools/transferclock/` | Phase 2: a small package that trains an age clock on bulk data and scores single-cell pseudobulks (not in the report) |
| `notebooks/` | Early exploration (metadata audit, first benchmark, simulation). Superseded by the scripts; kept for the record |
| `notes/metadata_age_audit.md` | Donor-age audit of Skin Explorer |
| `logs/` | Run logs |

## Setup

| Step | Command |
|---|---|
| Environment (Python 3.12) | `python -m venv ~/.venvs/skin-main`, then `pip install torch --index-url https://download.pytorch.org/whl/cpu` and `pip install -r requirements.txt` |
| scCobra, scGALA, CellANOVA | `bash scripts/install_tools.sh` (clones them to `~/bmde521_tools` at pinned commits) |
| Data folder | Default `~/bmde521_data` (about 20 GB); override with `SKIN_DATA_DIR` |
| Tests | `python -m pytest tests` |

Some tools need their own environments (scSemiProfiler, scCross, SIDISH, UNAGI); the matching scripts say so in their
docstrings.

## Data (not in the repository)

| Data | Source | Used for |
|---|---|---|
| Skin Explorer healthy-skin collection | Zenodo record 15784080 (`h5ad formatted datasets.zip` → `<data>/raw/`) | Skin integration, simulation |
| Gur et al. 2022 dermal fibroblasts (53 people) | Steele et al. 2025 fibroblast atlas; full study GEO GSE195452 | External skin test |
| Blood CD8 T cells (OneK1K, AIDA, lupus-study controls) | CZ CELLxGENE Census, release 2025-11-08 (`scripts/blood_download.py`) | Blood tests |
| GTEx v8 bulk skin | GTEx Portal | Age clock, power analysis |

## Reproduce the report

| Report item | Script(s) | Output |
|---|---|---|
| Combined skin data, donor splits | `scripts/build_combined.py`, `src/splits.py` | `<data>/processed/combined_hvg.h5ad` |
| Integrations (PCA, Harmony, scVI, CellANOVA, scCobra) | `scripts/run_local_baselines.py`, `src/gpu_baselines.py` | `<data>/processed/embeddings*/` |
| Simulation (Results 1) | `scripts/run_simulation.py`, `scripts/evaluate_simulation.py` | `simulation_embedding.csv`, `simulation_genes.csv` |
| Table 1: Gur person-level AUC, CIs, differences | `scripts/gur_women_eval.py`, `scripts/gur_person_ci.py`, `scripts/scorecard.py` | `gur_women.csv`, `gur_person_ci.csv`, `gur_person_ci_diff.csv`, `scorecard.csv` |
| Table 1: permutation p (all 119 pairs), retrained-probe CIs, technical covariates | `scripts/p2_eval_checks.py` | `p2_null119.csv`, `p2_retrain_boot.csv`, `p2_adjusted.csv` |
| Table 1: iLISI, cell-type ARI | `scripts/table2_metrics.py` | `table2_integration.csv` |
| Sex positive control (AUC 0.93) | `scripts/gur_sex_control.py` | `gur_sex_control.csv` |
| GTEx power | `scripts/gtex_power.py` | `gtex_power.csv` |
| Blood without confounding (Amendment 14) | `scripts/blood_download.py`, `scripts/blood_age.py` | `blood_age*.csv` |
| Fig. 2: blood with designed confounding (Amendment 15) | `scripts/blood_confounding.py` | `blood_conf*.csv`, `blood_conf_decision.md` |
| Fig. 3: age head (skin, blood), scVI-AgeCov, scCobra-CA, sex head (Amendments 15–18) | `scripts/run_scvi_age.py`, `scripts/blood_agecov.py`, `scripts/blood_sccobra_ca.py`, `scripts/a18_sex_heads.py` | `blood_agecov_decision.md`, `blood_sccobra_ca_decision.md`, `a18_decision.md` |
| UNAGI, MrVI, SIDISH, scSemiProfiler, scCross | `scripts/run_unagi.py` + `scripts/unagi_shuffled_null.py`, `scripts/run_mrvi_gur.py`, `scripts/run_sidish_gtex.py`, `scripts/run_semiprofiler_gtex.py`, `scripts/run_sccross_*.py` | `unagi_null_*.csv`, `mrvi_gur_*.csv`, `sidish_gtex.csv`, `semiprofiler_gtex.csv`, `sccross_*.csv` |
| Ageing readouts: GTEx clock, identity, noise | `scripts/p2_readouts.py` | `p2_readouts*.csv` |
| Clock after integration, on CellANOVA genes, denoising, blood | `scripts/p2_clock_integration.py`, `scripts/p2_clock_cellanova.py`, `scripts/p2_clock_denoise.py`, `scripts/p2_clock_cnova_blood.py` | `p2_clockint_*.csv`, `p2_clockcnova_*.csv`, `p2_clockdenoise_*.csv`, `p2_clockq1_*` |
| Subtype composition by age | `scripts/composition_person.py` | `composition_person.csv` |
| Dissociation-stress control | `scripts/run_controls.py` | `controls_stress_*.csv` |
| Report figures 1–3 | `scripts/make_report_figures.py` (functions `fig2`, `fig6`, `fig7`) | `results/figures/fig_report2_gur.png`, `fig_report6_blood_confounding.png`, `fig_report7_protection.png` |

All output tables are in `results/tables/`.

## Pre-registration

The skin endpoint was frozen on 2026-12-08 (women only, person level, leave-pair-out AUC, intervals over people).
Each later analysis was written down before it ran, with its decision rule; deviations are logged next to it.
`docs/README.md` maps each analysis to its pre-registration, deviations, result table and script.

## AI use

Claude (Anthropic) helped write code and edit text. AI-assisted commits are marked `Co-Authored-By: Claude` in the
history. The author made the design decisions and checked all results.
