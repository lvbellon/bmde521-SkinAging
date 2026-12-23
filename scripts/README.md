# scripts/: index

Every script lives directly in `scripts/`. Pre-registrations, docs and other scripts cite them by path, so files are
**not moved or renamed**; this page groups them instead. Run them from the repository root. Each script's docstring
gives its command line and its environment (most use `~/.venvs/skin-main`; tools that need their own environment say
so). Shared code is in `src/`. For each pre-registered analysis, `docs/README.md` links the plan, the deviations and
the result tables.

Status: **pre-registered** means the plan was written before the script ran (dated in the docstring or in `docs/`).
**Exploratory** scripts say so in their docstring and are reported as such. **Check** means a diagnostic or a repair,
not a result.

## 1. Data

| Script | What |
|---|---|
| `build_combined.py` | Skin Explorer: combined 3,000-HVG data (`combined_hvg.h5ad`, see `src/combine.py`) |
| `run_gur_external.py` | Gur 2022 fibroblasts as the external real-age test: build the evaluation data, run every baseline on it |
| `build_pv_genes.py` | Gur evaluation variant: HVG plus 2,000 person-variable genes |
| `build_geneformer_input.py` | Full-gene counts for Geneformer (exploratory) |
| `blood_download.py`, `blood_download_celltype.py` | Blood: CD8 T cells (and CD4 T cells, monocytes) of healthy donors from CELLxGENE Census |
| `census_skin_donors.py` | Feasibility: other healthy skin donors with known age in Census |

## 2. Integration baselines (Skin Explorer)

| Script | What |
|---|---|
| `run_local_baselines.py` | No integration (PCA) and Harmony |
| `run_gpu_baselines.py` | CellANOVA, scVI and scCobra (same steps as `notebooks/02_gpu_baselines_colab.ipynb`) |
| `install_tools.sh` | Installs the integration tools that are not on PyPI |

## 3. Real-age tests in Skin Explorer and the simulation

| Script | What |
|---|---|
| `run_benchmark.py` | Benchmark every saved embedding (age signal, scIB metrics) |
| `run_age_permutation.py`, `run_age_regression.py` | Is the real-age signal above shuffled ages? (binary and continuous) |
| `run_controls.py` | Negative controls for the age metric |
| `check_belote.py` | Check: why one dataset scored below 0.5 |
| `run_simulation.py`, `evaluate_simulation.py` | Known age effect added by binomial thinning, at three confounding levels; scoring |
| `table2_metrics.py` | Mixing (iLISI) and cell-type quality (robust ARI) on the same cells |
| `robust_celltype_metrics.py` | Robust cell-type ARI (mean of 10 k-means runs) |
| `person_structure.py` | Label-free check: does integration keep how people differ inside a dataset? |
| `celltype_kept_by_dataset.py` | Amendment 3: are cells of single-cell-type datasets misplaced? |

## 4. External skin test (Gur, person level), the report's main endpoint

| Script | What |
|---|---|
| `gur_women_eval.py` | **Main score:** 17 young vs 7 old women, leave-pair-out donor AUC, within-sex null |
| `gur_person_ci.py` | Person-bootstrap CIs and paired differences between methods |
| `p2_eval_checks.py` | Pre-registered E1–E3: 119-pair null, technical-covariate adjustment, bootstrap that retrains the probe |
| `p2_eval_common.py` | Shared Gur evaluation used by the Phase 2 skin scripts (imported, not run) |
| `evaluate_gur.py` | Earlier all-people Gur evaluation (person level since 2026-12-05) |
| `gur_person_compare.py` | Samples vs people: why counting the 91 samples inflated scores |
| `scvi_seeds_gur.py`, `seed_runs_gur.py` | Extra seeds for the scorecard |
| `refmap_external.py` | scVI trained without Gur, Gur projected onto it (scArches) |
| `scorecard.py` | Method scorecard under the frozen plan |
| `gur_sex_control.py` | Amendment 8: sex as a positive control for the same test |
| `gtex_power.py` | Power of a Gur-sized test in GTEx bulk skin |
| `meta_analysis.py` | Held-out people across cohorts (exploratory) |
| `nonlinear_probe.py` | Is age present but not linearly readable? (post-hoc robustness) |
| `p2_cellsexid.py` | CellSexID check of the recorded sex of Gur people |
| `p2_fibro.py` | Fibroblast-only integration |
| `p2_scgala_anchors.py`, `p2_scgala_eval.py` | scGALA as a booster (anchors, then evaluation) |
| `repair_gur_women.py`, `refresh_gur_columns.py` | Check: one-off repairs of result tables (documented in their docstrings) |
| `gur_gene_coverage.py` | Check: does the 3,000-HVG set limit the age signal? |

## 5. Blood: designed confounding (Amendments 14–17)

| Script | What |
|---|---|
| `blood_age.py` | Amendment 14: does integration keep age in blood, with many old people? |
| `blood_confounding.py` | Amendment 15: age follows dataset at three levels (OneK1K + AIDA). Shared blood helpers |
| `blood_conf_by_dataset_explore.py` | Exploratory: Amendment 15 split by dataset |
| `blood_conf_cellanova_explore.py` | Exploratory: CellANOVA on the Amendment 15 subsamples |
| `blood_agecov.py` | Amendment 16: scVI-AgeCov (age as a decoder covariate) |
| `blood_sccobra_ca.py` | Amendment 17: scCobra with a dataset adversary, plain and age-conditioned |

## 6. Protecting age inside the model

| Script | What |
|---|---|
| `run_scvi_age.py`, `evaluate_scvi_age.py` | scVI-Age: train the grid, choose λ by the fixed rule |
| `run_sccobra_age.py` | scCobra-Age |
| `a18_sex_heads.py` | Amendment 18: the same head on sex, as a positive control |
| `run_age_reweight.py`, `reweight_rule.py` | Amendment 2: age-mix reweighting of scVI, and its selection rule |
| `run_scvi_bulkage.py` | Amendment 7: scVI-BulkAge (exploratory) |
| `shuffle_quality.py` | Check: how good is each shuffled-age control? |

## 7. Generative and borrowed-data tools

| Script | What |
|---|---|
| `prepare_unagi.py`, `unagi_assemble.py`, `run_unagi.py` | UNAGI pilot: inputs, assembly, training and perturbation |
| `unagi_make_shuffled.py`, `unagi_label_check.py`, `unagi_shuffled_null.py` | UNAGI against shuffled ages |
| `unagi_compare.py`, `unagi_composition.py`, `unagi_check_directions.py` | UNAGI diagnostics |
| `run_mrvi_gur.py`, `mrvi_gur_genes.py` | MrVI: per-cell age effects in Gur and the genes that carry them |
| `run_mrvi_integration.py` | Amendment 13: MrVI as an integration method (exploratory) |
| `mrvi_gur_twin.py`, `biolord_gur_twin.py`, `twin_diagnostics.py` | Counterfactual-ageing twins (exploratory) |
| `run_sidish_gtex.py`, `score_sidish_gtex.py` | Amendment 4: SIDISH, GTEx bulk ages mapped onto Gur cells |
| `run_semiprofiler_gtex.py`, `score_semiprofiler_gtex.py` | Amendment 5: scSemiProfiler, GTEx people generated from bulk |
| `ssp_multiref_prep.py`, `ssp_multiref_run.py`, `ssp_multiref_score.py` | scSemiProfiler rerun with 4 references |
| `run_sccross_integration.py`, `run_sccross_perturb.py`, `score_sccross_perturb.py`, `sccross_augment.py` | Amendment 6: scCross integration, perturbation ranking and augmentation |
| `geneformer_embed.py` | Geneformer zero-shot embeddings (exploratory) |
| `p2_tempo_age.py` | TEMPO with GTEx age decades as time points |

## 8. Ageing readouts and clocks

| Script | What |
|---|---|
| `p2_readouts.py` | GTEx skin clock on Gur, subtype identity, transcriptional noise |
| `p2_clock_integration.py`, `p2_clock_cellanova.py`, `p2_clock_denoise.py` | The clock after scVI, on CellANOVA-corrected genes, on denoised-only genes |
| `p2_clock_cnova_blood.py` | The clock on CellANOVA genes in blood |
| `composition_person.py` | Fibroblast subtype shares vs age, per person |
| `run_markers_pathways.py`, `markers_null.py` | Ageing markers and pathways, and their shuffled-age null |
| `gur_age_dose_response.py`, `gur_celltype_age.py`, `gur_sex_vs_age_genes.py`, `gur_to_gtex.py` | Amendments 9–12: age gap, cell types, sex vs age genes, Gur signature tested on GTEx |
| `external_age_feasibility.py`, `external_age_gur.py` | Feasibility of an external age prior (GTEx, Gur) |

## 9. Combining methods (CellANOVA recovery on other integrations)

| Script | What |
|---|---|
| `p2_cnova_combo_skin.py` | CellANOVA recovery on scVI and scCobra (Gur) |
| `p2_cnova_combo_blood.py` | CellANOVA recovery on the scCobra adversary (blood, three levels) |
| `p2_cnova_scvi_blood.py` | Follow-up: CellANOVA recovery on scVI (blood) |
| `p2_combo_cd4.py` | Replication of the scCobra-adversary combination in CD4 T cells (strong level) |
| `p2_young_anchor.py` | MNN correction anchored on young, all or random people (blood) |

## 10. Phase 2: transfer clock (a method built from the GTEx clock result; summarised in the report's Discussion)

| Script | What |
|---|---|
| `tc_dev.py`, `tc_confirm.py` | Development grid on OneK1K; confirmation on AIDA and lupus controls (`tools/transferclock`) |
| `tc_small_old.py`, `tc_celltypes.py` | Follow-ups: few old people; CD4 T cells and monocytes |
| `p2_blood_cohort_search.py`, `soundlife_download.py`, `p2_tc_fresh.py` | Fresh-cohort test: Census search for blood cohorts, Sound Life download, power test |

## 11. Figures, notebooks and run queues

| Script | What |
|---|---|
| `make_report_figures.py` | Report figures, from result tables only |
| `make_nb03.py`, `make_nb04.py`, `make_nb05.py` | Build `notebooks/03–05` |
| `run_overnight_2026-12-07.sh`, `run_queue_2026-12-08*.sh`, `run_queue_2026-12-09*.sh` | Dated run queues, kept as the record of what ran and in what order |

## Known clean-ups (later, not before the report)

- Shared helpers to move into `src/`: `log()` (29 copies), the blood bootstrap loop (about 5), the CellANOVA fold loop
  with its ARPACK retry (5). Each move should be checked by rerunning one result and comparing it to the frozen table.
- One-off checks and dated queues could go to `scripts/archive/`, with every citation in `docs/` updated in the same
  commit.
