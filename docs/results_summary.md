# Results summary for the report (single source of numbers)

Written 2026-12-06. Every claim the report may make, with its final number and the table it comes from. Gur numbers
are at PERSON level (53 people; corrected 2026-12-05). When a note or notebook disagrees with this file, this file
and the named table win. Terms: see the glossary at the end (one term per concept).

## 1. Benchmark: does integration keep the age signal? (notebooks 03-04)

| # | Claim | Number | Source |
|---|---|---|---|
| 1.1 | Real-age test inside the 4 wide-age datasets is underpowered | 2-3 young donors per dataset; pooled permutation p: no integration 0.08-0.10, scVI 0.06-0.14, CellANOVA 0.08-0.15 | `benchmark_age_permutation.csv`, `benchmark_age_regression_pooled.csv`; notes_weak_age_signal.md |
| 1.2 | Simulation, weak effect: no 10-dimension embedding keeps it | added signal <= 0.07, mostly inside the negative-control range | `simulation_embedding.csv`; notebook 04 |
| 1.3 | Simulation, strong effect: scVI's embedding keeps it best unless age = dataset | scVI added signal ~0.42 (balanced), 0.37 (partial), ~0 (full) | same |
| 1.4 | Simulation, full confounding: only scCobra's embedding keeps it | 0.22 / 0.13 / 0.28 (balanced / partial / full) | same |
| 1.5 | CellANOVA keeps the effect in gene expression, not in its embedding; scVI's corrected expression over-corrects | gene AUROC 0.93-0.94 (CellANOVA, strong); scVI 0.40 at full | `simulation_genes.csv` |
| 1.6 | A simple baseline is hard to beat for genes | no integration: gene AUROC 0.82-0.97 at every level | same |

## 2. External real-age test: Gur 2022 fibroblasts (53 people, 7 old women)

| # | Claim | Number | Source |
|---|---|---|---|
| 2.1 | Gur alone (no integration), positive control | young/old cell AUC 0.62, donor AUC 0.81 (linear); trees / kNN 0.73 / 0.73; Spearman 0.31 (p 0.04) | `gur_external.csv`, `nonlinear_probe.csv` |
| 2.2 | Sample-level analysis was inflated by the same person in train and test | Gur alone donor AUC kNN 0.94 -> 0.73; pseudobulk age prediction r 0.63 -> 0.22 | `gur_person_vs_sample.csv` |
| 2.3 | Young/old separation (linear): every integration loses signal | donor AUC 0.49-0.70 vs 0.81 | `gur_external.csv` |
| 2.4 | Nonlinear probes: scVI keeps at least Gur-alone age signal | trees / kNN donor AUC: scVI 0.85 / 0.85 vs Gur alone 0.73 / 0.73; shuffled 0.47-0.53 | `nonlinear_probe.csv` |
| 2.5 | Continuous age (linear) is noisy at n = 53 | Spearman 0.27-0.35 for all methods vs 0.31 | `gur_external.csv` |
| 2.6 | Cell identity: scCobra misplaces Gur cells | 4 % of Gur cells next to fibroblasts (scVI 91 %) | `gur_external.csv` |
| 2.7 | Gur's age genes transfer to our datasets at gene level, not as a donor signature | gene agreement p 0.004 (wide-age) / 0.008 (all); signature ordering p 0.13 / 0.58 | `external_gur_transfer_summary.csv` |

## 3. Age module

| # | Claim | Number | Source |
|---|---|---|---|
| 3.1 | scVI-Age v2 (lambda 10): real ages beat shuffled ages on Gur | donor AUC linear / trees / kNN 0.82 / 0.86 / 0.95 vs shuffled 0.68 / 0.77 / 0.85; Spearman p 0.022 vs 0.085 | `scvi_age_v2_gur.csv`, `nonlinear_probe.csv` |
| 3.2 | Most of that gain is the scVI-Age setup, not the age loss | lambda 0: 0.80 / 0.88 / 0.92 (age loss adds ~0.02-0.03) | same |
| 3.3 | Integration and cell types kept at lambda 10 | robust ARI -0.004, kNN purity -0.004, iLISI -0.006 | `scvi_age_v2.csv`, notebook 05 |
| 3.4 | Held-out wide-age test cannot separate real from shuffled ages | 0.58-0.60 vs 0.61 | notes_weak_age_signal.md |
| 3.5 | scCobra-Age (v1, v2, v3): no age gain; age head memorises donors | Gur donor AUC lambda 10 0.66 vs lambda 0 0.63 vs shuffled 0.66 | `sccobra_age_v3_gur.csv`, notes_sccobra_age_v3.md |
| 3.6 | Gene-level age effects after integration agree weakly with Gur alone | Spearman CellANOVA 0.38, scVI 0.15-0.23, scVI-Age 0.17-0.24 | `markers_agreement.csv` |
| 3.7 | Gur alone agrees with bulk skin ageing | GTEx Skin 70-79 Up: GSEA NES 1.66 (FDR 0.03); top-200 overlap 18 vs 7.9, p 0.0005 | `markers_gsea.csv`, `markers_overlap.csv` |

## 4. Virtual ageing (Phase 2 preview)

| # | Claim | Number | Source |
|---|---|---|---|
| 4.1 | UNAGI's compound / pathway hits are not age-specific | real vs 4 shuffles agree as much as shuffles agree with each other (pathways rho 0.98 vs 0.98) | `unagi_null_*.csv`, notes_unagi_pilot.md |
| 4.2 | UNAGI trajectory: A1 and A4 fibroblasts expand with age, C subtypes shrink | (sample level; see notes) | `unagi_gur_composition.csv` |
| 4.3 | MrVI: calibrated per-cell age effect in Gur fibroblasts | z 3.5 / 2.9 / 3.0 vs 100 shuffled-age runs, p 0.01-0.02 (3 seeds); balanced design + sex, cell count, depth | `mrvi_gur_age_de.csv`, notes_mrvi_gur.md |
| 4.4 | Not created by the confounds we found | cells only: z 3.3-3.4; all cells, unbalanced: z 2.2-3.8 | same |
| 4.5 | Effect is diffuse; strongest in A1, A3, B2, B4, T1 | almost no single cell significant; those 5 subtypes significant in every seed | same |
| 4.6 | Person-distance vs age difference is not robust | p 0.02 / 0.48 / 0.39 | `mrvi_gur_age_distance.csv` |
| 4.7 | MrVI's age direction matches the donor-level analysis | gene effects vs Gur pseudobulk age t: Spearman 0.40-0.43 vs 0.00-0.05 shuffled (p 0.01) | `mrvi_gur_age_genes_vs_pseudobulk.csv` |
| 4.8 | Biology: inflammaging / senescence up, angiogenesis and collagen down | GSEA: GTEx skin ageing up (B2, T1 FDR 0.01), KEGG senescence (A1 FDR 0.03), TNF/NF-kB (A1 0.03); angiogenesis down (all cells FDR 0.006); COL1A2/3A1/5A2 down in A3 | `mrvi_gur_age_genes_gsea.csv`, `mrvi_gur_age_genes.csv` |
| 4.9 | No single gene significant after correction | 41 genes p < 0.05 in every seed (all cells); none after BH | `mrvi_gur_age_genes.csv` |

## 5. Methods lessons (limitations / discussion)

| # | Lesson | Number |
|---|---|---|
| 5.1 | Sample ids can pose as donors | Gur: 91 samples = 53 people (other 25 datasets checked: fine; one ambiguous Tabib pair, both 54 years) |
| 5.2 | Data per person can track age | Gur: samples per person rho 0.49 with age, cells 0.35, median UMI 0.30 |
| 5.3 | Sex fully confounded with old age in Gur | 7 old people, all women |
| 5.4 | Linear probes understate preserved age signal | scVI Gur donor AUC linear 0.70 vs trees / kNN 0.85 |
| 5.5 | Perturbation p-values against random gene sets are not age evidence | UNAGI (4.1) |

## Glossary (use these terms only)

| Term | Meaning |
|---|---|
| person | one human donor (Gur: `Donor identifier`) |
| sample | one sequenced biopsy / library; a person can have several |
| age signal | information about donor age that a probe can read from an embedding or expression |
| probe | the model that reads age (linear, trees = gradient-boosted trees, kNN = weighted k nearest neighbours) |
| shuffled ages | person ages permuted (within sex where stated); the negative control |
| donor AUC | young vs old separation scored per person (mean prediction per person) |
| per-cell age effect | MrVI: size of the age coefficient in each cell's regression of counterfactual shifts |
