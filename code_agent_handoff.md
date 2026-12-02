# Code Agent Handoff: BMDE 521 Final Project – Age-Preserving Integration of Healthy-Skin scRNA-seq

*Written 2026-11-21, **updated 2026-11-25 after the presentation, Dr. Ding's feedback and the method decision (scVI-Age + scCobra-Age, confirmed)**. Owner: Laura V. Bellon-Padilla (MSc Computer Science, McGill). Course: BMDE 521, instructor Dr. Jun Ding. General context: `BMDE521/final_project/handoff.md`.*

## 0. How to work with the user

- English only. Not a native speaker: **use the same term for each concept every time** (no synonyms). Explain abbreviations in parentheses the first time.
- Prefers **tables and diagrams** over dense paragraphs. Notebooks need short markdown explanations above code cells.
- Strong ML background (3 years ML engineer, PyTorch), weaker molecular biology: explain biology briefly.
- Python first (Scanpy ecosystem). R only if a tool requires it.
- Terms to use consistently: *integration* (not batch correction), *age signal*, *wide-age datasets*, *over-correction*, *dataset* (not study), *age module* (the new, shared part of both models), *scVI-Age* and *scCobra-Age* (the two new models; placeholder names), *base models* (scVI and scCobra, the models the age module is added to).

## 1. Deadlines and status

| Item | Date | Status |
|---|---|---|
| One-page proposal | Nov 22, 2026 | Submitted |
| Slides + presentation | Nov 24–25, 2026 | Done; Dr. Ding's feedback below |
| Final report: 5–6 pages, Introduction / Results / Methods | ~Dec 22, 2026 | To do. Report 80%, presentation 20% |

## 2. What changed after the presentation (read first)

Dr. Ding's feedback (Nov 25):
1. The key question is how to **demonstrate that the method preserves aging signals better than state-of-the-art integration methods**: genuinely superior, not just different.
2. Benchmark with **positive evidence**: overlap with known **aging markers** (aging-marker databases) and **enrichment in aging-associated pathways**, compared with baseline methods.
3. **Negative controls / trade-off**: preserving age must not damage other biology. **Cell-type resolution, batch mixing and cell-type annotation quality must be maintained.**
4. Context: integration vs. aging-signal preservation is contested; batch correction is a recurring reviewer comment in **Nature Aging**, a target journal. Review Nature Aging papers and referee comments.

**Decisions (2026-11-25, confirmed):**

| Question | Decision |
|---|---|
| Does the Dec 22 report include a new method? | **Yes, confirmed**: first versions of the new methods plus the extended benchmark |
| Which base models? | **scVI and scCobra, confirmed.** Build one separable **age module** and plug it into each: **scVI-Age first** (fast, scvi-tools), then **scCobra-Age** (Dr. Ding's method). Same module, same evaluation, so the comparison is fair |

## 3. Research question and hypotheses (updated)

**Question:** Can an age module added to integration models keep the age signal better than state-of-the-art methods across healthy-skin scRNA-seq datasets, without damaging cell-type signals, and how do dermal fibroblasts change with age?

| ID | Hypothesis | Type |
|---|---|---|
| H1a | Under partial confounding of age with dataset, existing integration methods differ in how much age signal they keep at equal batch mixing; over-correction-aware methods (scCobra, scGALA, CellANOVA) keep more than Harmony and scVI | Benchmark |
| H1b | Adding the age module to scVI and to scCobra keeps **more** age signal than each base model and all baselines (simulation, held-out age prediction, aging-marker overlap, aging-pathway enrichment) **while matching** their batch mixing and cell-type quality | New method |
| H2 | With age, superficial papillary fibroblasts (F1) decrease; fibroblasts shift to inflammatory states (F3-/F6-like) with lower collagen/ECM (extracellular matrix) genes | Biology |
| H3 | Older donors have more senescent fibroblasts (score from cell-cycle-arrest genes, **SASP ligands excluded** to avoid circularity), which send more SASP (senescence-associated secretory phenotype) signals (IL6, CXCL8, CCL2) to keratinocytes and immune cells | Biology |

Earlier review rules still apply: simulation is the primary age-signal measure; age prediction must be **within-dataset** with held-out donors; real-data reference only for methods with corrected expression; DE design `~ dataset + sex + age`; usable age evidence mainly comes from the wide-age datasets.

## 4. Data

| Item | Details |
|---|---|
| Resource | Skin Explorer (Kasper Lab, Karolinska Institutet). Yuan et al., J Invest Dermatol 2026;146(3):866–869, doi:10.1016/j.jid.2025.08.025 |
| Download | Zenodo record 15784080 (https://zenodo.org/records/15784080): 24 harmonized h5ad files + code zip |
| Code | https://github.com/kasperlab/SkinExplorer (`0_preprocessing/Step 2/*.r` = per-dataset metadata curation) |
| Size | 637,690 cells, 146 donors; donor age recorded for 17 datasets |
| Access note | Claude's cloud sandbox could NOT reach zenodo.org. Run locally / on Colab, or the user attaches files |

### Metadata facts already found (from preprocessing code; verify in h5ad)

| Issue | Datasets |
|---|---|
| Age set to "unknown" | Cheng_Cho_CellReports_2018, He_Guttman_JACI_2020, Wiedemann_Andersen_CellReports_2023 |
| Only age range (no years) | Kim_Nagao_NatureMedicine_2020, Takahashi_Lowry_JID_2020 |
| Donor ID "unknown" | Cheng 2018, He 2020, Wiedemann 2023; check Reynolds_Haniffa_Science_2021 |
| Wide age range within one dataset | Zou 2021 (eyelid, 18–76, 9 donors), Belote 2021 (24–81), Solé-Boldo 2020 (25–70), Xu 2022 (18–78); the slide chart also shows Reynolds 2023 (scalp), Tabib 2021, Theocharidis 2022 as wide-range (donor counts to verify) |
| Young-only / old-only datasets | e.g., Liu 2024 (young only), Ji 2020 (old only): age equals dataset |
| Sorted populations | Ji_Khavari_Cell_2020 (CD45− / CD45+) |
| Sun exposure | "unknown" in all datasets |

Expected obs columns (verify): `donor_id`, `age_years`, `age_range`, `sex`, `anatomical_region_level_1/2/3`, cell type labels, dataset ID. Check whether `.X` or `.raw`/layers hold **raw counts** (needed for scVI, DESeq2, simulation).

## 5. Environment

| Env | Packages | Notes |
|---|---|---|
| `skin-main` (Python 3.10/3.11) | scanpy, anndata, scvi-tools, torch, harmonypy, decoupler, gseapy, liana, pydeseq2, scikit-learn, scib-metrics, matplotlib, seaborn | Core; scVI-Age lives here |
| `skin-lab-tools` | scCobra, scGALA (GitHub: mcgilldinglab). **Install scCobra in week 1 and read its training loop**: scCobra-Age needs access to its latent space and loss | May need separate envs. Dual license (PolyForm Noncommercial): academic use is fine |
| R (optional) | CellANOVA (check for a Python version), DESeq2 | rpy2 or separate R scripts |
| GPU | Recommended (Colab T4 is enough for dermal or fibroblast subsets) | |

## 6. New method (H1b): one age module, two base models — CONFIRMED

### 6a. Why both

| Model | Role | Course fit | Lab fit |
|---|---|---|---|
| **scVI-Age** | First, fast prototype; proves the age module works | scvi-tools custom modules; well documented | Standard base, easy to explain to reviewers |
| **scCobra-Age** | Second; the age module inside Dr. Ding's method | New codebase, so it starts after scVI-Age works | Dr. Ding's method → natural path to the lab paper (Nature Aging) |
| CellANOVA-style control pool | Not built; CellANOVA stays a baseline | – | – |

### 6b. The shared age module

```
                                   ┌──► base-model losses (scVI: ELBO; scCobra: contrastive + domain adaptation + reconstruction)
cells ──► base encoder ──► latent z┤
                                   ├──► GRL ─► dataset classifier      → remove dataset effect (adversarial)   [only if the base has none]
                                   └──► age head (small MLP)           → keep age signal (age module)
```

| Part | Detail |
|---|---|
| Interface | `AgeModule(latent_dim)` in `src/age_module.py`: returns age loss (and optional dataset-adversary loss) from z. Same code for both base models |
| Age head | Small MLP on z predicting age group (< 40 / ≥ 60; donors aged 40–59 masked) or continuous age; weight λ_age. Trained **only on training donors** |
| Dataset adversary | Gradient reversal layer (GRL) + dataset classifier, weight λ_adv. scVI needs it; scCobra already has domain adaptation, so check whether it is needed there |
| scVI-Age | scVI (negative binomial likelihood, dataset as decoder covariate) + age module. scvi-tools custom `BaseModuleClass` / `TrainingPlan`, or clean PyTorch |
| scCobra-Age | scCobra's encoder and losses unchanged + age module on its latent space. Add the age loss to its training loop; keep its default settings otherwise |

### 6c. Rules against circularity (critical for reviewers)

| Risk | Rule |
|---|---|
| Age labels used in training and in evaluation | All age metrics on **held-out donors** (GroupKFold by donor) and on a **held-out dataset** (leave-one-wide-age-dataset-out). Same splits for both models |
| Aging markers/pathways leak into training | Markers and pathway gene sets are used **only for evaluation**, never in the loss or for gene selection |
| The age head creates fake age structure | **Shuffled-age training** ablation must NOT improve held-out age metrics; **young-vs-young** check must show no age signal |
| Hyperparameters tuned on test data | Choose λ_age (and λ_adv) on validation donors only, with one fixed rule for both models: largest λ_age that keeps iLISI and per-cell-type ARI within a small margin of the base model (e.g., ≤ 0.02 drop; agree with the user) |

### 6d. Ablations (for each base model)

| Model | Age module | Question it answers |
|---|---|---|
| Base (scVI / scCobra) | off | Baseline |
| Base + adversary only (scVI) | λ_age = 0 | Does stronger dataset removal hurt age? (expected: yes, over-correction) |
| **Base + age module** | on | Main model |
| Base + age module, shuffled ages | on, shuffled labels | Negative control: the improvement must disappear |

Key result to show: **the age module improves both base models in the same way**, which means the gain comes from the module, not from one architecture.

## 7. Benchmark design (Dr. Ding's request)

Compare scVI-Age and scCobra-Age against: no integration, Harmony, scVI, scCobra, scGALA (standalone pipeline), CellANOVA.

### 7a. Positive evidence: does the method keep the age signal?

| Metric | How | Note |
|---|---|---|
| Simulated age effect (main) | Add a known age effect to chosen genes in raw counts (binomial thinning / scaling) at 3 confounding levels (balanced, partial, full); integrate; measure recovery (recall, effect-size correlation) | Ground truth is known. For the age models, evaluate on held-out donors |
| Within-dataset age prediction | Held-out donors (GroupKFold by donor) inside each wide-age dataset; R² or AUC for age group | Leftover dataset effects cannot help |
| **Aging-marker overlap** | Overlap between each method's young-vs-old genes (pseudobulk DE after integration, held-out data) and aging-marker databases; enrichment (hypergeometric test / odds ratio), precision@k | Candidate databases: GenAge (Human Ageing Genomic Resources), CellAge (senescence genes), SenMayo, Aging Atlas. **Verify current versions and licenses before use** |
| **Aging-pathway enrichment** | GSEA (gene set enrichment analysis) on each method's ranked age effects; compare normalized enrichment scores | Candidate sets: GO "aging" (GO:0007568), Reactome "Cellular Senescence", KEGG "Cellular senescence", MSigDB Hallmark inflammatory sets (verify IDs). gseapy or decoupler |
| Real age effects | Wide-age reference (pseudobulk DE inside each wide-age dataset) vs. corrected genes | Methods with corrected genes (scVI, scVI-Age, CellANOVA; check scCobra's decoder) |

### 7b. Negative controls: does the method damage other biology?

| Check | How | Requirement |
|---|---|---|
| Cell-type integrity | ARI, NMI, silhouette **per cell type**; cell-type annotation accuracy (label transfer to a held-out dataset) | Not worse than the base model |
| Batch mixing | iLISI, kBET (scib-metrics) | Comparable; compare methods **at equal batch mixing** |
| Shuffled-age control | Age metrics with shuffled donor ages | Score ≈ 0 |
| Fake age signal | Young-vs-young split (random donors from the same age group) | No age signal |
| Dissociation stress | Stress-gene score must not become "age" | Check correlation with age effects |

Show results as **trade-off plots**: x = batch mixing (iLISI), y = age-signal score, colour = per-cell-type ARI; arrows from each base model to its "-Age" version.

### 7c. Calibrated age-signal score (as shown on slide 11)

**Score = (S_method − S_shuffled) / (S_reference − S_shuffled)**

| Term | Meaning |
|---|---|
| S_method | How much age signal a method keeps (simulation: correlation between known and recovered effects; real data: held-out age prediction) |
| S_shuffled | Same measure with shuffled ages (negative control) |
| S_reference | Wide-age datasets without integration (positive control) |

0 = no more than shuffled; 1 = as much as the unintegrated wide-age data. Report raw components too; the score can fall outside [0, 1]. Inspired by the calibration idea in Miller et al., Nat Biotechnol 2026.

## 8. Pipeline (repo layout + steps)

```
bmde521-skin-aging/
├── data/raw/            # 24 h5ad (not committed)
├── data/processed/
├── notebooks/
│   ├── 00_metadata_audit.ipynb
│   ├── 01_preprocess_merge.ipynb
│   ├── 02_integration_baselines.ipynb
│   ├── 03_age_signal_benchmark.ipynb        # simulation, held-out age, calibrated score
│   ├── 03b_markers_pathways.ipynb          # aging-marker overlap + pathway enrichment
│   ├── 03c_negative_controls.ipynb         # cell-type integrity, batch mixing, fake age signal
│   ├── 04a_scvi_age.ipynb                  # scVI-Age: train, tune, ablations
│   ├── 04b_sccobra_age.ipynb               # scCobra-Age: train, tune, ablations
│   ├── 05_fibroblast_subtypes.ipynb
│   ├── 06_pseudobulk_de_pathways.ipynb
│   ├── 07_senescence.ipynb
│   └── 08_cell_communication.ipynb
├── src/ (age_module.py, scvi_age.py, sccobra_age.py, metrics.py, simulate.py, markers.py, splits.py, plotting.py)
├── results/figures/, results/tables/
└── README.md
```

| Step | Notebook | Task | Output |
|---|---|---|---|
| 0 | 00_metadata_audit | Load each h5ad (backed mode); dataset × donors × age × sex × body site × technology × n_cells × n_fibroblasts; raw-count check | `metadata_audit.csv` + donor-age plot. **First deliverable** |
| 1 | 01_preprocess_merge | Harmonize gene IDs; keep datasets with age; QC; doublets; dissociation-stress score (FOS, FOSB, JUN, JUNB, EGR1, HSPA1A/B…); age groups (< 40 vs ≥ 60) + continuous age; **fix donor splits** (train / validation / test donors; held-out dataset) in `splits.py` | merged AnnData + split file |
| 2 | 02_integration_baselines | No integration (PCA), Harmony, scVI, scCobra, scGALA, CellANOVA; batch = dataset; dermal cells, subsample per donor if needed | embeddings / corrected genes |
| 3 | 03 / 03b / 03c | Section 7 metrics for baselines; the pipeline must accept any new method | benchmark tables + figures |
| 4a | 04a_scvi_age | Age module + scVI; tune on validation donors; ablations | scVI-Age results |
| 4b | 04b_sccobra_age | Same age module + scCobra; same tuning rule; ablations | scCobra-Age results |
| 5–8 | 05–08 | Biology on the best method: subtypes F1–F6 by label transfer, pseudobulk DE `~ dataset + sex + age`, senescence (cell-cycle arrest; SenMayo minus SASP ligands as robustness), LIANA+ per donor | H2/H3 results |

### Fibroblast subtype markers (Steele et al., Nat Immunol 2025, doi:10.1038/s41590-025-02267-8)

| Subtype | Markers |
|---|---|
| F1 superficial (papillary) | COL13A1, COL18A1, COL23A1, WIF1, NKD2 |
| F2 universal (reticular) | PI16, CD34, MFAP5 |
| F2/3 perivascular | F2+F3 markers, PPARG |
| F3 FRC-like | CCL19, CD74, HLA-DRA |
| F4 hair follicle | DPEP1, TNN/COCH, HHIP |
| F5 Schwann-like | NGFR, RAMP1 |
| F6 inflammatory myofibroblast | IL11, MMP1, CXCL8, IL7R |

Atlas data for label transfer: https://cellatlas.io/studies/skin-fibroblast

## 9. Figures needed (report)

1. Metadata audit: donor ages per dataset (confounding).
2. Age module diagram (section 6b), plugged into scVI and scCobra.
3. UMAP grid: unintegrated vs. all methods incl. scVI-Age and scCobra-Age, coloured by dataset / cell type / age.
4. **Trade-off plot**: batch mixing vs. age-signal score, ARI as colour; arrows base → "-Age".
5. Simulation recovery per method and confounding level.
6. **Aging-marker overlap and pathway enrichment per method.**
7. **Ablation table** for both base models (section 6d) and negative controls.
8. Fibroblast biology: subtype proportions, DE/pathways, senescence fraction, SASP ligand → receptor changes.

## 10. Pitfalls

| Pitfall | Handling |
|---|---|
| Circularity (age labels in training) | Section 6c: held-out donors/datasets, shuffled-label ablation, fixed tuning rule |
| Unfair comparison between the two models | Same age module, splits, tuning rule and metrics for scVI-Age and scCobra-Age |
| scCobra code is hard to modify | Read its training loop in week 1; if blocked by Dec 15, report scVI-Age only and keep scCobra-Age as Phase 2 |
| Marker leakage | Aging markers/pathways only for evaluation |
| Pseudoreplication | Donor-level tests only (pseudobulk, per-donor fractions) |
| Few donors with age | Splits by donor; report uncertainty (bootstrap over donors) |
| Age confounded with dataset | `~ dataset + age`; wide-age datasets as primary real-data evidence |
| ARI hides differences | Per-cell-type metrics + always inspect UMAPs |
| Dissociation stress mimics inflammation/age | Stress score; check it is not driving age effects |
| Memory (637k cells) | Backed mode, datasets with age only, dermal/fibroblast subsets |
| Body site (eyelid, scalp) | Mostly within dataset; sensitivity analysis without eyelid/scalp datasets |

## 11. Checkpoints

| Date | Goal |
|---|---|
| Nov 28 | Metadata audit; donor splits fixed; scCobra, scGALA, CellANOVA installed; scCobra training loop understood |
| Dec 3 | Baselines + simulation + held-out age prediction + negative controls |
| Dec 8 | Marker overlap + pathway enrichment; calibrated score; **scVI-Age v1** in the benchmark |
| Dec 12 | scVI-Age tuning + ablations; **scCobra-Age v1** in the benchmark |
| Dec 15 | scCobra-Age tuning + ablations; choose the best method |
| Dec 18 | Fibroblast biology (H2, H3) on the best method |
| Dec 22 | Report submitted |

Fallbacks: if scCobra-Age is not ready by Dec 15 → report scVI-Age only. If neither "-Age" model is better → report the extended benchmark + ablations as the result (still a complete project), with the age module as future work.

### Revised timeline (2026-12-02; deadline Dec 22 confirmed; work about one week ahead)

| Dates | Work | Status |
|---|---|---|
| Dec 1 | scVI-Age v1 + v2 (seeds, shuffled control, selection rule), markers + pathways, notebook 05; Gur 2022 external real-age test (notebook 03, section 11); UNAGI installed + tutorial | done |
| Dec 2–3 | scCobra-Age runs + evaluation; UNAGI pilot runs: A = Gur (single study), B0–B2 = integrated fibroblasts (uncorrected / CellANOVA / scVI-Age) | running |
| Dec 4–7 | scCobra-Age decision; UNAGI analysis (trajectory, top drugs and pathways, how well B0–B2 reproduce A); optional simulation seeds | |
| **Dec 8–10** | **Report draft**: structure, introduction, methods, benchmark + simulation + Gur + scVI-Age sections | |
| Dec 11–15 | scCobra-Age and UNAGI ("Phase 2 preview: virtual skin ageing for intervention") sections; final figures | |
| Dec 16–19 | Revision: consistency, terms, references, limitations | |
| Dec 20–22 | Final checks; submit by **Dec 22** | |

Decision point: scCobra-Age by Dec 7 (at the latest Dec 12), otherwise it moves to Phase 2. The fibroblast-biology step (H2, H3) is replaced by the UNAGI pilot.

Parallel (not code): review Nature Aging single-cell papers and their peer review files for recurring batch-correction concerns (Dr. Ding's request).

## 12. Phase 2 (after the course, lab project)

Refine scCobra-Age (or the better model); extend the benchmark to more tissues and datasets; target Nature Aging. Earlier future ideas (UNAGI, Squidiff, CellAgentChat) stay optional.

## 13. Key references

Skin Explorer (Yuan 2026) · Fibroblast atlas (Steele 2025, Nat Immunol) · Solé-Boldo 2020 · Zou 2021 · scCobra (Zhao 2025, Commun Biol) · scGALA (Jiang et al. 2025, Nat Commun, doi:10.1038/s41467-025-66644-5) · CellANOVA (Zhang et al. 2025, Nat Biotechnol, doi:10.1038/s41587-024-02463-1) · scVI (Lopez 2018) · Harmony (Korsunsky 2019) · scIB (Luecken 2022, Nat Methods) · Miller et al. 2026 (Nat Biotechnol, calibrated metrics) · Boiarsky et al. 2023 (bioRxiv, simple baselines) · LIANA+ (Dimitrov 2024) · SenMayo (Saul 2022) · CCC methods review (Li et al. 2026, Nat Methods) · Squidiff (He 2025, Nat Methods).
