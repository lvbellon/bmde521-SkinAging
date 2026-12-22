# Nature Aging literature review: batch correction in single-cell aging studies

Nov 25, 2026 · @Pedro · *Updated Nov 25, 2026 (second pass: full texts via Europe PMC, preprints)*

## Summary

| Question | Answer |
| --- | --- |
| What integration do Nature Aging single-cell papers use? | Standard tools only: **scVI**, **Harmony**, or **Seurat anchor-based integration (CCA / rPCA)**. The batch key is the sample, donor, sequencing pool or experimental batch, never the dataset alone |
| Do they measure whether integration removed age signal? | **No.** None of the 7 papers checked measures age-signal loss after integration. Age findings are defended *after* integration: pseudobulk DE (differential expression) with batch covariates, mixed models with batch and donor random effects, Milo, confounder checks, cross-tissue agreement, lab validation |
| Do they report integration metrics? | **No** (0 of 7). Method choice is qualitative ("best alignment"): HAECA and the *C. elegans* atlas compared CCA, rPCA and Harmony by eye; the muscle atlas compared scVI with Harmony in a supplementary note |
| Are peer review files available? | **Not for the 5 open-access papers read in full.** Each has only a "Nature Aging thanks … reviewers" sentence and no peer review file. Unlike *Nature*, Nature Aging does not seem to publish peer review files routinely (to confirm on the journal's site) |
| What does this mean for us? | A calibrated age-signal score, measured for every integration method, is a real gap. It is the strongest part of our story for Nature Aging |

## How this review was done

| Item | Details |
| --- | --- |
| Type | Narrative (targeted) review, not systematic. One reviewer. Search date: Nov 25, 2026 |
| Sources | Web search (nature.com and general); Europe PMC REST API (open-access full-text XML); bioRxiv and Research Square preprints |
| Included | Nature Aging single-cell or single-nucleus papers that combine samples, donors or datasets and test age effects; plus comparison papers (npj Aging, *Nature*) and integration-method papers |
| Access limits | nature.com article pages redirected to a login page for the automated reader. Full texts came from Europe PMC (5 papers) and preprints (2 papers). Supplementary notes were **not** read |
| Not done yet | Systematic search of all Nature Aging single-cell papers; reading supplementary notes; peer review files (none found) |

## Peer review files

| Finding | Evidence |
| --- | --- |
| No peer review file in the 5 open-access papers | Europe PMC full texts of the kidney, mammary, muscle, endothelial and *C. elegans* papers list only Reporting Summary, Supplementary Information/Tables and Source data. Their "Peer review information" sentence only thanks the reviewers |
| *Nature* (flagship) now publishes peer review files for all new research papers by default | Springer Nature press release on transparent peer review |
| First draft said several 2026 Nature Aging papers state "Peer reviewer reports are available" | **Not confirmed** in this pass (nature.com pages not readable). Check by hand in a browser, starting with the immunosenescence paper |

**Consequence:** reviewer concerns must mostly be **inferred** from what authors added (covariates, supplementary notes, limitations). Better sources of real referee comments: *Nature*, *Nature Communications* and *Communications Biology* single-cell aging papers, which publish peer review files.

## Recurring reviewer concerns

Inferred from analyses that authors added in Methods, supplementary notes and limitations.

| Concern | Example paper | How authors answered |
| --- | --- | --- |
| Other factors explain the age effect (sex, BMI, clinical history) | Muscle atlas | Tested hospital stay (proxy for ventilation), BMI and sex: they "do not affect the major aging trends" |
| Why this integration method? | Muscle atlas; HAECA; *C. elegans* atlas | scVI vs Harmony (Supplementary Note 1); CCA vs Harmony vs rPCA, chosen by visual "best alignment". No metrics |
| Cells are not independent replicates (pseudoreplication) | HAECA; immunosenescence | Pseudobulk per donor (HAECA, DESeq2); mixed models with **donor** and **sequencing pool** random effects (immunosenescence) |
| Batch effects drive age effects | Immunosenescence; HAECA; mammary | Batch as a **covariate or random effect** in the age test (sequencing pool; study + cells-vs-nuclei), not only as an integration key |
| Age is unbalanced across studies | HAECA | Young vs aged split at each tissue's median age; stated as a limitation ("not always well-balanced") |
| Cells vs nuclei differ technically | HAECA; muscle atlas | Cells-vs-nuclei corrected by integration and used as a DE covariate; trajectory analysis restricted to cells only |
| Are age signals batch artifacts? | HAECA | Indirect evidence only: signatures recur across tissues, strict gene filtering, validation in human skin, cell lines and mice. No formal test |
| Is integration quality good? | HAECA | Qualitative only: subclusters and markers match published atlases |

## How Nature Aging single-cell papers handled integration

| Paper | Data | Integration method and batch key | How age confounding was handled |
| --- | --- | --- | --- |
| Kedlian et al., 2024, human skeletal muscle aging atlas | 8 young + 9 aged human donors; 90,902 cells + 92,259 nuclei; plus mouse (5 young, 3 aged) and public datasets | **scVI** for cells + nuclei. Batch = SampleID; covariates species, 10x chemistry, muscle type, sex (*from a summary of the full text; to verify in Methods*). Harmony compared in Supplementary Note 1 | Age is **not** an integration covariate. Milo on the scVI embedding; linear mixed-effects models with technical and biological covariates; confounders (hospital stay, BMI, sex) tested |
| Dobner et al., 2026, Human Aging Endothelial Cell Atlas (HAECA) | 34 public studies; 375,829 endothelial cells; 290 samples; 12 tissues; cells + nuclei | **Seurat 5.1 anchor-based integration ("rPCA")**, per tissue; batch = **donor** (donors < 100 cells removed); 2,000 HVGs (highly variable genes), 30 PCs. CCA, Harmony and rPCA compared; rPCA "resulted in the best alignment of datasets across donors and studies". Pan-tissue integration only for visualization | Young vs aged split at each tissue's median age (< 60 / ≥ 60 for brain and kidney). **Pseudobulk per donor, DESeq2**, covariates **study + sampling method (cells vs nuclei)**; ≥ 3–4 donors per age group. No integration metrics. Limitation: age distributions "not always well-balanced" |
| Sopena-Rios et al., 2026, sex-specific immunosenescence | 982 donors (OneK1K cohort), ~1.27 million PBMCs (peripheral blood mononuclear cells); one cohort | **Harmony** (v1.0.3), batch = **sequencing pool**; Harmony embedding used only for the Milo graph. Cell types by Azimuth reference mapping per pool | One cohort, so no multi-dataset batch. Batch handled **in the models**: Milo `counts ~ Age + (1|Sequencing pool) + (1|Donor)`; proportions `CLR ~ Age + (1|Sequencing pool)`; DE stratified by sex with pool and cells-per-donor covariates. *Read from the Research Square preprint (2025)* |
| Jeong et al., 2026, cross-species kidney epigenome atlas | 12 human donors (7 kidney disease, 5 reference); mouse 3 young (4 mo) + 3 aged (20 mo); DNA methylation (sciMET), multiome, Xenium | **Harmony** on metacell PCA of methylation bins; batch key not stated. Human samples "pooled for processing in one batch and deconvoluted based on SNPs" | Design avoids batch: pooling in one batch; healthy vs altered cells compared within the same donors. Age from an epigenetic clock (mouse young vs aged). No integration metrics |
| Angarola et al., 2025 (online 2024), mammary aging atlas | **Mouse**: 3 vs 18 months; scRNA-seq n = 6 per age, snATAC-seq n = 3 per age | **Harmony**, batch = experimental batch ("batch 1 replicates 1–2–3; batch 2 replicates 4–5–6") | Age composition per batch not stated. DE = union of **cell-level** logistic regression and pseudobulk DESeq2 (batch covariate not stated). "The experiments were not randomized" |
| Gao et al., 2024, *C. elegans* aging atlas | Worms at days 1, 6, 12, 14; n = 3 per time point; 241,969 nuclei | **Seurat CCA**; CCA, rPCA and Harmony tested, best one chosen (*from a summary; to verify*) | ANOVA across time points; aging clocks validated leave-one-batch-out (*from a summary*). No integration metrics |
| *For comparison:* Filippov, Schauser & Peterson, 2024, *npj Aging*, PBMC aging atlas | 7 datasets, > 1 million cells, 103 donors; young ≤ 40, old > 60 | **scVI** across datasets; Harmony as a cross-check (highly correlated cell-type proportions) | Same young / old thresholds as our project (< 40 / ≥ 60 vs ≤ 40 / > 60) |
| *For comparison:* lifespan atlas of the human prefrontal cortex, 2026, *Nature* | Multiple data resources | **Harmony**; DE model `expression ~ age + batch + sex`, batch = data resource | Dataset as a covariate in DE, like our `~ dataset + sex + age` |

**Pattern:** the field integrates with scVI, Harmony or Seurat anchors, with a fine batch key (sample, donor, pool). It then protects the age result **downstream**: pseudobulk or mixed models that include batch, donor and technology. Nobody measures how much age signal the integration itself kept or removed, and nobody reports integration metrics.

## Integration methods that try to keep biological signal

| Paper | Main point | Use for us |
| --- | --- | --- |
| Li et al., 2026, *Nature Computational Science*, "Toward informed batch correction" | Donor variability can be batch or biology, depending on the question; recommends conditioning integration on biological covariates (scANVI, scPoli, biolord) and evaluating with sample-level scores such as Milo | Supports the age module. Cite scANVI, scPoli and biolord as related work |
| Zhang et al., 2025, *Nature Biotechnology*, CellANOVA | Integration removes biological signal; recovers it with a control pool | Baseline |
| Hu et al., 2025, *Communications Biology*, RBET | LISI and kBET do not detect over-correction | Do not rely on iLISI alone. Report it next to the age-signal score |
| Yi et al., 2025, *Genome Biology*, scIB-E | scIB (single-cell integration benchmarking) misses **within-cell-type** variation; extended metrics + correlation-based loss | Age is a within-cell-type signal: use scIB-E-style metrics as a second negative control |

## Implications for the benchmark and the age module

| Finding | What it means for our project |
| --- | --- |
| The field uses scVI, Harmony or Seurat anchors with sample / donor / pool as the batch key | Our baselines match the field. Age is a donor-level property, so a donor batch key can remove it: compare **batch key = dataset vs batch key = donor** |
| No paper measured how much age signal integration keeps; no paper reported integration metrics | The calibrated age-signal score is our main contribution. Make it the main figure |
| Strong papers put batch **in the statistical model** (pool / study / cells-vs-nuclei as covariate or random effect) | Our real-data readout: pseudobulk DE `~ dataset + sex + age`, and Milo `~ age + (1|dataset) + (1|donor)` on each method's embedding |
| Authors answered reviewers with confounder checks | Add checks for sex, body site and technology in Skin Explorer |
| Milo is the standard for age changes in cell abundance | Add Milo on each method's embedding as a second readout (fibroblast subtypes F1–F6) |
| Age imbalance across studies is an admitted limitation (HAECA) | Our held-out dataset and the young-vs-young control address it directly |
| Method choice by visual "best alignment" | Our trade-off plot (batch mixing vs age-signal score vs cell-type ARI) gives a quantitative answer to "why this method?" |
| Age thresholds in the literature: < 40 / ≥ 60 (npj Aging PBMC atlas); median split (HAECA) | Our < 40 / ≥ 60 groups are standard. Median split as a sensitivity analysis |
| Nature Aging peer review files are not available | Read peer review files of *Nature* / *Nature Communications* single-cell aging papers instead |

## Next steps

1. Open by hand (browser, McGill login) the immunosenescence, kidney and HAECA pages on nature.com: confirm whether a peer review file exists.
2. Read Supplementary Note 1 of the muscle atlas (scVI vs Harmony) and confirm its batch key and covariates.
3. Collect peer review files from *Nature* / *Nature Communications* single-cell aging papers (e.g., the 2026 prefrontal cortex lifespan atlas) for real referee comments on batch correction.
4. Systematic search of Nature Aging single-cell papers from 2024 to 2026, to replace this narrative sample of 7 papers.

## Sources

- Kedlian et al., Human skeletal muscle aging atlas, *Nature Aging* 2024: https://www.nature.com/articles/s43587-024-00613-3 (full text: Europe PMC PMC11108788)
- Dobner et al., HAECA, *Nature Aging* 2026, doi:10.1038/s43587-026-01247-3: https://www.nature.com/articles/s43587-026-01247-3 (full text: Europe PMC PMC13754600; preprint https://www.biorxiv.org/content/10.1101/2025.08.18.669055)
- Sopena-Rios et al., sex-specific immunosenescence, *Nature Aging* 2026: https://www.nature.com/articles/s43587-026-01099-x (preprint read: Research Square, doi:10.21203/rs.3.rs-6784948/v1)
- Jeong et al., cross-species kidney epigenome atlas, *Nature Aging* 2026: https://www.nature.com/articles/s43587-026-01221-z (full text: Europe PMC PMC13661257)
- Angarola et al., mammary aging atlas, *Nature Aging* 2025: https://www.nature.com/articles/s43587-024-00751-8 (full text: Europe PMC PMC11754115)
- Gao et al., *C. elegans* aging atlas, *Nature Aging* 2024: https://www.nature.com/articles/s43587-024-00631-1 (full text: Europe PMC PMC11257944)
- Filippov, Schauser & Peterson, integrated single-cell atlas of blood immune cells in aging, *npj Aging* 2024: https://www.nature.com/articles/s41514-024-00185-x
- Lifespan single-cell transcriptomic atlas of the human prefrontal cortex, *Nature* 2026: https://www.nature.com/articles/s41586-026-10271-7
- Li et al., Toward informed batch correction for single-cell transcriptome integration, *Nature Computational Science* 2026: https://www.nature.com/articles/s43588-025-00943-1
- Hu et al., RBET, *Communications Biology* 2025: https://www.nature.com/articles/s42003-025-07947-7
- Yi et al., scIB-E, benchmarking deep learning methods for biologically conserved single-cell integration, *Genome Biology* 2025: https://link.springer.com/article/10.1186/s13059-025-03869-z
- Springer Nature, transparent peer review now standard for *Nature*: https://group.springernature.com/fr/group/media/press-releases/transparent-peer-review-now-standard-for-nature/27788498
