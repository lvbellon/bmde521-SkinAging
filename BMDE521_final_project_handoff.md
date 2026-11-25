# Handoff: BMDE 521 Final Project – Skin Aging Single-Cell Integration

*Last updated: 2026-11-18*

## 1. Who and what

| Item | Details |
|---|---|
| Student | Laura V. Bellon-Padilla, MSc Computer Science (non-thesis), McGill University |
| Course | BMDE 521 – Computational Methods for Single-Cell Data Analytics (instructor: Dr. Jun Ding, Meakins-Christie Laboratories, McGill) |
| Background | Biomedical engineering, then 3 years as a Machine Learning Engineer in clinical AI. Strong ML, weaker molecular biology |
| Extra goal | Use the final project to start a **research project in Dr. Ding's lab**. He suggested a single-cell skin project at the end of class and sent the dataset |

## 2. User preferences (important)

- English only. Not a native speaker: **use the same term for each concept every time** (no synonyms).
- Explain unfamiliar terms and abbreviations in parentheses where they first appear.
- Prefers **tables and diagrams** over dense paragraphs.

## 3. Deadlines and grading

| Item | Date | Notes |
|---|---|---|
| Draft proposal | **Nov 22, 2026** | Upload to myCourses (Assignments). Counts as one of 6 homeworks |
| Presentation slides | **Nov 24, 2026** (before class) | Upload to myCourses |
| In-person presentation | Next class after Nov 24 | 10 min: background + research question, dataset, proposed methods. Laura presents **3rd** (alphabetical) |
| Final report | ~Dec 22, 2026 | 5–6 pages: Introduction, Results, Methods. No strict format |
| Final project grade | – | Presentation 20%, written report 80% |

Dr. Ding's guidance (lecture 2): the project can **develop a model** for a single-cell task or **use single-cell data to answer a biological question**. He encourages links to the student's own research and other courses.

## 4. Dataset

| Item | Details |
|---|---|
| Name | Skin Explorer (Kasper Lab, Karolinska Institutet) |
| Links | https://skin.kasperlab.org/ · https://zenodo.org/records/15784080 |
| Paper | Yuan H, et al. *J Invest Dermatol*. 2026;146(3):866–869. doi:10.1016/j.jid.2025.08.025 (PMID 40907604) |
| Content | 24 published scRNA-seq datasets of **healthy** human skin, reprocessed with one pipeline; 24 harmonized h5ad files |
| Size | 637,690 cells, 146 donors, annotated at cell-type level |
| Metadata | Formatted to CELLxGENE criteria (expected: donor age, sex, body site) – **not yet verified** |
| Access note | The agent sandbox could not reach Zenodo or skin.kasperlab.org (allowlist). The user must download files and attach them |

**No disease groups** – comparisons must be young vs. old donors, or sun-exposed vs. sun-protected skin (photoaging = aging from sun exposure).

## 5. Current project design

**Research question:** Which batch-correction method best preserves the aging signal when integrating many healthy-skin scRNA-seq datasets, and which cell types and cell–cell communications change most with age?

**Core problem:** donor age is likely confounded with dataset (different studies have different ages). Batch correction can **over-correct** (remove real biology together with the dataset effect) and erase the aging signal.

| Step | Method | Course link |
|---|---|---|
| 1. Preprocessing | Keep datasets with donor age; QC (quality control), normalization, highly variable genes (Scanpy) | BMDE 521 |
| 2. Integration benchmark | Harmony, scVI, **scCobra** (Ding lab tool, designed to reduce over-correction), CellANOVA. Batch = dataset. Metrics: iLISI, kBET (batch mixing), ARI, silhouette (cell-type preservation), plus **age predictability from the embedding** (over-correction measure) | BMDE 521 Lectures 5–6 |
| 3. Clustering and annotation | Leiden clustering, checked against Skin Explorer labels and marker genes | BMDE 521 |
| 4. Young vs. old | Cell-type proportions per donor; **pseudobulk DE** (gene counts summed per donor and cell type, DESeq2) to avoid pseudoreplication; pathway enrichment (GO, Hallmark) | BMDE 521 |
| 5. Cell–cell communication | CellChat, young vs. old (fibroblasts, keratinocytes, melanocytes, endothelial, immune cells) | BMDE 521 Lecture 7 |
| 6. Optional | "Aging clock": predict donor age per cell type from embeddings (PCA, scVI, scGPT, Geneformer), evaluated on held-out donors | Other ML course (foundation models) |

### Proposed Aim 3 (discussed, **not yet confirmed by the user**, not yet in the proposal doc)

An age-preserving extension of scVI, to make the project a model-development project (more interesting for Dr. Ding's lab):

```
scVI encoder ──► latent z ──┬──► decoder (reconstruct counts)        [standard scVI]
                            ├──► batch classifier, adversarial      → remove dataset effect
                            └──► age prediction head (auxiliary)    → keep age signal
```

- Tools: scvi-tools + PyTorch.
- Evaluation: held-out donors; check that no fake age signal appears (e.g., young vs. young comparisons). Watch for circularity, since age labels are used in training.
- Fallback: if it does not beat baselines, the benchmark + biology is still a complete project.
- Longer-term research idea for the lab ("phase 2"): covariate-aware integration (e.g., extending scCobra) or a generative "virtual aging" model (Dr. Ding's lab works on virtual cell / AI drug discovery).

### Suggested timeline

| Dates | Work |
|---|---|
| Nov 18–22 | Check age metadata, finalize proposal |
| Nov 22–24 | Slides |
| Nov 25 – Dec 3 | Preprocessing + baseline integration benchmark |
| Dec 4 – Dec 12 | Aim 3 model (if included) |
| Dec 13 – Dec 17 | Young vs. old biology (DE, pathways, CellChat) |
| Dec 18 – Dec 22 | Write report |

## 6. Literature found so far (novelty check)

| Area | Finding | Use |
|---|---|---|
| Integrated skin atlases | HSCA preprint: 34 datasets, 819,068 cells, focus on pilosebaceous unit (bioRxiv 2025, doi:10.1101/2025.09.09.675235). Monash non-diseased Human Skin Reference Atlas | Integration done before, but as **references, not for aging** |
| Skin aging, single studies | Solé-Boldo et al. 2020 (Commun Biol): ~15,000 cells, 5 samples; aging reduces fibroblast interactions. Theranostics 2025 (doi:10.7150/thno.112299): scRNA-seq + spatial, CellChat young vs. aged. Zheng et al. 2020 (Dev Cell): eyelid skin aging atlas | Small, single-lab studies → test replication across 146 donors |
| Cell–cell communication in aged skin | Vu et al. 2022 (Cell Rep 40(5)): comparative CellChat framework | Reuse approach |
| Over-correction | CellANOVA (bioRxiv 2023, PMC10197537): integration removes biological signal. Reviews note confounded batch makes results uninterpretable; few over-correction-aware metrics | Supports the benchmark as a real contribution |

Gap: no study found that combines multi-dataset skin integration + aging + over-correction evaluation. Based on ~3 searches only, so a full Google Scholar check is still needed.

## 7. Deliverables and where they are

| Item | Location / status |
|---|---|
| Proposal draft (Claude Doc) | https://claude.ai/artifact/JXS5VwSDGy92Wn5diWNYN5 – sections: Background, Research question and objectives, Dataset, Proposed methods (steps 1–6), Expected outcomes (incl. future direction), References (10). Aim 3 not added yet |
| Email to Dr. Ding | Drafted and apparently sent; he replied with the Skin Explorer links |
| Course materials | claude.ai Project "BMDE 521": lecture transcripts 1–8, lecture slides, homework A3 |

## 8. Open items / next steps

> **Update 2026-11-18:** Age metadata checked from source code (see `notes/metadata_age_audit.md`):
> `sun_exposure` is "unknown" everywhere, so the photoaging fallback was removed from the proposal.
> The scCobra citation was added (Zhao et al., Commun Biol 2025;8:233). A novelty check was done and a
> "Related work and gap" section added to the proposal (refs 11–15). Correction: the eyelid aging
> atlas is Zou et al., Dev Cell 2021 (not "Zheng 2020"). Still open: confirm donors in the h5ad files, Aim 3 decision.

1. **Verify donor age metadata** in the h5ad files (user must attach 1–2 files). Build a donor × age × dataset × body site table. If age is too sparse → switch to sun-exposed vs. sun-protected comparison.
2. **Ask the user whether to add Aim 3** to the proposal.
3. Add the **full scCobra citation** (reference 7 is a placeholder; source: BMDE 521 Lecture 6 / Ding lab).
4. Submit proposal by Nov 22 (export doc to PDF).
5. Build 10-minute slides by Nov 24: background + question, dataset, methods, plus a final "Future direction: phase 2" slide; ask Dr. Ding if it matches what he had in mind.
6. Full literature check on Google Scholar before presenting.
