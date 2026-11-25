# Handoff: BMDE 521 Final Project – Skin Aging Single-Cell Integration

*Last updated: 2026-11-25 (after the presentation, Dr. Ding's feedback and the confirmed method decision). The design details for coding are in `code_agent_handoff.md`.*

## 1. Who and what

| Item | Details |
|---|---|
| Student | Laura V. Bellon-Padilla, MSc Computer Science (non-thesis), McGill University, McGill ID 261302454 |
| Course | BMDE 521 – Computational Methods for Single-Cell Data Analytics (instructor: Dr. Jun Ding, Meakins-Christie Laboratories, McGill). TA: Kailu Song |
| Background | Biomedical engineering, then 3 years as a Machine Learning Engineer in clinical AI. Strong ML, weaker molecular biology |
| Extra goal | Use the final project to start a **research project in Dr. Ding's lab**. He suggested a single-cell skin project and sent the dataset. After the presentation he said his lab has ongoing aging studies and sees a publication opportunity (Nature Aging) |

## 2. User preferences (important)

- English only. Not a native speaker: **use the same term for each concept every time** (no synonyms).
- Explain unfamiliar terms and abbreviations in parentheses where they first appear.
- Prefers **tables and diagrams** over dense paragraphs.

## 3. Deadlines and status

| Item | Date | Status |
|---|---|---|
| One-page proposal (Homework 6) | Nov 22, 2026 | **Submitted** (LaTeX PDF, author "Laura V. Bellon-Padilla") |
| Presentation slides | Nov 24, 2026 | **Uploaded** to myCourses |
| Presentation | Nov 25, 2026 | **Done.** Dr. Ding's feedback is in section 5 |
| Final report | ~Dec 22, 2026 | 5–6 pages: Introduction, Results, Methods. No strict format |
| Final project grade | – | Presentation 20%, written report 80% |

Course options (Dr. Ding, lecture 2): the project can **develop a model** for a single-cell task or **use single-cell data to answer a biological question**.

## 4. Dataset

| Item | Details |
|---|---|
| Name | Skin Explorer (Kasper Lab, Karolinska Institutet) |
| Links | https://skin.kasperlab.org/ · https://zenodo.org/records/15784080 · https://github.com/kasperlab/SkinExplorer |
| Paper | Yuan H, et al. *J Invest Dermatol*. 2026;146(3):866–869. doi:10.1016/j.jid.2025.08.025 |
| Content | 24 published scRNA-seq datasets of **healthy** human skin, reprocessed with one pipeline; 24 harmonized h5ad files |
| Size | 637,690 cells, 146 donors; donor age recorded for 17 datasets |
| Access note | Claude's cloud sandbox cannot reach Zenodo. The user downloads the files, or the code runs locally / on Colab |

Age is **partly confounded with dataset**: some datasets have only young or only old donors. The wide-age datasets (young and old donors in one dataset) are the anchor for the age signal.

## 5. Dr. Ding's feedback after the presentation (Nov 25, 2026)

| Topic | What he said |
|---|---|
| Core challenge | Show that **the method** preserves aging signals **better** than state-of-the-art batch-correction (integration) methods. Reviewers must be convinced it is genuinely superior, not just different |
| Benchmark ideas | (1) **Overlap with known aging markers** from existing aging-marker databases. (2) **Enrichment in aging-associated pathways**, compared with baseline methods |
| Critical trade-off | Preserving the age signal must **not damage other biological signals**, especially cell-type signals. Batch mixing and cell-type annotation quality must be maintained |
| Field context | Integration vs. aging-signal preservation is an open, contested problem: some reviewers demand batch correction, others argue against it, and existing methods cannot remove batch effects without damaging biology |
| Opportunity | Strong publication opportunity: **Nature Aging** publishes single-cell studies, and batch correction is a recurring reviewer comment. Dr. Ding's lab has ongoing aging studies |
| Next steps he listed | (1) Design a benchmarking strategy with **positive evidence** (marker overlap, pathway enrichment) and **negative controls** (cell-type signal integrity after correction). (2) Review Nature Aging papers and their referee comments on batch correction, to anticipate reviewer concerns |

### What changes in the project

| Before the presentation | After the feedback |
|---|---|
| Benchmark 5 existing integration methods with an age-signal preservation score | Build an **age module** that keeps the age signal, add it to the **base models scVI and scCobra**, and prove it beats the existing methods. The benchmark and the score become the **evaluation framework** |
| Score = simulation + within-dataset age prediction + controls | Add **aging-marker overlap** and **aging-pathway enrichment** (positive evidence) and make **cell-type integrity + batch mixing** a hard requirement (negative controls) |
| Biology (H2, H3) is the second half | Biology stays, but runs on the best method, ideally one of the new ones |

### Decisions (Nov 25, 2026, confirmed)

| Question | Decision |
|---|---|
| New method in the Dec 22 report? | **Yes, confirmed** |
| Base models | **scVI and scCobra, confirmed**: one shared age module; **scVI-Age first** (fast prototype), then **scCobra-Age** (Dr. Ding's method, path to the lab paper). Fallback: scVI-Age only if scCobra-Age is not ready by Dec 15 |

## 6. Literature found so far (novelty check)

| Area | Finding | Use |
|---|---|---|
| Integrated skin atlases | HSCA preprint: 34 datasets, 819,068 cells (bioRxiv 2025, doi:10.1101/2025.09.09.675235). Fibroblast atlas: Steele et al., Nat Immunol 2025, 251 donors, age not analyzed | Integration done before, but **not for aging** |
| Skin aging, single studies | Solé-Boldo 2020 (5 donors), Zou 2021 eyelid (9 donors), Pan and Wu 2026 (2 datasets, 14 donors) | Small studies → replication across datasets |
| Over-correction | CellANOVA (Zhang et al., Nat Biotechnol 2025): integration removes biological signal; recovers it with a control pool. scCobra (Ding lab): contrastive learning, limits over-correction. scGALA (Ding lab, Nat Commun 2025): graph-based cell alignment, standalone pipeline or enhancer | Baselines; scVI and scCobra are also the base models for the age module |
| Benchmark calibration | Miller et al., Nat Biotechnol 2026: calibrate metrics with positive and negative controls. Boiarsky et al. 2023: simple baselines can match complex models | Basis for the calibrated score |
| **To do** | Nature Aging single-cell papers + their peer review files: recurring reviewer concerns about batch correction | Dr. Ding's next step 2 |

## 7. Deliverables and where they are

| Item | Location / status |
|---|---|
| Proposal (Claude Doc) | https://claude.ai/artifact/JXS5VwSDGy92Wn5diWNYN5 (tabs "Full proposal" and "One-page submission"); submitted as LaTeX PDF |
| Presentation | HTML + PDF deck, 14 main slides + appendix A1–A4 (references, plan and risks, methods table, glossary). Built in a Claude session; the user has the files |
| Speaker script + Q&A | Claude Doc: https://claude.ai/artifact/KsGo7NwVQUpNCpMLrLUoFP (script, timing, likely questions, method cheat sheet) |
| Coding plan | `BMDE521/final_project/code_agent_handoff.md` (updated 2026-11-25: age module, scVI-Age + scCobra-Age, benchmark design, checkpoints) |
| Course materials | This Project: lecture transcripts, lecture slides (scCobra and Harmony in Lectures 5–6), homework A3 |

## 8. Next steps

1. **Week 1 (by Nov 28)**: download the h5ad files; metadata audit (donor × age × dataset table); fixed donor splits; install scCobra / scGALA / CellANOVA; read scCobra's training loop.
2. **Literature**: Nature Aging papers with batch-correction reviewer comments (peer review files); list the recurring concerns.
3. **Benchmark + models**: follow `code_agent_handoff.md` sections 6–7 and the checkpoints in section 11.
4. Write the report (Introduction, Results, Methods) by Dec 22.
