# What else could make age count in the model? (research, 2026-12-07)

Context: the age loss memorises people (shuffled ages fit as well as real: `notes_age_module_math.md`); v3 cross-fitted
loss running; our 3,000 HVG hold 11 % of Gur-expressed genes and all-gene PCA raises Gur-alone donor AUC 0.81 -> 0.87
(`gur_gene_coverage.csv`).

## Ideas, ranked by expected effect for the Dec 22 report

| # | Idea | Evidence / source | Cost | Do now? |
|---|---|---|---|---|
| 1 | **Gene coverage**: integrate on more genes (e.g. 3,000 HVG + genes variable between people within a dataset, or 8,000 genes) | Our test: all expressed genes raise Gur-alone age signal (+0.06 donor AUC, +0.07 cell AUC). Age effects are diffuse (MrVI), so they add up over many genes | Rebuild combined data + retrain all methods (~half a day) | Sensitivity analysis for scVI / scVI-Age only |
| 2 | **Cross-fitted age loss (v3)**: the head is fitted on half of the people and scored on the other half | Own analysis; same logic as cross-fitting in causal ML. Random ages cannot be predicted across people | Done; runs queued | Running |
| 3 | **Person-level (pooled) age loss**: average z over each person's cells before predicting age (multiple-instance / DeepSets idea) | Single-cell ageing clocks that transfer across cohorts predict at donor or cell-type level with set models: sc-ImmuAging (PointNet, Nature Aging 2025, 1,081 donors), IDEAL-Age (DeepSets + attention, 2025) | Small change inside v3 | Yes: v3b |
| 4 | **Linear + nonlinear head without memorisation**: cross-fitted kernel ridge (linear kernel + RBF kernel) instead of a free MLP | The user's idea, made safe: a nonlinear head is only harmful when it can memorise people; inside cross-fitting it cannot | Small-medium | Yes: v3c, if v3 works |
| 5 | **Dedicated age subspace** (some latent dims reserved for age, the rest covariate-free) | CellDISECT (2025: one VAE per covariate, age-specific latent space), TarDis (Cell Systems 2026: covariate-specific + covariate-neutral latents; notes that age and donor can only be separated with many donors of different ages), biolord, scDisInFact (Nat Commun 2024) | Large (new architecture) | Phase 2 |
| 6 | **Avoid adversarial removal of biology**: no GRL on dataset (we already use lambda_adv = 0) | sysVI (2025): adversarial learning removes biological signal; VampPrior + cycle consistency instead | - | Already followed; cite |
| 7 | **More people** | TarDis: age vs donor separation needs many donors; ageing clocks use 500-1,000+ donors; we have 57 training people, 7 old in Gur | Data from Dr. Ding's lab | Phase 2 (main ask) |

## Answer to "linear + nonlinear layer?"

A hybrid head (wide & deep: a linear term plus a small nonlinear residual) only helps if the limit is the head's
shape. Our limit is that ANY learned head can store one value per person: v1 (MLP) memorised more than v2 (linear).
So a nonlinear part is safe only inside the cross-fitted loss (idea 4), where it must predict people it was not fitted
on. If v3 (linear, cross-fitted) beats v2 on Gur, v3c (linear + RBF kernel, cross-fitted) is the natural next step.

## Sources

- CellDISECT, bioRxiv 2025: https://www.biorxiv.org/content/10.1101/2025.06.03.657578v1.full.pdf
- TarDis, Cell Systems 2026: https://www.cell.com/cell-systems/fulltext/S2405-4712(26)00055-4
- DeepDive (covariate disentanglement, epigenomes), bioRxiv 2025: https://www.biorxiv.org/content/10.1101/2025.09.30.679466v1.full.pdf
- scDisInFact, Nat Commun 2024: https://link.springer.com/10.1038/s41467-024-45227-w
- sysVI, 2025: https://arxiv.org/pdf/2411.06635v4
- sc-ImmuAging (Nature Aging 2025): https://pmc.ncbi.nlm.nih.gov/articles/PMC11741621/
- IDEAL-Age / Ensemble-DeepSets, bioRxiv 2025: https://www.biorxiv.org/content/10.64898/2025.12.25.696528.full.pdf
- scAgeClock, bioRxiv 2025: https://www.biorxiv.org/content/10.1101/2025.08.29.673183.full.pdf

Limits: search snippets only; the pages above were not opened, so titles, venues and numbers need checking before citing; cross-dataset numbers of the clocks not checked.

## Ideas from outside single-cell (2026-12-08)

Sources were read only as search snippets, not opened in full. Zhao et al. 2019 is cited from memory and must be checked before it goes in the report.

| Field | Idea | How it maps to our problem | Cost | Priority |
|---|---|---|---|---|
| Domain-adaptation theory | Zhao et al. 2019, "On learning invariant representations for domain adaptation" (ICML): when label distributions differ across domains, matching the marginal p(z) across domains forces error on the label. Conditional / label-shift methods align p(z given y) instead (CASUAL arXiv 2305.18458; Infer-Align-Iterate arXiv 2107.13469; OT arXiv 2006.08161) | Datasets have different age mixes, so batch-invariant latents can lose age even with a perfect model. Gives the report its "mathematical" framing. Cheap test: reweight cells so every dataset has the same age distribution during training | 0 (framing); ~0.5 day (reweighting) | 1 |
| Neuroimaging harmonisation | ComBat with age as a protected covariate; ComBatLS also keeps age effects on variance; warning that harmonising before the train/test split leaks | Direct precedent (site = dataset). Explains why we can't feed Gur ages into the correction (leakage). Their check (holdout age model on harmonised features) = our Gur probe | 0 (related work) | 1 |
| Knowledge distillation | Relational KD (Park et al. 2019, arXiv 1904.05068): the student keeps the teacher's pairwise distances | Teacher = each dataset's own PCA; student = integrated latent. Loss = match person-level distance matrices within each dataset. **No age labels**, so nothing to memorise, and it keeps what each dataset already knows (Gur alone 0.81) | ~1 day + 1 night | 1 |
| Regression augmentation | C-Mixup (Yao et al. NeurIPS 2022, arXiv 2210.05775): mix pairs chosen by label similarity | Mix latents of different people with similar ages in the age loss, so the head can't use person identity (attacks the memorisation we found) | ~0.5 day | 2 |
| Vision (face / brain age) | Rank-N-Contrast (NeurIPS 2023, arXiv 2210.01189); later used for brain age from MRI (arXiv 2511.22102) | Literature support for our within-dataset ranking loss; apply at person level, cross-fitted | ~1 day | 2 |
| LLM gene embeddings | GenePT (Chen and Zou; precomputed embeddings on Zenodo); "GenePT Revisited" (ICLR 2026): newer text encoders do better | GenePT-w cell embedding = expression-weighted mean of gene text embeddings. Batch-agnostic baseline on Gur; gives the report an LLM angle | ~2-3 h | 2 |
| Pathology (weak labels) | Attention-based MIL (Ilse et al. 2018); CLAM (Lu et al. 2021). A 2025 sebocyte study found attention MIL less stable than a simple baseline | Person = bag of cells with one age label. Train on Skin Explorer, test on Gur. Attention says which cells carry age (composition idea) | ~1 day | 3 |
| Genomics (RUV) | RUV-III / scMerge: negative-control genes + pseudo-replicates; RUV-III-NB. A 2025 study warns RUV can strip biology | Removes only variation seen in stable genes. R-only; risky | 1-2 days | skip |
