# Amendments 16–17 (pre-registered 2026-12-11): two age-aware methods tested on designed confounding in blood

*Draft written 2026-12-11, before any result of Amendment 15 was seen and before any code for 16–17. Status: **pre-registered** (approved by the author 2026-12-11; binding from this commit). Builds on Amendment 15 (`docs/amendment15_preregistration.md`): same cells, same subsamples, same people, same scoring code where it applies.*

## 0. Why these two methods

| Finding so far | Consequence for a new method |
|---|---|
| The age head memorizes people: shuffled ages fit as well as real ones (`docs/notes_age_module_math.md`) | Do not learn an age head from per-person labels. Use age in a way that cannot be lowered by memorizing people |
| Amendment 14: with hundreds of people and no confounding, every method keeps age in blood (AUC 0.86–0.92, within about 0.02) | A method can only win where age and dataset are confounded. Blood (Amendment 15) has the people to show it; skin (7 old women) does not |
| Zhao et al. 2019 (ICML): when label mixes differ between domains, a representation that matches the domains must lose the label | Fix by protecting age while the batch effect is estimated, not by matching datasets regardless of age |

| Amendment | Method | Idea in one line |
|---|---|---|
| 16 (primary) | **scVI-AgeCov** | Age as a protected covariate in scVI's decoder (the ComBat idea from brain imaging), so the batch effect is estimated given age |
| 17 (secondary, gated) | **scCobra-CA** | A dataset adversary on scCobra's latent space that is conditioned on age group (CDAN, conditional adversarial domain adaptation), so mixing datasets does not require deleting age |

**Correction to the earlier plan.** In base scCobra the latent batch discriminator is trained but its loss is not added to the VAE objective (`docs/sccobra_training_loop.md`, section 3). Base scCobra therefore has no latent adversary to condition. scCobra-CA *adds* one. Its fair comparison is scCobra with the same adversary without conditioning, not only base scCobra.

---

## Amendment 16: scVI-AgeCov (primary)

### 16.1 Question

When age and dataset are confounded, does giving scVI the age as a decoder covariate give a better estimate of the age effect on genes than (a) the classical pseudobulk model `~ dataset + sex + age` and (b) scVI without age?

### 16.2 Readout: gene-level age effect, not the embedding probe

scVI-AgeCov puts age in the decoder, so the embedding z is expected to lose age. Its output is a per-gene age effect. The embedding probe of Amendment 15 is **not** used for this method, because the decoder sees every person's age.

### 16.3 Data and subsamples

Identical to Amendment 15 Design A: OneK1K (dataset 1) and AIDA (dataset 2), CD8 T cells, at most 100 cells per person, levels balanced / partial / strong, 5 draws each (seeds 0–4), 316 people per level.

### 16.4 Independent reference (the "truth" for real ages)

| Item | Setting |
|---|---|
| People | OneK1K people **not** in the subsample of that draw (ages 18–39 vs 60+). At "strong", 68 of OneK1K's 108 young are used in the subsample, so at least 40 young and more than 500 old remain |
| Effect | Pseudobulk per person (sum of counts), log CPM; per-gene OLS (ordinary least squares) `~ sex + old`; the coefficient of `old` is the reference effect |
| Genes | The 3,000 HVG used for integration (Amendment 15, per subsample) that are expressed in the reference (CPM ≥ 1 in ≥ 20 % of reference people) |
| Uncertainty | 1,000 bootstraps of reference people (young and old resampled separately) |

### 16.5 Methods compared (same subsample, same genes)

| Method | How the age effect is read |
|---|---|
| **scVI-AgeCov** | scVI (frozen settings as in Amendment 15, seed 0), `batch_key = dataset`, `categorical_covariate_keys = [sex]`, `continuous_covariate_keys = [age]` (years, standardized over the subsample). Effect = mean over cells of log normalized expression decoded with age set to 70 minus decoded with age 30, each cell keeping its own dataset and sex (`get_normalized_expression` on a copy of the data with age changed) |
| scVI-AgeCov, shuffled ages | Same, with ages permuted among people **within dataset × sex**. Negative control |
| scVI (no age) | Same settings with `categorical_covariate_keys = [sex]`, no age. Effect from pseudobulk of its batch-corrected expression (`transform_batch` = OneK1K), OLS `~ sex + old` |
| Classical pseudobulk | Raw counts per person, log CPM, OLS `~ dataset + sex + old`. **The baseline to beat** |
| Naive pseudobulk | Same without `dataset`: `~ sex + old`. Shows the bias that confounding creates |

### 16.6 Score

| Item | Setting |
|---|---|
| Primary | Spearman correlation between the method's per-gene age effect and the reference effect, at **"strong"** |
| Secondary | The same at balanced and partial; sign agreement among the 200 genes with the largest reference effect |
| Comparison | scVI-AgeCov minus classical pseudobulk, at "strong" |
| CI | Per draw: 1,000 bootstraps of reference people (the method's estimate is held fixed). Across draws: the mean of the 5 per-draw differences, with a 95 % interval from 1,000 bootstraps over draws × reference bootstraps |

### 16.7 Secondary design: simulated age with known truth (Design B of Amendment 15)

`src/simulate.py` on the same cells: `assign_sim_age` at balanced / partial / full, `choose_effect_genes` + `inject_effect` with default settings, 3 seeds. Score: Spearman between each method's estimated effect and the injected log fold change, over all genes, plus AUROC (area under the ROC curve) for effect genes vs others. **Expected at "full" (age = dataset): no method can identify age**, including scVI-AgeCov and the classical model. This is reported as the identifiability limit.

### 16.8 Decision rule (fixed now)

| Outcome | Report wording |
|---|---|
| scVI-AgeCov beats the classical model at "strong" (CI excludes 0) **and** its shuffled control has Spearman with a CI that includes 0 | "Protecting age inside scVI estimates the age effect better than pseudobulk regression under confounding." Then one exploratory application to skin (Phase 2 if after Dec 13) |
| scVI-AgeCov equals the classical model (CI includes 0) | "A deep model adds nothing over pseudobulk regression with dataset as a covariate for estimating age effects; the classical model is the recommended analysis" |
| scVI-AgeCov is worse | Reported as such |
| The shuffled control is not near 0 | The method is not age-specific; no claim |

### 16.9 Cost and timebox

15 scVI-AgeCov runs + 15 shuffled + 15 scVI (5 draws × 3 levels), each about the cost of one Amendment 15 scVI run; the pseudobulk models take seconds. Design B: 3 levels × 3 seeds × 3 models. **Deadline: Sun Dec 13, 23:59.** Anything unfinished is reported as not done.

---

## Amendment 17: scCobra-CA (secondary, gated)

### 17.1 Gate (fixed now, before any Amendment 15 result)

Amendment 17 runs **only if**, in Amendment 15, base scCobra or scVI loses age with confounding: comparison 2 (AUC at "strong" minus AUC at "balanced") has a CI below 0 for that method, in either sex. If no method loses age with confounding, there is nothing for scCobra-CA to fix. Amendment 17 is then not run, and this is reported.

### 17.2 Model

| Arm | Change from base scCobra (`src/sccobra_age.py` wrapper, same preprocessing) |
|---|---|
| scCobra (base) | From Amendment 15 (no retraining) |
| **scCobra-adv** | Adds the latent dataset discriminator to the VAE objective through a gradient reversal layer (GRL), λ_adv = 1 |
| **scCobra-CA** | The same, but the discriminator input is the outer product of the latent mean and the one-hot age group (young / old), as in CDAN. Cells of test-fold people (age unknown to the model) stay out of the adversarial loss |
| scCobra-CA, shuffled ages | Age groups permuted among training-fold people within dataset × sex |

### 17.3 Folds, level and size (cost)

Level **"strong"** only, draws 0–4, the Amendment 15 folds, **1 repeat × 10 folds, seed 0** (as for scVI-Age v2 in Amendment 15). Ages of test-fold people are never used.

### 17.4 Score and decision rule

| Item | Setting |
|---|---|
| Score | The Amendment 15 primary score: within-dataset person-level AUC, linear probe (kNN secondary), women and men; iLISI and robust ARI |
| Main comparison | scCobra-CA minus scCobra-adv (the effect of conditioning). Then scCobra-CA minus base scCobra and minus scVI |
| CI | As in Amendment 15: 4,000 person bootstraps over fixed out-of-fold scores, Bonferroni over the 3 comparisons |
| Claim | "Conditioning the adversary on age keeps more age" only if scCobra-CA beats scCobra-adv with a CI that excludes 0 in both sexes (same sign), beats its shuffled control, **and** passes the selection rule (iLISI and ARI within 0.02 of scVI) |

### 17.5 Timebox and drop rule

One attempt. If the wrapper fails, or one fold takes more than 1 h on the available hardware, scCobra-CA is dropped with a note (as CellANOVA in Amendment 15, section 9.1). **Deadline: Sun Dec 13, 23:59.**

---

## 18. What is not allowed (both amendments)

- No change to subsamples, reference, genes, scores or decision rules after this file is committed.
- No tuning on test people or on the reference people; frozen settings only.
- Every result is reported whatever it shows; Amendment 16 in the main Results, Amendment 17 in the main Results only if its gate opens and it finishes, otherwise one sentence.
- Skin (Gur) is not used for either method before Dec 13.

## 19. References

- Zhao, Tachet des Combes, Zhang, Gordon 2019, On learning invariant representations for domain adaptation, ICML (PMLR 97:7523–7532). Verified in the report doc.
- Johnson, Li, Rabinovic 2007, ComBat (empirical Bayes batch adjustment with protected biological covariates), *Biostatistics*. From memory: check before citing.
- Long, Cao, Wang, Jordan 2018, Conditional adversarial domain adaptation (CDAN), NeurIPS. From memory: check before citing.
- scvi-tools `SCVI.setup_anndata(continuous_covariate_keys=...)`: check against the installed version (1.5.2) before coding.

## Result (2026-12-16)
No stratum beyond noise (6/6): TEMPO's validation error at the first two predicted decades was above the null median
from shuffled ages in every tissue × sex stratum. TEMPO did not recover age order from skin decades.
