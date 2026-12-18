# Amendment 15 (pre-registered 2026-12-10): which method keeps age when age and batch are confounded? (blood)

*Written before any result. Status: pre-registered, primary analysis of the designed-confounding test. Follows Amendment 14 (`scripts/blood_age.py`), which showed that age is kept by every method when age is **not** confounded with batch.*

## 1. Question

When the share of old people differs between datasets (age partly confounded with batch), does integration remove the age signal, and does any method keep more of it than scVI **without losing batch mixing or cell-type structure**? This is Dr. Ding's criterion (Nov 25), tested with enough people.

## 2. Data

| Item | Setting |
|---|---|
| Cells | `~/bmde521_data/blood/blood_cd8.h5ad` (Amendment 14): CD8 T cells, <= 100 per person, raw counts |
| Batches | Real datasets: OneK1K, AIDA, Lupus_controls (`dataset` column) |
| People | young 18-39, old 60+; middle 40-59 left out of the confounded sets |
| Step 0 (before any embedding) | Table of people per dataset x sex x age group. It decides which datasets and which level sizes are possible (section 3). The table and the chosen sizes are committed **before** any method is run |

## 3. Design A (primary): real age, designed confounding

Two datasets are used: the pair with the most young **and** old people after step 0 (expected: OneK1K and AIDA). Each level is a subsample of people with **the same total number of people and the same number of old and young people overall**; only how they are split between the two datasets changes.

| Level | Old share in dataset 1 / dataset 2 |
|---|---|
| balanced | 50 % / 50 % |
| partial | 75 % / 25 % |
| strong | 90 % / 10 % |

| Rule | Setting |
|---|---|
| Size | n per dataset and the minimum group size per dataset are fixed after step 0 (target: >= 10 people in the smallest age group per dataset at "strong") |
| Sex | Women and men kept in the same proportion at every level; scored separately as in Amendment 14 |
| Draws | 5 random subsamples per level (seeds 0-4), same subsamples for every method |
| Full confounding (100 % / 0 %) | **Not** in Design A: with age = dataset, a within-dataset age test is impossible. It is covered by Design B |

**Score (primary):** within-dataset person-level AUC (old vs young). Probe and CV as in Amendment 14 (linear probe primary, kNN secondary; 10-fold person CV x 5 repeats; each person and age group weighted equally). AUC is computed **inside each dataset** and averaged over the two datasets (weights = number of people), so a leftover dataset effect cannot help the score.

## 4. Design B (secondary): simulated age, known ground truth

`src/simulate.py` on the same blood cells and real datasets as batches.

| Item | Setting |
|---|---|
| Labels | `assign_sim_age` (synthetic old/young, unrelated to real age) at balanced / partial / full |
| Effect | `choose_effect_genes` + `inject_effect`: default gene number and LFC of `simulate.py`, in all CD8 cells |
| Seeds | 3 |
| Score | Recovery of the true effect from each method: pseudobulk per person on the method's corrected expression where it exists (scVI, scVI-Age, CellANOVA), otherwise per-person embedding probe AUC for the simulated label (within dataset, as in Design A; at "full", across datasets, reported as descriptive only) |

## 5. Methods (identical settings to skin unless stated)

| Method | Note |
|---|---|
| No integration (PCA, 10 PCs) | src/baselines.pca |
| Harmony | on those 10 PCs, seeds 0-2 |
| scVI | src/gpu_baselines.run_scvi, seeds 0-2 |
| scVI-Age v2 | frozen v2 settings (lambda 10); age labels from **training folds only** |
| scVI-Age v2, shuffled ages | negative control, same settings |
| scCobra | default settings; one attempt, dropped with a note if it fails or takes > 6 h for one level |
| CellANOVA | young people of each dataset as the control pool; one attempt, same drop rule |
| Reference | each dataset alone, PCA 50 (no integration needed) |

## 6. Trade-off metrics (every method, every level)

| Metric | Setting |
|---|---|
| Batch mixing | iLISI (scib-metrics), as in Table 2 |
| Cell-type structure | robust KMeans ARI against Census `cell_type` (CD8 subtypes), as in Table 2 |
| Selection rule | existing rule: iLISI and robust ARI within 0.02 of scVI (`scripts/scorecard.py`) |

## 7. Comparisons and decision rule (fixed now)

| # | Comparison | CI |
|---|---|---|
| 1 (primary) | Each method minus scVI, AUC at "strong", women and men | 4,000 person bootstraps over **fixed** out-of-fold scores (no retraining inside the bootstrap), paired over people, seeds and draws resampled |
| 2 | Age loss with confounding: AUC(strong) minus AUC(balanced), per method | same |
| 3 | scVI-Age v2 minus its shuffled-age control at "strong" | same |

| Outcome | Report wording |
|---|---|
| A method beats scVI in comparison 1 (CI excludes 0, both sexes same sign) **and** passes the selection rule | "Under designed confounding, method X keeps age better than scVI." Then one confirmation run on Gur women with the frozen Gur test, reported whatever it shows |
| Comparison 2 < 0 for all methods, and no method beats scVI | "Integration removes age as confounding grows, and no current method prevents it" |
| Comparison 2 includes 0 for all methods | "In blood CD8 cells, age survives integration even at 90/10 confounding; the skin limit is the number of people, not the methods" |
| A method beats scVI but fails the selection rule | Reported as a trade-off, not as a better method |

Multiple methods: comparison 1 is reported for every method; a "better" claim needs the CI to exclude 0 after Bonferroni over the methods tested (95 % → 1 − 0.05/k).

## 8. What is not allowed

- No change to levels, sizes, probe, metrics or decision rule after step 0 is committed.
- No hyperparameter tuning on blood test people; frozen settings only.
- Results reported in the report whatever they show (main Results if pre-registered as here; supplement for any extra exploratory run, labelled exploratory).
- Analyses close on **Sun Dec 13**. Anything unfinished is reported as not done.

## 9. Step 0 decisions (2026-12-10, approved by the user before any subsample or embedding)

People table: `results/tables/blood_conf_people.csv`. Pair: **dataset 1 = OneK1K** (holds the old majority at partial/strong), **dataset 2 = AIDA**. Lupus_controls not used (13 old women, 0 old men).

| Level | OneK1K old / young | AIDA old / young | per sex: women (OneK1K old/young, AIDA old/young); men (same) |
|---|---|---|---|
| balanced | 50 / 108 | 50 / 108 | W 30/60, 30/60; M 20/48, 20/48 |
| partial | 75 / 83 | 25 / 133 | W 45/45, 15/75; M 30/38, 10/58 |
| strong | 90 / 68 | 10 / 148 | W 54/36, 6/84; M 36/32, 4/64 |

Every level: 316 people (158 per dataset; 180 women, 136 men), 100 old and 216 young. The cap is AIDA's 32 old women and 27 old men (half of all old people sit in AIDA at "balanced").

Deviations from sections 3 and 5, approved:
1. **Size target**: ">= 10 in the smallest age group per dataset at strong" is met only with sexes pooled (AIDA old = 10); per sex it is 6 women and 4 men. Kept as is.
2. **scVI-Age v2 and its shuffled control**: retrained per CV fold (ages from training folds only) on **1 CV repeat x 10 folds, seed 0** (not 5 repeats x 3 seeds), for cost. The other methods keep 5 repeats; repeat 0 uses the same folds.
3. **CellANOVA**: control pool = **young people of the training folds only**, retrained per fold (1 repeat x 10 folds), so no test person's age is used. Implementation: CellANOVA's `integrate_key` = person (its intended sample-level use), control pool = training-fold young people of both datasets. Same drop rule (one attempt; dropped if it fails or takes > 6 h for one level).

### 9.1 Drop decision (Dec 10, before any scoring)

**CellANOVA dropped**, under the drop rule above (one attempt). On subsample `partial_s3`, fold 3, CellANOVA's own `calc_TE` step stopped with a numerical error from scipy `svds`: "ARPACK error 3: No shifts could be applied". Before the failure, 63 of 150 fold runs had finished: all of balanced, 3 of 5 partial subsamples, and 1 fold of strong. It was not rerun or patched. Its partial embeddings stay on disk but are not scored. No result of any method had been looked at when this was decided. Approved by the author.

## Result (2026-12-16)
No stratum beyond noise (6/6): TEMPO's validation error at the first two predicted decades was above the null median
from shuffled ages in every tissue × sex stratum. TEMPO did not recover age order from skin decades.
