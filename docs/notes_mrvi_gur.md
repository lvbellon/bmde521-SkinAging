# MrVI on Gur fibroblasts: calibrated per-cell age effects (notes for the report)

Written 2026-12-05 (branches `mrvi/gur-age`, `mrvi/gur-age-genes`). Scripts: `scripts/run_mrvi_gur.py` (model, per-cell
age effect), `scripts/mrvi_gur_genes.py` (genes, pathways). MrVI (multi-resolution variational inference, Boyeau et
al., scvi-tools) learns, for every cell, its counterfactual state in every person, without seeing age; age enters
only afterwards, so a shuffled-age null needs no retraining.

## Design

| Item | Choice | Why |
|---|---|---|
| Cells, genes | Gur 2022 healthy fibroblasts; 2,500 HVG chosen in Gur; raw counts | one study, no batch correction needed |
| Sample | person (53), not sample (91) | see notes_weak_age_signal.md, correction 2026-12-05 |
| Main design | `balanced`: one sample per person (the largest), <= 150 cells per person (7,116 cells) | samples per person rise with age (Spearman 0.49; old median 3, young 1); cells (0.35) and median UMI (0.30) too |
| Covariates | age + sex + log cell count + log median UMI (person level) | sex fully confounded with old age (7 old, all women); depth and cell count rise with age |
| Null | person ages permuted within sex; 100 permutations (per-cell effect, genes), 2,000 (distances) | keeps sex structure; age is the only thing that changes |
| Seeds | 3 model seeds | |

## Results

| Test | Result (3 seeds) | Robust? |
|---|---|---|
| Per-cell age effect size (all cells), vs shuffled ages | z 3.5 / 2.9 / 3.0, p 0.01 / 0.02 / 0.01 (min 0.0099) | Yes: every seed; A1, A3, B2, B4, T1 in every seed; C and E subtypes 2 of 3 seeds |
| Same, cell-count covariate only | z 3.4 / 3.3 / 3.4 | depth does not explain it |
| Same, all 15,393 cells (no balancing) | z 3.3 / 2.2 / 3.8 | the multi-sample confound did not create it |
| Person-person distance vs age difference | rho 0.15 / 0.00 / 0.01; p 0.02 / 0.48 / 0.39 | No (seed 0 only) |
| MrVI's own per-cell test | almost no single cell significant | the effect is diffuse (many cells, small shifts) |
| Gene age effects (all cells) vs Gur pseudobulk age t (person level, age + sex; 449 shared genes) | Spearman 0.43 / 0.42 / 0.40; shuffled ages 0.00-0.05 (SD 0.14); p 0.01 each seed | Yes: MrVI's local age direction matches the classic donor-level analysis |
| Single genes | 41 genes (all cells) p < 0.05 in every seed (37 up); none survives BH over 2,500 genes (q_norm) | gene-level power is low; report as ranked, not as a significant list |

Top genes, consistent across subtypes (sign agrees in all seeds; p < 0.05 in every seed for all cells):
up with age: DCD, MYO1D, ATF5, IGFBP2, CLU, SPATA7, HTATIP2, ADM, SMOC2, SERPINE1, PTGIS, CTSZ, IRF1 (CXCL9 top in
subtypes); down with age: PROCR, CYTH3, PRPS2, MEDAG, RSPO1, VEGFD, PTGIR; in A3 also COL1A2, COL3A1, COL5A2 (collagen
loss) and IGF1 / PDK4 in several subtypes. CLU, CXCL9, COL3A1 and COL5A2 were also top Gur pseudobulk age genes.

Preranked GSEA on the calibrated gene z (NES; FDR in brackets):

| Gene set | all cells | A1 | A3 | B2 | B4 | T1 |
|---|---|---|---|---|---|---|
| GTEx Skin ageing (20-29 vs 60-69 Up) | 1.64 (0.11) | 1.70 (0.08) | 1.51 (0.20) | **1.90 (0.01)** | **1.78 (0.04)** | **1.90 (0.01)** |
| KEGG cellular senescence | 1.74 (0.14) | **1.85 (0.03)** | 1.75 (0.08) | 1.42 (0.24) | 1.44 (0.22) | 1.68 (0.10) |
| Hallmark TNF-alpha / NF-kB | 1.59 (0.11) | **1.83 (0.03)** | 1.60 (0.17) | 0.97 | 1.57 (0.15) | 1.56 (0.09) |
| Hallmark inflammatory response | 1.73 (0.08) | 1.53 (0.12) | 1.48 (0.22) | 1.55 (0.23) | 1.80 (0.05) | 1.58 (0.08) |
| Hallmark interferon-gamma response | 1.55 (0.12) | 1.59 (0.16) | 1.55 (0.17) | 1.48 (0.21) | 1.43 (0.20) | 1.64 (0.11) |
| Hallmark angiogenesis | **-2.00 (0.006)** | -1.72 (0.09) | **-2.09 (0.002)** | -1.62 (0.13) | -1.77 (0.07) | **-1.92 (0.02)** |
| SenMayo | 1.18 | 1.34 | 1.15 | 1.22 | 1.26 | 1.33 |

Overlap (top 100 up genes vs GTEx Skin 60-69 Up, 19 in universe): 3-4 genes vs 0.76 expected in A1, B2, B4, T1
(p 0.006-0.04); SenMayo in B2 (4 vs 1.0, p 0.02).

## Reading for the report

1. With people (not samples) as units, sex, cell count, depth and multiple samples per person controlled, and a
   shuffled-age null, Gur fibroblasts show a reproducible age effect: small per cell, spread over many cells and
   subtypes (strongest A1, A3, B2, B4, T1). This fits "ageing is local / subpopulation-specific" (kNN probe).
2. Its gene direction agrees with the donor-level pseudobulk analysis (rho ~0.4 vs ~0 for shuffled ages) and is
   enriched for skin-ageing (GTEx) genes and an inflammaging / senescence programme (TNF-alpha / NF-kB, inflammatory,
   interferon, KEGG senescence) with reduced angiogenesis and, in A3, collagen genes down: consistent with known
   skin-fibroblast ageing.
3. This is the "virtual ageing" readout UNAGI did not give: MrVI's counterfactual cell states carry age signal that
   random ages do not reproduce.

Limits: 7 old people (all women); 100 permutations (p >= 0.0099); GSEA FDR uses gene-set permutation on gene z
(genes are correlated), so treat FDR as descriptive; no single gene is significant after correction; unmeasured
age-linked variables (processing date, body site) cannot be excluded; one study.

## Held-out counterfactual-ageing twin (2026-12-06, `scripts/mrvi_gur_twin.py`, branch `mrvi/gur-twin`)

Question: does the age direction learned on some people predict how UNSEEN people's fibroblasts deviate with their
age? 5 folds of people (stratified by age group and sex; balanced design); MrVI retrained on the training people of
each fold; age slope per gene and subtype from MrVI's counterfactuals (twin) or from a plain pseudobulk regression on
the same covariates (baseline). Prediction for a held-out person = slope x their standardised age; compared with their
observed pseudobulk deviation from the training mean (1,000 most expressed genes, Spearman over genes, weighted by
|age difference|). Null: 50 within-sex shuffles of the training ages per fold (minimum p 0.02). Tables:
`mrvi_gur_twin.csv`, `mrvi_gur_twin_people.csv`.

| Seed (folds differ per seed) | MrVI twin: score, z, p | Pseudobulk baseline: score, z, p |
|---|---|---|
| 0 | 0.012, 2.1, 0.06 | 0.015, 2.6, 0.02 |
| 1 | 0.008, 1.8, 0.04 | 0.014, 2.5, 0.02 |
| 2 | 0.011, 3.3, 0.02 | 0.014, 3.6, 0.02 |

| Held-out group | MrVI twin mean score | Pseudobulk mean score |
|---|---|---|
| young + middle (46 people) | -0.004 | 0.000 |
| old (7 people) | 0.035 | 0.036 |

Reading:
1. The age direction transfers to unseen people above shuffled ages (z 1.8-3.3 MrVI, 2.5-3.6 pseudobulk), so the
   twin is not memorising the training people.
2. But the effect is tiny (Spearman ~0.01 over genes): one person's age explains very little of how their fibroblasts
   differ from others. The signal comes almost entirely from the 7 old women; nothing is predicted for young vs middle.
3. MrVI's counterfactuals do NOT beat a plain pseudobulk regression for this task (slightly lower in every seed;
   per-person scores of the two agree only r 0.29). MrVI's added value is the per-cell / per-subtype resolution
   (sections above), not better prediction for new people.
4. For the report: "a held-out virtual-ageing test is feasible and calibrated; with 53 people (7 old) the transferable
   age signal is real but small, and a simple pseudobulk model does as well". This is a methods result: it sets the
   bar any digital-twin model (MrVI, biolord, UNAGI) must clear with more old donors.

## biolord counterfactual-ageing twin (option B, 2026-12-06, `scripts/biolord_gur_twin.py`, branch `biolord/gur-twin`)

biolord (Piran et al. 2024) is given age, sex, subtype, log cells and log UMI as known attributes and decodes any
combination, so each cell can be re-aged directly. Unlike MrVI it sees age while training, so every shuffled-age null
is a full retrain (within-sex shuffles), and the age network could memorise the 53 people instead of learning age.
Same balanced design as MrVI (one sample per person, <= 150 cells); log-normalised, normal likelihood, 200 epochs.

**Full stage** (all 53 people; every cell decoded at age 30 and at 70; mean difference over all cells compared with the
Gur person-level pseudobulk age t over 449 shared genes; 10 shuffled-age retrains per seed; `biolord_gur_full.csv`):

| Seed | Real: Spearman vs pseudobulk / vs MrVI z | Shuffles: mean (max) vs pseudobulk | Real above all shuffles |
|---|---|---|---|
| 0 | 0.39 / 0.40 | 0.10 (0.29) | yes (p = 1/11) |
| 1 | 0.38 / 0.44 | -0.06 (0.09) | yes (p = 1/11) |
| 2 | 0.40 / 0.45 | 0.07 (0.22) | yes (p = 1/11) |

Reading: biolord's counterfactual age direction matches the pseudobulk (and MrVI's, rho 0.40-0.45) about as well as
MrVI does (0.40-0.43), and random ages do not reproduce it, so it does not simply memorise people at this level. The
effect size (mean |decoded difference|) is no larger than for shuffled ages (0.034-0.041 vs 0.026-0.046): shuffled
models also produce "age" effects, just in random directions, so the null must be judged on direction, not on size.
Minimum p is 0.09 with 10 shuffles per seed; the three seeds together are consistent.

**Held-out stage** (same folds, score and weighting as the MrVI twin; 10 shuffled-age retrains per fold, so minimum
p = 1/11 = 0.09; `biolord_gur_twin.csv`, `biolord_gur_twin_people.csv`; 165 models per seed, ~19 h for 3 seeds in parallel):

| Seed | biolord: score, z, p | MrVI: score, z, p | Pseudobulk: score, z, p |
|---|---|---|---|
| 0 | 0.015, 2.9, 0.09 | 0.012, 2.1, 0.06 | 0.015, 2.6, 0.02 |
| 1 | 0.008, 2.0, 0.09 | 0.008, 1.8, 0.04 | 0.014, 2.5, 0.02 |
| 2 | 0.007, 1.7, 0.09 | 0.011, 3.3, 0.02 | 0.014, 3.6, 0.02 |

| Held-out group (mean over 3 seeds) | biolord | MrVI | Pseudobulk |
|---|---|---|---|
| young + middle (46 people) | 0.005 | -0.004 | 0.000 |
| old (7 people) | 0.018 | 0.035 | 0.036 |

Per-person scores agree: biolord vs MrVI r 0.50, biolord vs pseudobulk 0.12, MrVI vs pseudobulk 0.29.

Reading:
1. biolord's real-age score is above all 10 shuffles in every seed (z 1.7-2.9), so seeing age during training does not
   turn into memorising the training people: the direction transfers to unseen people.
2. It is no better than MrVI (higher in seed 0, lower in seeds 1 and 2) and is below the plain pseudobulk
   regression in every seed. For the old people it predicts about half as much as MrVI or pseudobulk.
3. Conclusion for the report: two different generative twins (MrVI: age not seen in training; biolord: age as an
   attribute) give the same calibrated, small, transferable age direction, and neither beats pseudobulk at n = 53
   (7 old). The bottleneck is the cohort, not the model.

## Why the twin scores are small (2026-12-07, `scripts/twin_diagnostics.py`, branch `eval/twin-diagnostics`)

Three checks, no retraining (pseudobulk refits + decoding of the saved biolord models).

**1. Age explains very little between people** (`twin_diag_variance.csv`; OLS per gene of person pseudobulk on
age + sex + log cells + log UMI, 1,000 genes, subtypes with >= 15 people). All four terms together: median R2
0.13-0.19. Age alone: partial R2 mean 0.021-0.055 per subtype vs 0.018-0.048 with within-sex shuffled ages (20 shuffles);
90th percentile 0.056-0.144 vs 0.049-0.129. So 80+ % of between-person variation is person-specific or noise, and
the age part is only slightly above chance per gene. This is the ceiling for every twin.

**2. The score was diluted by sex, cell number and depth** (`twin_diag_scores.csv`, `twin_diag_null.csv`; pseudobulk
twin, same folds). Removing the training-fit effects of sex, log cells and log UMI from the observed deviation:

| Pseudobulk twin | Score (3 seeds) | z vs 50 shuffles | young + middle | old |
|---|---|---|---|---|
| raw observed (as in the twin) | 0.014-0.015 | 2.6-3.0 | 0.000 | 0.036 |
| adjusted observed | 0.044-0.050 | 5.3-6.8 | 0.024 | 0.058 |
| in-sample slopes, raw (test person in the fit; not valid, shows slope noise) | 0.15-0.16 | - | 0.072 | 0.282 |

The adjusted score is 3x higher and shuffles stay at ~0, so age signal is real for young vs middle too, once
non-age differences are removed. Including the test person in the fit raises the score 10x: the slopes from ~42
people are mostly noise, so held-out transfer is limited by cohort size.

**3. biolord's age curve is not linear** (`twin_diag_biolord*.csv`). The decoded change from age_std 0 to 1 and from
1 to 2 are uncorrelated (median r -0.01 to 0.15 per seed; most subtypes ~0), with similar size (ratio 1.1-1.2). The old
people sit 1.5-2.5 SD above the mean, so the twin's linear readout (dz x slope 0->1) points the wrong way for them.
Decoding each person at their own age instead:

| biolord readout | Score raw (3 seeds) | z vs 10 shuffles | old (raw) | Score adjusted | z adjusted |
|---|---|---|---|---|---|
| linear (as in the twin) | 0.007-0.015 | 1.7-2.9 | 0.018 | 0.010-0.016 | - |
| nonlinear (decode at own age) | 0.016-0.020 | 2.0-3.6 | 0.043 | 0.017-0.023 | 3.6-3.8 |

All nonlinear runs are above every shuffled model (p = 1/11 each seed).

Reading for the report:
- The twins' low scores are mostly the cohort: age is a small part of between-person variation (partial R2 ~2-5 %),
  and slopes from ~42 people are noisy. The metric also mixed in sex / cells / depth; the adjusted score is the fairer one.
- biolord was handicapped by the linear readout; decoded at each person's age it beats MrVI (0.008-0.012) and matches
  pseudobulk for the old people (0.043 vs 0.036 raw). It still does not beat pseudobulk overall (adjusted 0.017-0.023
  vs 0.044-0.050); young vs middle is where it fails (~0).
- Not done: MrVI scored against adjusted observed deviations (needs its DE re-run in skin-main).
