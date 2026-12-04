# Why the real-age signal is weak: our checks and what other papers report

Written 2026-12-01 (branch `benchmark/belote-check`). For the report's methods and limitations.

## Our checks

| Check | Result | Script / table |
|---|---|---|
| Missing ages? | No: all 40 donors of the 4 wide-age datasets have an exact age in years. 27 are used (10 young, 17 old); 11 are 40-59 years, 2 pediatric. The 50 donors without age (of 152) are in 7 other datasets with no age at all in the source metadata. | `donor_splits.csv` |
| Belote below 0.5 | No donor variable tied to age (site, condition, technology, sex); value inside the exact permutation null (3 young donors). | `scripts/check_belote.py`, `belote_*.csv` |
| Young / old, exact permutation | Pooled p (all 4 datasets): reference 0.10, scVI 0.14, CellANOVA 0.15. Boldo (2 + 2 donors) cannot reach p < 1/6. | `scripts/run_age_permutation.py`, `benchmark_age_permutation.csv`, `benchmark_age_sensitivity.csv` |
| Continuous age (all 38 adult donors), 1,000 permutations | Pooled p (all 4): scVI 0.06, CellANOVA 0.08, reference 0.08, scCobra 0.12, PCA 0.51, Harmony 0.48. Slightly more power, same conclusion. | `scripts/run_age_regression.py`, `benchmark_age_regression*.csv` |

Conclusion: with 2-3 young donors per dataset the real-age test is underpowered, even with no integration (reference).
It is a secondary measure; the simulation (notebook 04) is the main age measure. Removing datasets because their
signal is weak would be selection by outcome; shown only as a labelled post hoc sensitivity check.

## What other papers report (same problem)

| Point | Paper | Use in the report |
|---|---|---|
| Human skin-ageing scRNA-seq studies use 3-5 donors per age group (e.g. 2 young + 3 old male donors; 3 young + 4 old female donors), so donor, sex and site are confounded with age | Solé-Boldo et al. 2020, Commun Biol (= our Boldo dataset); Ahlers et al. 2022, Front Genet | Our datasets have the same size; the problem is general, not ours |
| The donor (biological replicate) is the unit of evidence; methods that ignore between-donor variation give false discoveries; pseudobulk methods do best | Squair et al. 2021, Nat Commun | Supports donor-level AUC, donor-level permutation, and pseudobulk gene scores |
| Power depends on the number of individuals, not only cells | Schmid et al. 2021 (scPower), Nat Commun | Explains why 71k cells still give little power |
| Leave-one-out (and pooled CV) gives AUC / correlation biased below chance when there is little signal; AUC < 0.3 seen on random data | Parker et al. 2007, BMC Bioinformatics (stratification bias); Geroldinger et al. 2023, Diagn Progn Res; Airola et al. 2010 and Montoya Perez et al. 2018 (leave-pair-out) | Explains Belote < 0.5 and the intercept bias we fixed in the continuous-age test; we use leave-pair-out + permutation nulls |
| Integration can remove biological variation; inter-individual variation, time points can be treated as batch | Luecken et al. 2022, Nat Methods (scIB) | Motivates the age module |
| Ageing clocks that work use hundreds of donors (e.g. 508 donors for blood) | Zakar-Polyák et al. 2024, Commun Biol | Real-age prediction needs far more donors than skin datasets have |

Sources: PMC7181753 (Solé-Boldo preprint/HCA), PMC8776708 (Ahlers), PMC8479118 (Squair), PMC8595682 (scPower),
PMC2211509 (Parker 2007), PMC10152625 (LOO bias 2023), arXiv 1801.09386 (leave-pair-out),
doi 10.1038/s41592-021-01336-8 (scIB), doaj e177bd73166246529722a912546cbae5 (Zakar-Polyák).

## Linear vs nonlinear age probes (2026-12-03, branch `eval/nonlinear-probe`)

Post hoc robustness check, decided after the scCobra-Age v2 results; report it as such. Every earlier age metric reads
age out of the embedding with a linear probe (logistic / ridge regression). `scripts/nonlinear_probe.py` repeats the
metrics with two nonlinear probes on the same test donors, Gur donor pairs and permutations (only the probe differs):
gradient-boosted trees (`metrics.hgb_params`) and a weighted kNN (`metrics.WeightedKNN`, k = 30, same donor / age-group
weights). The kNN was run because the trees gain held (rule fixed beforehand). The linear probe reproduces the existing
numbers exactly. Gur Spearman uses 5-fold donor-grouped CV (not leave-one-donor-out), so compare it only between probes;
30 permutations, so the smallest possible p is 0.032. Table: `results/tables/nonlinear_probe.csv` (one row per
embedding x probe; seeds averaged below).

| Embedding (mean of 3 seeds where available) | Gur donor AUC: linear / trees / kNN | Gur Spearman: linear / trees / kNN | Held-out wide-age AUC: linear / trees / kNN |
|---|---|---|---|
| Gur alone, PCA 50 (positive control) | 0.89 / 0.89 / 0.94 | 0.49 / 0.57 / 0.67 | – |
| Unintegrated PCA | 0.57 / 0.67 / 0.77 | 0.27 / 0.44 / 0.49 | 0.46 / 0.50 / 0.50 |
| scVI | 0.75 / 0.89 / **0.97** | 0.36 / 0.59 / **0.65** | 0.54 / 0.54 / 0.57 |
| scVI-Age lambda 0 | 0.82 / 0.90 / 0.96 | 0.41 / 0.55 / 0.61 | 0.54 / 0.54 / 0.57 |
| scVI-Age v2 lambda 10 | 0.85 / 0.89 / 0.96 | 0.42 / 0.55 / 0.62 | 0.58 / 0.58 / 0.60 |
| scVI-Age v2 lambda 10, shuffled ages | 0.75 / 0.85 / 0.94 | 0.37 / 0.54 / 0.58 | 0.61 / 0.57 / 0.61 |
| scCobra | 0.73 / 0.80 / 0.93 | 0.29 / 0.55 / 0.61 | 0.49 / 0.53 / 0.53 |
| scCobra-Age lambda 0 | 0.75 / 0.84 / 0.93 | 0.33 / 0.57 / 0.61 | 0.47 / 0.49 / 0.53 |
| scCobra-Age v2 lambda 10 (d0) | 0.76 / 0.81 / 0.92 | 0.31 / 0.51 / 0.54 | 0.48 / 0.51 / 0.52 |

Shuffled-label controls (Gur cell AUC with permuted donor ages): 0.45-0.50 for every embedding and probe. Gur Spearman
p = 0.032 (the minimum) for every embedding under both nonlinear probes. Seed SD of Gur donor AUC: 0.01-0.05.

Conclusions:

| Point | Evidence | Use in the report |
|---|---|---|
| 1. Integration preserves age, but not linearly | With nonlinear probes, scVI keeps as much Gur age signal as the Gur study analysed alone (donor AUC 0.97 vs 0.94; Spearman 0.65 vs 0.67); two different nonlinear probes agree; shuffled controls stay ~0.5 | Possible headline: "age signal survives integration but is not linearly readable"; linear metrics understate every method. Say "linearly readable age signal" for all earlier numbers |
| 2. scVI-Age makes age linearly readable; it does not add age information | Linear: scVI-Age 0.85 > lambda 0 0.82 > scVI 0.75. Trees / kNN: all 0.89-0.97, scVI best on Spearman | Smaller, honest claim for scVI-Age: the age loss aligns age along a linear direction (useful for linear downstream analyses), but the information was already there |
| 3. Held-out wide-age metric cannot separate real age from noise | scVI-Age trained on shuffled ages scores as high (0.61) as real ages (0.58-0.60) under all probes | Report as underpowered (2-3 donors per group; see above); Gur is the reliable external age readout |
| 4. Ageing is likely local / subpopulation-specific | kNN (purely local) is the strongest probe | Biological interpretation: ageing shifts cells within fibroblast subpopulations rather than along one axis; consistent with subtype-specific skin-fibroblast ageing |
| 5. Caveat: within-study confounders | Inside Gur, any donor variable tied to age (sex, body site, processing date) would also be picked up by a flexible probe; the probes cannot tell age from such variables | State as a limitation; check Gur metadata for age-linked covariates if time allows |

Placement: robustness paragraph + this table (or a 3-probe bar chart of Gur donor AUC) in the benchmark section; point 2
in the scVI-Age section. Probes were not used to tune anything. No further probes (a neural-network probe would repeat
the trees result).
