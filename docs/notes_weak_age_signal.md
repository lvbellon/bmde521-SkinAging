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
