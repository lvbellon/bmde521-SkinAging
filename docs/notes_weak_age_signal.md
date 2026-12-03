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

## Linear vs nonlinear age probe (added 2026-12-03, branch `eval/nonlinear-probe`) — PRELIMINARY

Post hoc robustness check, decided after the scCobra-Age v2 results; report it as such. Every age metric so far reads
age out of the embedding with a linear probe (logistic / ridge regression). `scripts/nonlinear_probe.py` repeats the
metrics with gradient-boosted trees (`metrics.hgb_params`: 100 trees, 15 leaves, min 50 cells per leaf, L2 1) on the
same test donors, Gur donor pairs and permutations; only the probe differs. The linear probe reproduces the existing
numbers exactly. Gur Spearman here uses 5-fold donor-grouped CV (not leave-one-donor-out), so it is only compared
between probes. Table: `results/tables/nonlinear_probe.csv`.

First result (scVI only, quick test run; full run of all methods x 3 seeds pending — update this section):

| Probe | Held-out age AUC (wide-age test donors) | Gur cell AUC | Gur donor AUC | Gur Spearman (5-fold) |
|---|---|---|---|---|
| Linear | 0.544 | 0.579 | 0.747 | 0.36 |
| Trees | 0.541 | 0.633 | 0.893 | 0.59 |

What it suggests (to confirm with the full table):

| Point | Meaning | Use in the report |
|---|---|---|
| Age is in the embedding, but not as one linear direction | Ageing probably acts within fibroblast subpopulations (subtype-specific shifts, loss of fibroblast priming), not along a single axis | Possibly changes the headline from "age signal is weak after integration" to "age signal survives integration but is nonlinear" |
| Linear metrics may understate every method | All earlier age numbers (benchmark, scVI-Age, scCobra-Age) are lower bounds of what the embedding holds | Say "linearly readable age signal", or report both probes; pre-empts the reviewer question "is your probe too weak?" |
| Reframes scVI-Age | Its age head is linear. If its gain over lambda = 0 holds only with the linear probe, the age loss mainly aligns age along one direction (useful downstream, smaller claim); if it holds with trees too, the claim is stronger | Decide wording after the full table |
| Gur gains, wide-age test donors do not | Wide-age test fits have few donors per cell type and one fixed test pair: too little data for a flexible probe, very noisy. Gur (one study, 91 donors, all fibroblasts) is the more reliable external age readout | State in methods/limitations; consistent with the underpowered real-age test above |
| Guard against overfitting | Trees can learn donor identity; a gain counts only if the shuffled-age AUC stays ~0.5 and the permutation p stays small (quick test: shuffled Gur AUC 0.44) | Report shuffled controls next to every nonlinear number |

Placement: short robustness paragraph + two-row table (linear vs trees) in the benchmark section.

Second nonlinear probe (decided 2026-12-03): run a weighted kNN probe (`--probes knn`, k = 30, same donor / age-group
weights) **only if the trees gain holds** in the full table (shuffled-age AUC ~0.5, small permutation p). If kNN agrees
with trees, the gain is not specific to one model and two probes suffice for the report. No neural-network probe (it
would repeat the trees result with more tuning).
