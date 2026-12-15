# Phase 2, TC: a transferred age clock as a method — design and pre-registration

Written 2026-12-15, **before any development run**. Branch `p2/transfer-clock`.

**Status:** Phase 2 only. **Nothing from this file enters the Dec 22 report.** The method is being built after its
result on Gur was seen (AUC 0.82, Phase 2 A), so Gur is the motivating example here, never a test.

## The method ("transfer clock")

Given a large bulk cohort with ages (source) and a small single-cell cohort (target):

1. **Source model:** elastic net predicting age from log CPM of the source bulk.
   - Genes: those detected in ≥ x % of the target cell type's cells (the target's expression is used, never its ages).
   - Each gene is standardised within the source.
2. **Transfer:** sum each target person's cells of one cell type (pseudobulk), take log CPM, and standardise each gene **within the target cohort**. Then apply the source model. The output is a score per person. Only ranks are interpreted, not years.
3. **Calibrated person-level test** (as in the project):
   - AUC of young vs old **within sex**;
   - one-sided permutation p, with ages permuted within sex;
   - person-bootstrap CI;
   - Spearman over all people;
   - the same after regressing out technical covariates (log median UMI per cell, log cells per person, samples per person when available).

Nothing is fitted on the target's ages.

## Data split (fixed now)

| Role | Data | Rule |
|---|---|---|
| Source | GTEx v8 whole blood (757 samples), ages = decade midpoints | |
| **Development** | OneK1K CD8 T cells (980 people) | all design choices are made here |
| **Confirmation** | AIDA (590 people) and lupus controls (99) | **not opened until the design is frozen** in `docs/p2_transfer_clock_frozen.md` |
| Motivating example | Gur skin fibroblasts, GTEx skin source | already seen; reported as such, never as evidence |

## Development grid (OneK1K only)

| Choice | Options | Default |
|---|---|---|
| Gene filter | detected in ≥ 5 %, 10 % or 20 % of target cells | 10 % |
| Target standardisation | within-cohort z-score (default); none (ablation); per-gene quantile matching to the source | z |
| Model | elastic net (l1 ratio 0.5); ridge | elastic net |

**Selection metric:** mean of the women and men AUC (old ≥ 60 vs young < 40) on the full OneK1K cohort. Ties
(within 0.01) go to the default. The selected configuration is frozen before confirmation.

## Alternatives (compared in confirmation)

| Code | Alternative | What it represents |
|---|---|---|
| A1 | **Probe trained on the small cohort**: logistic regression on the target pseudobulk (50 PCs, standardised), leave-pair-out, people weighted equally | today's practice (our frozen endpoint, on pseudobulk) |
| A2 | Transfer without target standardisation | ablation of the platform fix |
| A3 | Published blood transcriptomic clock (Peters et al. 2015), if its gene weights are obtainable | an existing clock. If the weights cannot be obtained before confirmation, A3 is dropped and this is recorded. |
| R | Clock trained on OneK1K pseudobulk (same cell type, single cell) and applied to AIDA | reference: what is lost by using bulk tissue as the source |

SIDISH-style transfer is not in the confirmatory set (too slow for many draws). It may be added later as a separate,
labelled analysis.

## Confirmation (AIDA, then lupus controls)

**Regimes:**
- **Small cohort (primary):** 200 random draws of 17 young (< 40) and 7 old (≥ 60) women, mimicking Gur. The same for men. If a cohort has too few people for a group, the largest feasible draw is used and recorded.
- **Full cohort (secondary):** all people.

**Measures per method:**
- mean AUC over draws;
- **power** = share of draws with permutation p < 0.05 (200 permutations per draw);
- **false-positive rate** = the same with ages shuffled within sex before the draw (should be ≤ 0.05);
- full-cohort AUC with person-bootstrap CI;
- paired differences vs A1.

**"Beats the alternatives" (stated now)**, in AIDA women, small regime:
- the transfer clock's mean AUC is above A1's, and it wins in ≥ 60 % of the draws;
- its power is above A1's;
- its false-positive rate is ≤ 0.07.

All three must hold. The same comparison against A2 (and A3 if available) is reported. Men and lupus controls are
replication; full-cohort results are secondary. A loss is reported as a loss.

## Package (`tools/transferclock/`)

The package covers the three steps above. Its API: `fit_source`, `pseudobulk`, `transfer`, `person_test`; a command line; unit tests on simulated data; a README with the blood example.
