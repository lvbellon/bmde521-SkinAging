# Phase 2 C: transfer-clock power on a fresh blood cohort (Sound Life) — pre-registration

Written 2026-12-22, **after a metadata-only search and before any expression of this cohort was downloaded or read**.
Branch `p2/tc-fresh-cohort`.

## Why this cohort

The search (`scripts/p2_blood_cohort_search.py`, `results/tables/p2_blood_cohort_search.csv`) covered all 64 blood
datasets in Census 2025-11-08 with healthy donors. Apart from OneK1K, AIDA and the lupus controls, which the
transfer clock has already used, only one collection has both young and old adults in useful numbers:
**"Multi-omic profiling reveals age-related immune dynamics in healthy adults"** (Sound Life).

| Sound Life cohort | Detail |
|---|---|
| Datasets | 4, one per age group × sex, all CMV-negative |
| Donors | 52 unique, each in exactly one dataset |
| Young (< 40) | 18 women, 12 men |
| Old (>= 60, by the first listed stage) | 5 women, 8 men |
| Visits | 2–3 per donor, a year apart |

The transfer clock has never seen this cohort. The rest of this file fixes everything before the data is opened.

## Claim under test

The **power** claim confirmed in CD4 T cells (`docs/p2_tc_celltypes_results.md`): with 17 young and 3 old people, the
transfer clock (TC) detects age more often than a probe trained on the small cohort (A1), at a false-positive rate of
at most 0.07. Accuracy is not retested.

## Data (downloaded only after this file is committed)

- **Datasets:** the 4 Sound Life datasets, disease = normal, primary data.
- **Visit:** each donor's **earliest** visit, meaning the lowest age in years among their development stages. Age and
  age group come from that visit.
- **Cell types:** CD4 T cells (primary) and CD8 T cells (secondary), with the same name match as
  `scripts/blood_download.py`.
- **Cells:** at most 100 cells per person (seed 0); people with fewer than 20 cells are dropped.
- **Output:** `~/bmde521_data/blood/soundlife_{cd4,cd8}.h5ad` and `soundlife_people.csv`.

## Method, frozen

Nothing is tuned on this cohort. The method is exactly `scripts/tc_celltypes.py`:

| Element | Setting |
|---|---|
| TC | the configuration frozen on CD8 OneK1K (`tc_dev_selected.json`), GTEx whole blood |
| A1 | leave-pair-out, PCA <= 50 on the 2,000 most variable genes, logistic C = 0.1 |
| A3 | the Peters 2015 signature |
| Draws | 17 young + k old, k in {2, 3, 5}, 200 draws each, each repeated with ages shuffled within sex; 20 shared label permutations per draw |
| Seeds | `default_rng([2028, cell type, 3, sex, k, shuffled, d])`, where cohort code 3 = Sound Life |

## Primary: CD4 T cells, women, k = 3

The power claim is **confirmed in a fresh cohort** only if all three hold:

1. TC power − A1 power > 0, with its 95 % Wald CI excluding 0. This is the frozen rule, kept for comparability.
2. TC false-positive rate <= 0.07.
3. **A dependence check, added because only 5 old women exist.** The 200 draws use only 10 distinct sets of 3 old
   women, so the Wald CI treats dependent draws as independent and is too narrow. Group the draws by their set of 3
   old women; TC power must be at least A1 power in **at least 8 of the 10 sets**.

If rules 1–2 hold but rule 3 fails, the result is reported as **"consistent but not confirmed"**. Otherwise it is
**"not confirmed"**.

## Secondary (descriptive, no claims)

- k = 2 and k = 5.
- CD8 T cells.
- Mean AUC, and wins against A1.
- A3.
- **Men,** with 12 young + k old (k = 2, 3, 5). This departs from the frozen 17 young because only 12 young men
  exist, and it is labelled as such.
- **The design limitation, stated now:** age group and sex are confounded with the Census dataset (one dataset per
  group). TC and A1 both read pseudobulk without integration, so a dataset-level technical difference would show up
  as "age" for both methods. The shuffled-label false-positive rate does not detect this. The median UMI per cell of
  young vs old people is reported to judge it.

## Deviations

Deviations go to `docs/p2_tc_fresh_cohort_deviations.md` before the results are read. There is one run per cell
type. Results are reported whichever way they point.

## Note added 2026-12-22, before any run

The author decided that this result **may enter the report**, whichever way it points (Amendment R). It enters as a
pre-registered follow-up, labelled with this file's date. This replaces any sentence above that says results stay out
of the report.
