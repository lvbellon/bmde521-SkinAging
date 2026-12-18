# Phase 2, T: which ages to profile? TEMPO with age decades as time points — pre-registration

Written 2026-12-15, **before TEMPO ran on project data**. Branch `p2/tempo-age`. One attempt. Deviations go in
`docs/p2_tempo_deviations.md`.

## Question

TEMPO (Ding lab) picks the time points of a bulk time series from which the others are best predicted; single-cell
profiling is then spent on those points. Here **age decade is the time axis**. Question: **if a new skin single-cell
cohort can profile only a few age decades, which decades carry the most information about the others?** This is a study
design aid for the "Next" paragraph (the bottleneck is old people), not a test of integration.

## Data

| Item | Value |
|---|---|
| Main | GTEx v8 skin, sun-exposed lower leg (as `gtex_power.py`): read counts, CPM, log1p |
| Replication | GTEx v8 skin, not sun-exposed (suprapubic) |
| Time points | age decades 20–29, 30–39, 40–49, 50–59, 60–69, 70–79 (GTEx open-access bins): T = 6; profile = mean log-CPM over the people in the decade |
| Genes | expressed (mean CPM ≥ 1 in the tissue), then the 2,000 most variable across people |
| Strata | women, men, all |

## Run

`tempo_sc.TEMPO_Selector(seed=1234, max_ref=5, beam_width=32)` with the tool's other defaults; `fit(adata)` with the
6 × 2,000 matrix. Output: selected decades in order, and validation error for each number of selected decades.

**Null:** the same with each person's decade permuted within sex before averaging (20 permutations, seeds 0–19). This
tests whether the order reflects age or only noise between decades of different sizes.

## Reading rules (stated in advance)

- **Main answer:** the decades TEMPO picks first (first 2 of the beam) in sun-exposed skin, women.
- **"Old decades are informative":** 60–69 or 70–79 is among the first 2 picks in **both** tissues for women. Otherwise:
  not shown.
- **Beyond noise:** the real validation error with 2 picks is below the 5th percentile of the 20-permutation null. Otherwise
  the order is reported as not distinguishable from noise.
- **Report (Amendment R spirit):** if the order is beyond noise, one clause goes into the "Next" paragraph, whichever
  decades it picks; if not, nothing about TEMPO enters the report and this stays Phase 2.
- Caveat to state either way: decade means hide variation between people, and the number of old people needed comes
  from the power analysis, not from TEMPO.

## Result (2026-12-16)
No stratum beyond noise (6/6): TEMPO's validation error at the first two predicted decades was above the null median
from shuffled ages in every tissue × sex stratum. TEMPO did not recover age order from skin decades.
