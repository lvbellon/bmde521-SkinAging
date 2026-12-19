# Phase 2 TC follow-up: very small old groups. Pre-registered 2026-12-16, before any draw was run

## Why this exists, and its status

**This follows a failed test.** The pre-registered transfer-clock test (docs/p2_transfer_clock_results.md) did not
meet its rule: in AIDA women with 17 young + 7 old, the probe trained on the small cohort (A1) was more accurate
(0.915 vs 0.869). This follow-up tests one specific prediction from that reading: **the clock's advantage appears when
the old group is so small that training on the cohort itself fails.**

**Status: secondary, on already-seen cohorts.** AIDA, the lupus controls and OneK1K have all been analysed before
(at 7 old). No result with fewer than 7 old people has been computed. A pass here supports the claim only in that
setting, and the write-up must cite the failed primary test next to it. It is not a fresh confirmation.

## Fixed in advance
- **Clock:** the frozen configuration (docs/p2_transfer_clock_frozen.md) and the same scores TC, A2, A3 and R, unchanged.
  Nothing is retuned.
- **Draws:** 17 young (< 40) + k old (>= 60), k in {2, 3, 5}, 200 draws each, each repeated with ages shuffled within
  sex. Cohorts: AIDA women, AIDA men, lupus-control women.
- **A1:** the same as before (leave-pair-out, PCA up to 50 components, logistic C = 0.1, fitted only on the draw's
  training people).
- **p values:** all methods use the same 20 label permutations per draw, so p < 0.05 means beating all 20.
- **Primary: AIDA women, k = 3.** TC beats A1 only if all four of the earlier criteria hold:
  - mean AUC higher;
  - TC wins >= 60 % of draws (ties count as half);
  - power higher;
  - false-positive rate <= 0.07.
- **Secondary (descriptive, no claim):** k = 2 and 5; AIDA men; lupus women; the gap TC − A1 as a function of k
  (including the earlier k = 7).
- **Seeds:** draw d uses `default_rng([2027, cohort, sex, k, shuffled, d])`. Runs in parallel over draws.
- **One run.** Any change is logged in docs/p2_tc_small_old_deviations.md before results are read.
