# Phase 2 TC small-old follow-up: results (2026-12-16)

## Primary (AIDA women, 17 young + 3 old, 200 draws): NOT MET

| Criterion | TC | A1 | Met? |
|---|---|---|---|
| Mean AUC higher | 0.869 | 0.864 | yes (by 0.005) |
| Wins >= 60 % of draws | 46.5 % | - | **no** |
| Power higher | 0.615 | 0.465 | yes |
| False-positive rate <= 0.07 | 0.065 | 0.040 | yes |

**Verdict:** TC does not beat A1, because it does not win most draws. This is the second failed pre-registered
accuracy test (the first was at k = 7).

## Secondary (descriptive)

TC − A1 mean AUC, and power TC vs A1:

| Cohort | k = 2 | k = 3 | k = 5 | k = 7 (earlier test) |
|---|---|---|---|---|
| AIDA women | +0.01 (0.43 vs 0.23) | +0.01 (0.62 vs 0.47) | −0.04 (0.79 vs 0.79) | −0.05 (0.90 vs 0.88) |
| AIDA men | +0.06 (0.44 vs 0.19) | +0.01 (0.50 vs 0.36) | −0.05 (0.64 vs 0.60) | −0.06 (0.78 vs 0.86) |
| Lupus women | +0.13 (0.46 vs 0.10) | +0.06 (0.63 vs 0.24) | +0.04 (0.77 vs 0.47) | +0.01 (0.89 vs 0.73) |

- **The pattern is consistent.** TC's accuracy is flat in k (about 0.83–0.87); A1's drops as the old group shrinks.
  At 2–3 old, TC matches or beats A1 in accuracy everywhere.
- **TC has higher power in 11 of 12 settings,** often by a wide margin. The exception is AIDA women at k = 5, where
  the two are equal.
- **TC is calibrated.** FPR was at most 0.065 throughout.
- **The lupus controls clear every criterion at k = 2, 3 and 5.** This is post hoc and on a seen cohort, so it is not
  a claim.
- **TC vs the reference clock (R):** TC ≈ R throughout, and TC beats the Peters signature (A3) in AIDA.

## Reading

The supported claim is a **power and label-free claim, not an accuracy claim.** With very few old people, the
transferred clock:
- is calibrated;
- needs no ages from the target;
- detects age more often than training on the cohort itself.

It does not reliably rank people better: in AIDA women it wins only about half of the draws. Any write-up states both
failed accuracy tests.
