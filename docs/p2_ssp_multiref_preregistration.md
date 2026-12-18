# Phase 2, M: scSemiProfiler with 4 Skin Explorer references — pre-registration

Written 2026-12-15, **before the run**. Branch `p2/ssp-multiref`. One attempt. Deviations go in
`docs/p2_ssp_multiref_deviations.md`.

## Why

Amendment 5 (Dec 9) generated 50 GTEx women from **one** Gur reference and reached chance (AUC 0.52 [0.27, 0.77]).
Its diagnostics placed the loss in the generation step: age separated GTEx bulk at 0.78 but the generated people at only
0.60. scSemiProfiler is designed for **several** representatives, so one reference is its weakest setting. This run
changes **only the references**.

## What changes and what stays

| Item | Amendment 5 | This run |
|---|---|---|
| References | 1 Gur woman (middle-aged) | **4 Skin Explorer women with the most fibroblasts (≥ 150 cells): the 2 youngest-group (< 40) and the 2 oldest-group (≥ 60)** |
| Re-centring of GTEx (platform) | per gene to the mean of Gur person pseudobulks | per gene to the mean of Skin Explorer fibroblast person pseudobulks (donors with ≥ 50 fibroblasts); **no Gur data are used to build anything** |
| Reference per target | the only one | the nearest reference in bulk space (Euclidean on log1p of the re-centred profiles), as scSemiProfiler assigns targets to representatives |
| Same | genes (the 1,985 of Amendment 5), 50 GTEx women (25 young, 25 old, cultured fibroblasts), scSemiProfiler settings (tutorial epochs, CPU), probe, scoring, 200-retraining shuffled-age null, diagnostics | |

## Reading rules (stated in advance)

- **Helps:** the Gur AUC CI excludes 0.5 **and** the shuffled-age p < 0.05. Otherwise: not detected.
- **Diagnostic (where the signal goes):** report the cross-validated age AUC inside the generated people, next to Amendment 5's 0.60 and the bulk's 0.78.
  - If it rises above 0.70, more references did restore the signal.
  - If not, the generation step still loses it.
- **Report (Amendment R spirit):** the result goes into the Dec 22 report **next to the Amendment 5 result, whichever way it points**: "with one reference 0.52; with four 0.xx".
- Reference age is confounded with the reference's dataset. Any reference effect that is not age cannot transfer to Gur, a single batch, but it can add noise. The shuffled-age null retrains on the same generated cells and covers this.
