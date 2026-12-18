# Results (2026-12-18): transfer-clock power in CD4 T cells and monocytes

No deviations from the pre-registration (no `_deviations.md` needed). Both cell types ran in full (40 blocks each).

## Primary: AIDA women, 17 young + 3 old, 200 draws

| Cell type | TC power | A1 power | TC − A1 [95 % CI] | TC false positives | Met? |
|---|---|---|---|---|---|
| CD4 T cells | 0.49 | 0.31 | +0.18 [+0.09, +0.27] | 0.035 | **yes** |
| Monocytes | 0.25 | 0.28 | −0.03 [−0.12, +0.06] | 0.040 | no |

**Pre-registered verdict: partly confirmed.** The power claim holds in CD4 T cells, not in monocytes.

## Secondary (descriptive)

Settings in which TC power > A1 power:

| Cell type | AIDA women | AIDA men | OneK1K women | OneK1K men | Lupus-control women | All |
|---|---|---|---|---|---|---|
| CD4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 20/20 |
| Monocytes | 3/4 | 0/4 | 4/4 | 4/4 | 1/4 | 12/20 |

- **False positives.** TC stayed at ≤ 0.07 in all 40 settings, and so did A1 and A3. The clock stays calibrated in new cell
  types.
- **Monocytes.** The clock's mean AUC was 0.55–0.74, against 0.81–0.90 in CD4. In AIDA men and lupus-control women,
  the probe trained on the small cohort did better. A bulk whole-blood clock carries less monocyte-specific age
  information than T-cell age information.
- **Caveat.** OneK1K is where the TC configuration was frozen (on CD8). The OneK1K wins, 8/8 in both cell types, are
  therefore the least independent.

## Reading
- The transfer clock's advantage is its **calibration plus power when old people are very few**, and it carries over
  to a second T-cell type.
- It is **cell-type dependent**: where the bulk tissue's age signal does not reach the cell type (monocytes), a small
  trained probe can do as well or better.
- A user should check per cell type, for example with the shuffled-age false-positive rate and a positive-control
  cohort, before relying on it.
