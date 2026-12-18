# Phase 2, S: sex labels checked and filled with CellSexID — pre-registration

Written 2026-12-15, **before CellSexID ran on project data**. Branch `p2/cellsexid`. One attempt. Deviations go in
`docs/p2_cellsexid_deviations.md`.

## Questions

1. **Gur (main endpoint):** are the recorded sexes of the 53 Gur people right, in particular "female" for all 7 old people?
   The main test compares 17 young with 7 old women, so a wrong label would change who enters it.
2. **Skin Explorer QC:** do the recorded sexes of the 133 donors with a label agree with their cells?
3. **Fill:** what is the sex of the 19 donors recorded as "unknown" (Dunlap 14, Takahashi 5)?

## Tool and data

| Item | Value |
|---|---|
| Tool | CellSexID (mcgilldinglab, GitHub HEAD on 2026-12-15), `SexPredictionTool(species="human", use_predefined_genes=True)`: XIST, DDX3Y, KDM5D, RPS4Y1, EIF1AY, USP9Y, UTY, ZFY, SRY, TMSB4Y, NLGN4Y; model RF (tool default) |
| Skin Explorer cells | the 25 raw full-gene files; normalised to 10,000 counts and log1p; at most 200 cells per donor (seed 0) |
| Gur cells | the full-gene Gur counts (`gur_counts.npz`; SRY, EIF1AY, USP9Y, UTY, ZFY, TMSB4Y, NLGN4Y may be missing and are then set to 0 for Gur only) |
| Labels | the files' `Sex` column; donor = dataset + `Donor ID` (the project's donor key) |

## Analyses

| Step | Training cells | Predicted cells |
|---|---|---|
| Q2 validation | known-sex donors of all other datasets (leave one dataset out) | the held-out dataset |
| Q3 fill | all known-sex Skin Explorer donors | the 19 unknown-sex donors |
| Q1 Gur | all known-sex Skin Explorer donors | all Gur cells (no Gur label used in training) |

**Person call.** "male share" = fraction of the person's cells predicted male. The person is called **male** if the share
is ≥ 0.8, **female** if it is ≤ 0.2, and **uncertain** otherwise.

## Reading rules (stated in advance)

- **Q2 (Skin Explorer QC):** report person-level agreement (called people only) and every disagreement. A disagreement
  is a *possible* mislabel; labels in the frozen analyses are **not** changed.
- **Q3 (fill):** report the calls. They are not used in any frozen analysis.
- **Q1 (Gur), enters the Dec 22 report whichever way it points (Amendment R applies):**
  - if every Gur person whose call is not "uncertain" agrees with the record, the report says the recorded sexes were
    confirmed from the cells;
  - if any old Gur person is called male, the report says so as a limitation, and the main endpoint is **not** rerun
    before Dec 22 (no time for a fresh pre-registered rerun).
  - Q1 is valid only if Q2 agreement is ≥ 95 %; otherwise the tool is reported as not reliable here and Q1 is not
    interpreted.
