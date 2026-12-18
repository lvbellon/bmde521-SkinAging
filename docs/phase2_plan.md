# Phase 2 plan (written 2026-12-18, after the final-report experiments)

Phase 2 starts after the BMDE 521 report (Dec 22). Every experiment below gets its own dated pre-registration before
it runs, as in Phase 1. Results that bear on a claim in the submitted report are reported as follow-ups, never edited
into the submitted version.

## What Phase 1 established

- **People are the bottleneck.** In skin, 7 old people (Gur) are too few to rank integration methods: every
  person-level interval is about 0.6–0.8 wide.
- **Gur carries a real age signal.** Two analyses that never trained on Gur's ages detected it:
  - the GTEx skin clock: 0.82, stable to leave-one-out;
  - MrVI.
- **Where a method keeps age depends on which output is read.** In CellANOVA, the corrected genes keep the clock's age
  signal (0.91) while the embedding loses it (0.45). Denoising alone does not explain this (0.66; pre-registered
  18 Dec).
- **Transfer clock (blood).** A bulk-trained clock applied to single-cell pseudobulk:
  - is calibrated and needs no ages from the target;
  - is not more accurate than a probe trained on a small cohort (two pre-registered accuracy tests failed);
  - had higher power with 2–3 old people in 11 of 12 settings;
  - is packaged as `transferclock` (local branches `p2/transfer-clock` and `p2/tc-small-old`, not yet pushed).

## Open questions, in priority order

### Q1. Does CellANOVA keep age in its corrected genes in a powered setting? (blood)
- **Data:** the designed-confounding benchmark (OneK1K + AIDA, 316 people per level, 5 draws, levels 50/50, 75/25, 90/10).
- **Readout:** a GTEx whole-blood clock (transferclock) on the corrected expression of each method (CellANOVA genes,
  scVI decoded expression), against raw expression. Report the person-level AUC per sex and level, with paired CIs.
- **Control:** denoising without correction, as in `p2_clock_denoise`.
- **Why first:** the skin result is one cohort with 7 old women. Blood has hundreds of old people, so the intervals
  can be narrow.

### Q2. Should the person-level test read corrected genes as well as embeddings?
- If Q1 confirms the gap, add a second readout to the benchmark: an external clock on each method's corrected
  expression. Only methods that output genes (CellANOVA, scVI decoder) can be scored on it.
- This is a change to the method, so pre-register it as a new benchmark version. Do not apply it retroactively to the
  report's endpoint.

### Q3. Confirm the transfer clock's power claim on a fresh cohort
- The claim to test is pre-registered as **power** (detection rate at a fixed false-positive rate), not accuracy.
  Both pre-registered accuracy tests failed and must be cited.
- **Blood:** other cell types, where age is a weaker signal than in CD8 T cells (e.g. CD4 T cells, monocytes; AIDA and
  OneK1K in Census).
- **Skin:** see the data search below. No adequate fresh cohort exists yet.

### Q4. A powered skin endpoint
The report estimates that 15–30 old women would give 80 % power with the Gur design. Options, in order:
1. A data request or collaboration for unpublished skin single-cell data with donor ages (dermatology groups or
   biobanks).
2. Pooling the small external cohorts below into one pre-registered **continuous-age** test (Spearman within study),
   with study and body site as strata. This is weak: it mixes sites and has few young donors.
3. Generating data (out of scope for a course project).

## Skin cohort search (2026-12-18; metadata only, no expression read)

**Sources searched:**
- CELLxGENE Census 2025-11-08: all `skin of body` cells, primary data, healthy donors
  (table: `results/tables/phase2_skin_census_search.csv`);
- the Steele human dermal fibroblast atlas, split by study;
- PubMed, 2023–2026 ("skin aging" + single-cell);
- GEO series, 2023–2026, human, skin + ageing + single-cell.

**Result: no fresh skin single-cell cohort has both young and old adults in useful numbers.**

| Source | Healthy donors | Young (<40) F / M | Old (≥60) F / M | Note |
|---|---|---|---|---|
| Steele fibroblast atlas: Gur 2022 | 53 people | 17 / 6 | 7 / 0 | already our external cohort |
| Steele atlas: Theocharidis 2021 | 15 | 1 / 0 | 2 / 7 | foot skin (diabetic-ulcer controls); probably the same study as Skin Explorer's Theocharidis 2022 (Nat. Commun.), so not fresh |
| Steele atlas: Tabib 2018 | 6 | 1 / 1 | 2 / 1 | not in Skin Explorer (only Tabib 2021 is); fresh but tiny |
| Steele atlas: all other studies | 1–23 each | ≤ 3 | ≤ 3 | mostly in Skin Explorer, or ages missing |
| Census: Ganier 2024 (PNAS, BCC + normal skin) | 20 | 1 / 1 | 3 / 12 | normal skin from carcinoma patients; few young |
| Census: Solé-Boldo 2020 | 5 | 0 / 2 | 0 / 2 | in Skin Explorer |
| PubMed: Liao 2025, Wang 2026, Yu 2025 | ≤ 12 | – | – | small, or atlases of existing data |
| GEO, 2023–2026 | 2–10 samples | – | – | small or cultured cells; large series are cultured fibroblasts (GSE350289) or immune (GSE299043) |

The Census counts above come from the atlas file with each sample treated as a donor. For Gur, the person-level counts
from our own analysis are given instead.

**Implication:** skin confirmation of the transfer clock (Q3) and a powered skin endpoint (Q4) both need new data.
Until it exists, blood (Q1, Q3) is where Phase 2 can produce confirmatory results.

## Order of work after Dec 22
1. Q1 (blood, CellANOVA genes vs scVI vs raw, with the denoising control).
2. Q3 in blood (transfer-clock power on CD4 T cells and monocytes).
3. Q2, only if Q1 holds.
4. Q4 option 1: start the data request early, since it is slow.
