# Amendment 18 (pre-registered 2026-12-13): protected-variable heads, tested with sex as a positive control

*Draft written 2026-12-13, before any code or result for this amendment. Status: **pre-registered** (task from the author 2026-12-13; binding from this commit). Branch `eval/sex-control` (Amendment 8). Reuses Amendment 8's people, pair matrix and scoring code (`scripts/gur_sex_control.py`) and the scVI-Age v2 code (`src/scvi_age.py`).*

## 1. Question

scVI-Age adds a within-dataset **head** that protects age. Age is weak in skin, so a null result cannot say whether the head mechanism works. Sex is strong, and plain scVI **loses** sex signal on Gur (−0.12 [−0.22, −0.04] vs Gur alone, Amendment 8).

| # | Question |
|---|---|
| Q1 (primary) | Does a **sex head** (the same mechanism as scVI-Age v2, with sex as the target) keep more sex signal on Gur than plain scVI? |
| Q2 (secondary) | Can one model protect **two variables at once** (sex head + age head) without losing either? |

If Q1 is yes, the head mechanism works when the signal is strong, and the age results are explained by a weak age signal, not by a broken mechanism.

## 2. Model: protected-variable heads

The same model as scVI-Age v2 (`src/scvi_age.py`, regression mode), with the target generalized:

| Setting | Value (identical to v2 unless stated) |
|---|---|
| Base | scVI, 10 latent dimensions, dataset as batch, frozen v2 settings |
| Head | Linear, L2 0.01, one offset per dataset (only within-dataset differences count), each person weighted equally |
| Sex head target | Sex coded 0 / 1, standardized over labelled people |
| Loss weight | λ = 10 for every head (as pre-specified for v2) |
| Who counts | **Skin Explorer training people with recorded sex only.** Gur people, test people and the tumour-adjacent datasets (Ji, Boothby) never count. **Gur's sex labels never enter training** |
| Data | The same 86,522 cells and 3,000 genes as Table 2 |

## 3. Arms (seeds 0–2 each)

| Arm | Heads | Role |
|---|---|---|
| scVI | none | From Amendment 8 (no retraining) |
| scVI-Age v2 | age | From Amendment 8 (no retraining) |
| **scVI-Sex** | sex | Q1 |
| scVI-Sex, shuffled sex | sex, labels permuted among people within each dataset | Negative control |
| **scVI-Multi** | sex + age (v2 age head unchanged) | Q2 |

New training runs: 9 (3 arms × 3 seeds).

## 4. Step 0 (before any training)

Report, and commit with this file: the number of Skin Explorer training people with recorded sex, per dataset (women / men). **If fewer than 3 datasets have both sexes among training people, stop**: a within-dataset sex head cannot be learned, and the amendment is reported as not run.

## 5. Scores (all existing code, frozen)

| Score | Setting |
|---|---|
| Primary (Q1) | Amendment 8 sex test: Gur people under 60 (35 women, 11 men), leave-pair-out AUC over all 385 (woman, man) pairs, probe trained on the other 44 people, linear probe (kNN secondary); 4,000 bootstraps of women and men over the fixed pair matrix, seeds averaged |
| Age check (Q2, and harm check for scVI-Sex) | The frozen Gur women age test (17 young vs 7 old), linear probe, person CIs |
| Trade-off | iLISI and robust cell-type ARI as in Table 2; selection rule = both within 0.02 of λ = 0 |

## 6. Comparisons and decision rule (fixed now)

| # | Comparison | Claim only if |
|---|---|---|
| 1 (primary) | scVI-Sex minus scVI, sex AUC | CI excludes 0 (above), **and** scVI-Sex beats its shuffled control (CI excludes 0), **and** it passes the selection rule |
| 2 | scVI-Sex minus Gur alone (PCA 50), sex AUC | Descriptive: does the head close the gap to Gur alone? |
| 3 | scVI-Multi minus scVI-Sex (sex AUC), and scVI-Multi minus scVI-Age v2 (age AUC) | "Two variables protected at once" only if neither difference has a CI below 0, and scVI-Multi passes the selection rule |
| 4 | scVI-Sex minus scVI, age AUC | Harm check: protecting sex must not lower age (CI not below 0) |

| Outcome | Report wording |
|---|---|
| Comparison 1 met | "A within-dataset head protects a strong variable that plain scVI loses; with age, the same mechanism adds no confirmed signal because the age signal is weak in 7 old women" |
| Comparison 1 not met, shuffled control equal | "The head mechanism does not protect even a strong variable at this sample size" |
| Comparison 1 met but fails the selection rule | Reported as a trade-off, not as a better method |

No multiplicity correction for comparison 1 (one pre-specified primary test). Comparisons 2–4 are secondary.

## 7. Not allowed

- No change to people, pairs, probes, λ or rules after this file is committed; no tuning.
- Gur sex labels never enter training.
- Every result reported whatever it shows.
- **Deadline: Tue Dec 15, 23:59.** Unfinished parts are reported as not done. No further method amendments after this one.

## 8. Related work (for the report; check before citing)

scANVI (a cell-type head on scVI), biolord, CellDISECT and scDisInFact also protect known variables. Difference here: heads that use only within-dataset differences, people weighted equally, shuffled-label controls, and a person-level test.

## 9. Step 0 result (2026-12-13, before any training)

Skin Explorer training people (split = train, Ji and Boothby excluded, Gur not included), one row per `donor_key`: **48 women, 45 men, 19 with unknown sex** (Dunlap 14, Takahashi 5). **14 of 23 datasets have both sexes** (minimum 3): the amendment runs. Table: `results/tables/a18_step0_training_sex_per_dataset.csv`. Datasets with one sex only contribute nothing to the sex head, because each dataset has its own offset.

## Result (2026-12-16)
No stratum beyond noise (6/6): TEMPO's validation error at the first two predicted decades was above the null median
from shuffled ages in every tissue × sex stratum. TEMPO did not recover age order from skin decades.
