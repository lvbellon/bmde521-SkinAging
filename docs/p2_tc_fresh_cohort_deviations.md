# Phase 2 C: deviations from the pre-registration

Written 2026-12-22, after the download and **before the transfer clock or A1 was run on Sound Life**.

## 1. Fewer old women than the search suggested (the design is not changed)

The search classed people by an arbitrary one of their development stages. At each donor's **earliest** visit, the
pre-registered rule, the counts are:

| Sex | Young (< 40) | Middle (40–59) | Old (>= 60) |
|---|---|---|---|
| Women | 18 | 7 | **3** (not 5) |
| Men | 12 | 5 | 7 |

The other older women were 55–59 at their first visit. Both CD4 and CD8 files have the same 52 people.

**Consequences, following the plan as written:**
- **Primary (CD4, women, k = 3):** every draw uses the same 3 old women, so there is 1 old set instead of 10. Rule 3
  requires at least 8 of 10 sets and cannot be met.
- **The best possible verdict is therefore "consistent but not confirmed"** (rules 1–2). The script's rule-3 check
  (`>= 8` sets) is kept unchanged, so it will report the rule as failed.
- **Women, k = 5:** skipped (only 3 old women). k = 2 uses subsets of the same 3 women.
- **Not done, on purpose:** switching to a later visit, where more women are 60+, would change the design after the
  cohort's counts were seen.

## 2. Cell counts

Each person contributes at most 100 cells (52 people, 5,200 cells per cell type). The download log is at
`~/bmde521_data/logs/soundlife_download.log`.

## 3. Environment fix (no change to code or results)

- **First launch:** it stopped at import (`ModuleNotFoundError: transferclock`). The package had been installed in
  editable mode from a git worktree that had since been removed.
- **Fix:** it was reinstalled from `tools/transferclock` in the main checkout. That source is identical to this
  branch's, apart from build metadata. Nothing had been computed before the error.
