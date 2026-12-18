# transferclock

Score donor age in a **single-cell cohort with no age labels needed**, using an age clock trained on a large bulk
cohort (for example GTEx). Then test, at the person level and with calibrated p values, whether old people score
higher than young.

## What it does

1. **Pseudobulk:** sums each person's raw counts (one cell type or tissue at a time).
2. **Source clock:** ridge regression (or elastic net) on bulk log CPM vs age, using genes detected in at least 5 % of
   the target's cells.
3. **Transfer:** maps each gene of the target onto the source by quantiles, which corrects the bulk-vs-single-cell
   platform shift, then scores each person.
4. **Test (optional, needs ages):** within each sex, AUC old (>= 60) vs young (< 40), with:
   - a one-sided permutation p;
   - a person-bootstrap CI;
   - a version adjusted for cells and median UMI per person.

## Install and run

    pip install -e tools/transferclock
    transferclock run --target cells.h5ad --person-col person --gene-col feature_name \
        --subset dataset=Lupus_controls --age-col age --sex-col sex \
        --gtex-gct gene_reads_2017-06-05_v8_whole_blood.gct.gz \
        --gtex-pheno GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt --out out/

**Outputs:**
- `scores.csv`: score, adjusted score, cells and median UMI per person;
- `test.csv` and `test_adjusted.csv`;
- `config.json`.

**Options:**
- Leave out `--age-col` to only score people.
- Use `--save-clock` / `--load-clock` to reuse a fitted clock.
- Use `--source-counts` / `--source-ages` for any bulk source given as CSV.

**Example output** (CD8 T cells, 99 lupus-study controls): women AUC 0.86 [0.74, 0.96], p < 0.001.

## What the evidence supports (and what it does not)

These are pre-registered tests in blood CD8 T cells. All settings were frozen on OneK1K, then confirmed on AIDA and
the lupus controls.

- **Calibrated:** with ages shuffled, false-positive rates were 2–7 % across all settings.
- **Label-free and more powerful with few old people:** with 2–3 old people, it detected age more often than a probe
  trained on the cohort itself in every cohort. It had higher power in 11 of 12 settings.
- **Not more accurate.** Both pre-registered accuracy tests failed:
  - 17 young + 7 old: AUC 0.87 vs 0.92 for the probe trained on the cohort;
  - 17 young + 3 old: 0.87 vs 0.86, winning only 46 % of draws.
- **Comparisons:**
  - better than a published blood age signature (Peters et al. 2015) and than skipping the standardisation step;
  - as good as a clock trained on single-cell data of the same cell type.
- **Untested:** other tissues. A skin result in one cohort (Gur 2022) motivated the method but was seen before the
  design, so it is not evidence.

Use it as a calibrated, label-free age test for small cohorts, not as a better age predictor.

Details: `docs/p2_transfer_clock_design.md`, `docs/p2_transfer_clock_results.md`, and on branch `p2/tc-small-old`
`docs/p2_tc_small_old_results.md`.
