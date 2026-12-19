# Phase 2 TC: frozen configuration (committed before AIDA and lupus controls are opened)

Selected on OneK1K by the pre-stated rule (results/tables/tc_dev_grid.csv, tc_dev_selected.json):

| Choice | Frozen value |
|---|---|
| Gene filter | detected in >= 5 % of the target cohort's cells |
| Model | ridge (RidgeCV, alphas 10^-1..10^5), top 5,000 most variable source genes after the CPM >= 1 filter |
| Target standardisation | per-gene quantile matching to the source |
| Source | GTEx v8 whole blood, 755 samples, decade midpoints; GTEx 5-fold CV Spearman 0.56 |

Development scores (OneK1K, for the record): women AUC 0.924, men 0.861. The default (10 %, elastic net, z)
scored 0.882 on the selection metric vs 0.892, a gap just above the 0.01 tie margin, so the rule picked the best
configuration. Ridge with z-scoring scored the same to three decimals (0.892).

Confirmation runs `scripts/tc_confirm.py` unchanged. Recorded now:
- **A1's permutation p uses 20 permutations per draw** (the cost of 119 refits each), so its smallest possible p is 0.048. The other methods use 200.
- For the full cohort, A1 uses 10-fold person cross-validation instead of leave-pair-out.

**Amendment (before confirmation):** with 20 permutations, A1 can reach p < 0.05 only by beating all of them. Power
and false-positive rate are therefore computed **for every method with the same 20 permutations per draw** (p < 0.05
means beating all 20). The 200-permutation versions for TC, A2, A3 and R are reported in addition.
