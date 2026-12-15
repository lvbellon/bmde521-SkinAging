# Phase 2 TC deviations (all recorded before the confirmation data were opened)

| Date | Deviation | Why |
|---|---|---|
| 2026-12-15 | A3 = Peters et al. 2015 **published 1,497-gene signature** (genes significant in discovery and replication, Supplementary Data 1), score = sum over genes of discovery Z-score x target-standardised log CPM, instead of their exact transcriptomic-age predictor | the predictor's weights are not in the supplementary tables; the gene-level Z-scores are |
| 2026-12-15 | Only group counts (age group x sex) of AIDA and lupus controls were looked at, to check that 17 young + 7 old per sex can be drawn (AIDA: yes for both sexes; lupus controls: women only). No expression or outcome of these cohorts was read. | feasibility |
| 2026-12-15 | Development run crashed in the selection line after the full grid (pandas `DataFrame.select` name clash); fixed and rerun (deterministic) | none |
