# Phase 2 F deviations

| Date | Deviation | Effect |
|---|---|---|
| 2026-12-15 | Evaluation crashed in the mixing step after computing pair outcomes (pandas returned an Arrow string array); no table was written and nothing was read. Fixed to a plain array; pair outcomes are now cached so reruns do not recompute. Same fix copied to p2/scgala-booster. | none |
