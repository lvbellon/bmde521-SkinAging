# Deviations (logged before any result is read)

1. **Scheduling only (2026-12-18, 17:52–18:35).** Late folds ran slowly, at 10–30 min each against about 3 min early on.
   - Sample partial_s4 was moved to a fourth worker, and the original worker was stopped after it finished
     balanced_s4.
   - The remaining folds of partial_s3 were split across extra workers, via the `Q1_FOLDS` environment variable.

   The computation is unchanged: the same folds, control pools, settings and retry rule.

   If two workers ran the same fold, both runs used identical settings, and the file saved last is used.
2. **Denoising arm.** On CD8 T cells the 70 components explained about 10 % of the scaled variance, against 24 % in
   skin. This is the pre-registered setting, recorded here and not changed.
