# Phase 2 H: deviations

Pre-registration: `p2_cellanova_combo_preregistration.md` (2026-12-21). Nothing was tuned after a result was seen.

1. **2026-12-22, 00:15, skin scoring crash (code only).** The retrained bootstrap stopped with `FileNotFoundError`.
   Its worker processes re-import `p2_eval_checks`, which resets the output folder the script had overridden. The fix
   writes to that module's own `p2_raw` folder. The scoring was rerun with the same draws and seeds, and the
   fixed-outcome results were read from cache unchanged.
2. **Blood scoring ran twice.** At 00:00 the strong level was scored on its own, so that B1 and B2 existed early, as
   pre-registered. At 01:20 all three levels were scored, and that run is the result. B1 and B2 agree to the third
   decimal; the CIs differ slightly because the bootstrap draws more resamples when more levels are present.
3. **No fold needed an ARPACK retry** (0 of 150 blood folds, 0 of 13 skin runs). No run came near the 1 h limit.
