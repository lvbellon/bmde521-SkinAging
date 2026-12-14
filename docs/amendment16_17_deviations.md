# Amendments 16–17: deviations from the pre-registration (recorded 2026-12-13)

| # | Amendment | Deviation | Decided by |
|---|---|---|---|
| 1 | 16 | "Balanced" is not estimable: its subsamples use all 108 young OneK1K people, so the reference (16.4) has no young people. Step 0 checked only "strong" | Reported as not estimable |
| 2 | 16 | Design B: with two datasets, `assign_sim_age` "partial" (thirds of datasets) equals "balanced"; Design B tested only balanced and full | Reported as is |
| 3 | 16 | Design B uses the cells of subsample balanced_s0 (the plan says "the same cells") | Implementation choice |
| 4 | 16 | Choices left open by the plan: log CPM = log1p(CPM), library over all genes; ages standardised over the subsample's people; same latent sample for age 70 and 30; scVI (no age) pseudobulk = person mean at 1e6 | Implementation choices |
| 5 | 16 | Reference-bootstrap CIs sit below the point estimates (resampling 25–40 young reference people adds noise and lowers every correlation). Pre-registered CI kept, flagged in the report | Reported with a note |
| 6 | 17 | Started on Dec 13 at 11:07 (not Dec 11): the author's run decision arrived on Dec 13. Run draw by draw; draws not complete at 23:20 are reported as not done | Author, Dec 11 (plan) and Dec 13 |
| 7 | 17 | scCobra-adv uses no age, so one run per draw (not per fold) | Implementation choice |
| 8 | 17 | Dec 13, 11:57–12:11: the run hung (libomp deadlock in forked DataLoader workers). Killed and restarted with `num_workers=0` (data loading only; training unchanged); finished folds kept. Under a strict reading of 17.5 ("one attempt; dropped if the wrapper fails") this is a second attempt | **Author approved continuing, Dec 13** |
| 9 | 17 | Only draws 0 and 1 of 5 were complete at the 23:20 cut-off (draw 2 stopped at 13 of 21 models; draws 3–4 not started). Scored on 2 draws; draws 2–4 reported as not done. The partial draw-2 embeddings are kept but not scored | Deadline rule (17.5) |
| 10 | 17 | Sensitivity analysis approved by the author on Dec 14, after the deadline: draws 2–4 run (Dec 14, from 09:03; the 13 draw-2 models already done are reused) with the same code and settings, then all 5 draws scored into separate files `blood_sccobra_ca_sensitivity_5draws*`. The pre-registered result stays the 2-draw one (`blood_sccobra_ca_decision.md`) | Author, Dec 14 |
