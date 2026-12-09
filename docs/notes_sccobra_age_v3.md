# scCobra-Age v3 (no GAN): results and decision

Written 2026-12-03 (branch `sccobra-age/v3-nogan`). Tables: `results/tables/sccobra_age_v3*.csv`
(evaluation as for v1/v2: `scripts/evaluate_scvi_age.py`, `scripts/robust_celltype_metrics.py`; base = `sccobra_age3_la0`).

v3 = scCobra-Age without the adversarial part (`no_gan`: no discriminator, no GAN or discriminator batch loss), with
the v2 latent age settings (donor-level loss, z noise 0.5, head L2 0.1, 20% of age donors held out as a memorisation
monitor). 4 settings x 3 seeds. Means over seeds (SD over seeds in brackets). **Gur columns updated 2026-12-05 to
person level (53 people; `src/gur.py`); held-out age, ARI and cell-type columns unchanged.**

| Setting | Held-out age AUC | Gur donor AUC | Gur Spearman | Robust KMeans ARI | Gur cell type kept |
|---|---|---|---|---|---|
| v3 lambda 0 (no GAN, no age) | 0.509 (0.03) | 0.627 (0.02) | 0.30 | 0.406 | 0.047 |
| v3 lambda 10 | 0.483 (0.03) | 0.658 (0.03) | 0.29 | 0.420 | 0.053 |
| v3 lambda 30 | 0.480 (0.03) | 0.536 (0.03) | 0.27 | 0.388 | 0.032 |
| v3 lambda 10, shuffled ages | 0.480 (0.05) | 0.660 (0.07) | 0.25 | 0.429 | 0.038 |
| v2 lambda 10, d0 (with GAN) | 0.479 | 0.651 | 0.25 | 0.425 | 0.050 |
| scVI (reference) | 0.544 | 0.700 | 0.27 | – | 0.905 |
| scVI-Age v2 lambda 10 (reference) | 0.582 | 0.816 | 0.37 | – | 0.847 |

Findings:
1. **No age gain**: lambda 10 / 30 do not beat lambda 0 on any age metric beyond seed noise; the shuffled-age control
   scores as high as real ages (Gur donor AUC 0.66 vs 0.66, person level).
2. **Memorisation, as in v1**: training age loss falls to ~0.05-0.07 for real AND shuffled ages, while the 11 held-out
   age donors stay at ~1.07-1.10 (= predicting the mean; ages standardised). With ~35 training donors, the age head
   learns donor identity, not age (log: `~/bmde521_data/logs/sccobra_age3_runs.log`).
3. **The GAN is not why scCobra loses the Gur cell types**: without the GAN, only ~5% of Gur cells still sit next to
   fibroblasts (scVI: 90%). The cause is elsewhere in scCobra (likely its batch-specific max-abs scaling plus the
   batch-conditional decoder / contrastive objective), not the adversarial term.
4. Integration metrics all pass the fixed selection rule (largest lambda: 30), so the rule cannot rescue age.

**Decision (2026-12-03)**: scCobra-Age is stopped (decision point of the plan, ahead of Dec 7). It enters the report
as a negative result: three designs (v1 latent head; v2 + discriminator age head; v3 without GAN) add no generalisable
age signal over their own lambda = 0 runs, while scVI-Age v2 does. Time moves to the UNAGI analysis and the report.
