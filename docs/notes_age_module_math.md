# Why the age loss adds little: a check of the age-module maths (2026-12-07)

Code: `src/age_module.py`, `src/scvi_age.py` (v2: continuous age, linear head, L2 0.01, donor-balanced MSE,
per-dataset offset). Numbers from the run json files in `<data>/processed/embeddings_gur/` and a ridge probe on the
saved embeddings (cells of the 57 age-loss people; 5-fold by person).

## Findings

| # | Check | Result | Problem? |
|---|---|---|---|
| 1 | Training age loss, real vs shuffled ages (lambda 10) | 0.13 vs 0.146 (lambda 0: 0.75) | **Yes.** The model fits random ages almost as well as real ones: with 57 people, each with one age, z + per-dataset offsets can store one value per person. The loss cannot tell age from person identity, so it gives no pressure towards an age direction that works for new people |
| 2 | Is age stored where probes can see it? Share of z variance along the age direction | scVI 0.08-0.10, scVI-Age lambda 10 0.06, lambda 30 0.10 (isotropic 0.10) | No: age is not hidden in a tiny-variance direction |
| 3 | Does the age direction exist for the training people? (ridge, held-out folds of training people, person means) | scVI r 0.13-0.25; scVI-Age r 0.84-0.86 | Mechanically yes, but these people were in the age loss, so this is not evidence of generalisation |
| 4 | Loss balance | age loss x lambda ~1.3 vs ELBO ~914 per cell | Small, but the loss is still met (finding 1), so a bigger lambda only memorises more |
| 5 | Target level | per-cell MSE to the person's age: every cell (keratinocyte, T cell, fibroblast) must predict the same age with one linear head | Weak: cell type dominates z; the head must find one direction that is "age" in all cell types |

## The missing step

The age loss rewards **fitting the training people's ages**, not **predicting the age of people not in the batch**. Any
per-person value (real or random) can be fitted, which is why real and shuffled ages give the same training loss
and why the Gur gain over lambda 0 is small.

Candidate fix (v3, "cross-fitted age loss"): in each mini-batch, split the labelled people into two halves; fit the
age head in closed form (ridge on the person-mean z of half A, plus dataset offsets) and score the MSE on half B (and
the reverse). The gradient then only rewards age directions that transfer to other people. Random ages cannot be
predicted across people, so the shuffled-age run should keep a high loss: a built-in negative control.
Related options: person-level (pooled) predictions instead of per-cell MSE (finding 5); per-cell-type heads.

Cost: ~1 h code + smoke test; 4-5 min per run on the Apple GPU (3 seeds x lambda {3, 10, 30} + shuffled ~1 h).
