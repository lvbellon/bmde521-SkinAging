# scCobra training loop: where the age module plugs in

Source read: `mcgilldinglab/scCobra`, commit `1ddd6a6` (2026-11-25), file `scCobra/function.py`
(`scCobra_model.fit`, lines 405–583) and `scCobra/data.py`.

## 1. Model parts

| Part | Input → output | Role |
|---|---|---|
| Encoder | genes (2,000 HVG, highly variable genes) → 1,024 (GELU) → `mu`, `sigma` (10 dims) | Cell embedding. **Latent size 10 is hard-coded** (same as the scVI default) |
| Fixed encoder | copy of the encoder, no gradient, copied every step | Gives targets for the contrastive loss |
| Decoder | 10 → genes, **domain-specific batch norm (DSBN)** per batch, sigmoid | Batch information enters **only here** |
| Discriminator | genes → (real / fake score, batch class) | WGAN-GP (Wasserstein GAN with gradient penalty) on real vs reconstructed cells, plus a batch classifier |
| Batch discriminator | `mu` (10) → 16 → batch class | Latent-level batch classifier — **see note in section 3** |

Input data: normalize to 10,000 counts per cell → log1p → 2,000 HVG (per batch) → MaxAbs scaling **per batch** to [0, 1]
(needed because the reconstruction loss is binary cross-entropy).

## 2. One training step (three updates)

```mermaid
flowchart TD
    X["mini-batch: x (genes), y (batch), idx (cell index)"] --> D1
    subgraph D1["1. Discriminator update"]
        A1["encode x, decode with y → x_rec"] --> A2["WGAN loss + gradient penalty + batch classification (real and x_rec)"]
    end
    D1 --> D2
    subgraph D2["2. Batch discriminator update"]
        B1["encode x → mu"] --> B2["classify batch from mu (label-smoothing cross-entropy)"]
    end
    D2 --> D3
    subgraph D3["3. Encoder + decoder (VAE) update"]
        C1["encode x → q, mu; decode → x_rec"] --> C2["contrastive (fixed encoder: x vs x_rec) + 0.5·KL + GAN + reconstruction (BCE) + batch classification of x_rec"]
        C2 --> AGE["➕ scCobra-Age: + λ_age · age loss(mu) + λ_adv · dataset adversary(mu, GRL)"]
    end
```

| Setting | Default in `scCobra()` |
|---|---|
| Optimizers | 3 × AdaBelief, lr 2e-4, betas (0.5, 0.999) |
| Batch size / iterations | 64 / 30,000 (≈ 3 passes over our 670k cells) |
| Early stopping | sum of epoch losses, patience 10 epochs |
| Data loader item | `(x, batch_code, idx)` — `idx` lets us look up each cell's age label |

## 3. Findings that matter for the project

| Finding | Consequence |
|---|---|
| The batch discriminator on `mu` is trained, but its loss is **not** added to the VAE objective (`domin_loss` is computed and only logged) | Base scCobra has **no latent-level adversary**: batch removal comes from DSBN in the decoder + the contrastive loss. If scCobra-Age adds our GRL (gradient reversal layer) dataset adversary, part of any gain could come from the adversary, not the age head. **Run scCobra-Age with λ_adv = 0 as an ablation** |
| The VAE update *minimizes* batch classification of `x_rec` | The reconstruction is meant to keep batch identity (the decoder has the batch); this is not batch removal |
| The `scCobra()` wrapper builds the model and data itself | We cannot pass age labels through it. scCobra-Age needs its own wrapper |
| Progress-bar text (line 572) formats the wrong variables | Only visible with `verbose=True`; does not affect training |
| Projection branch (line 741) calls `VAE`, which is not defined | We do not use projection |

## 4. Plan for scCobra-Age (Dec 12 checkpoint)

1. `src/sccobra_age.py`: subclass `scCobra_model`; add `self.age_module = AgeModule(latent_dim=10, n_datasets=n_domain)`.
2. Copy `fit` and change only the VAE update:
   `vae_objective += age_module(mu, age[idx], age_mask[idx], dataset_idx=y, lambda_age, lambda_adv)["total"]`,
   and add the age module's parameters to the VAE optimizer.
3. Age labels per cell come from `donor_splits.csv`: `age_mask = (split == "train") & age_label_ok`.
4. Batch = dataset (same as for the other methods).
5. Reuse scCobra's `load_data` (same preprocessing as base scCobra), so the only difference between scCobra and scCobra-Age is the age module.
6. Train on Colab (GPU); CPU is too slow for 30,000 iterations.
