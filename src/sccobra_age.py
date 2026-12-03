"""scCobra-Age: scCobra + the shared age module (code_agent_handoff.md, section 6b; docs/sccobra_training_loop.md).

scCobra's own preprocessing (`scCobra.data.load_data`) and training loop are reused unchanged, except two lines in
the encoder/decoder (VAE) update:

| Change | Where |
|---|---|
| age module parameters added to the VAE optimizer | `SCCobraAge.fit_age` |
| `vae_objective += lambda_age * age_loss(mu)` (mu = encoder mean, 10 dims) | VAE update of `fit_age` |

Age module = the v2 design selected for scVI-Age (src/scvi_age.py): continuous age of all adult TRAIN donors,
linear head + L2, donor-balanced loss, one offset per dataset. No dataset adversary (base scCobra has none on the
latent space either; docs/sccobra_training_loop.md, section 3). Same label rules as scVI-Age (`scvi_age.age_labels`):
test donors, the external Gur data, Ji and Boothby never enter the age loss.

v2 (2026-12-02; v1 memorised donors: shuffled ages reached the same training age loss, 0.03, as real ages):

| Idea | Change | Parameter |
|---|---|---|
| 1. Age in the discriminator (auxiliary-classifier GAN) | a linear age head (+ dataset offsets) on the discriminator's shared 1,024 features. Discriminator update: learns age from REAL cells. VAE update: the RECONSTRUCTED cell must show the same age, so the decoder keeps age-related gene expression. | `lambda_dage` |
| 4. Against memorisation | donor-level loss (mean prediction per donor in the batch vs donor age, every donor counts once); Gaussian noise on z before the latent head; stronger L2 (0.1) | `donor_level`, `z_noise`, `head_l2` |
| Monitor | 20% of the age-training donors (fixed split) are held out of both age losses; their age loss is logged per epoch (`age_val_loss`, `dage_val_loss`). Memorisation = low train loss, high validation loss; shuffled ages should give validation loss >= 1 | `val_frac` |

With lambda_dage = 0, donor_level False, z_noise 0, val_frac 0, the v1 model is unchanged.

v3 (2026-12-03; v2 added no held-out age signal over its own lambda = 0 run, and scCobra kept only ~5% of the Gur
cell-type structure): `no_gan` removes the adversarial part. The discriminator and batch-discriminator updates are
skipped, and the VAE objective drops GAN_loss and the discriminator's batch_loss on reconstructions. What is left:
batch-conditional VAE (encoder + decoder with batch label) + contrastive loss (fixed momentum encoder) + KL +
reconstruction + age loss. v3 uses the v2 latent age settings (donor-level loss, z noise 0.5, L2 0.1, 20% validation
donors) with lambda_dage = 0.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import config
from .age_module import AgeModule
from .scvi_age import age_labels

SCCOBRA_SEED = 124   # scCobra's default seed (used by the scCobra baseline)
DISC_FEATURES = 1024  # width of scCobra's discriminator shared layer (Discrminator.dis_head)


def donor_age_loss(module: AgeModule, feats, target, mask, dataset_idx, donor_idx, noise: float = 0.0,
                   l2: bool = True):
    """Donor-level age loss: mean prediction of each donor's cells in the batch vs the donor's (standardised) age;
    each donor counts once. With a linear head, mean prediction = prediction of the donor's mean latent."""
    m = mask.bool().view(-1)
    if m.sum() == 0:
        return feats.sum() * 0.0
    f = feats[m]
    if noise > 0:
        f = f + noise * torch.randn_like(f)
    pred = module.predict_age(f, dataset_idx.view(-1)[m])
    _, inv = torch.unique(donor_idx.view(-1)[m], return_inverse=True)
    k = int(inv.max()) + 1
    n = torch.zeros(k, device=f.device).index_add_(0, inv, torch.ones_like(pred))
    p_mean = torch.zeros(k, device=f.device).index_add_(0, inv, pred) / n
    t_mean = torch.zeros(k, device=f.device).index_add_(0, inv, target.view(-1)[m].float()) / n
    loss = ((p_mean - t_mean) ** 2).mean()
    if l2 and module.head_l2 > 0:
        loss = loss + module.head_l2 * sum((p ** 2).sum() for nm, p in module.age_head.named_parameters()
                                           if nm.endswith("weight"))
    return loss


def _classes():
    if "Inf" not in np.__dict__:
        np.Inf = np.inf   # scCobra uses np.Inf, removed in numpy 2.0
    import torch_optimizer as optim
    from scCobra.function import kl_div, scCobra_model
    from tqdm import tqdm

    class SCCobraAge(scCobra_model):
        def __init__(self, input_dim, n_domain, lambda_age=0.0, head_l2=0.01, lambda_dage=0.0, donor_level=False,
                     z_noise=0.0, no_gan=False):
            super().__init__(input_dim, n_domain=n_domain)
            self.lambda_age = float(lambda_age)
            self.lambda_dage = float(lambda_dage)
            self.donor_level = bool(donor_level)
            self.z_noise = float(z_noise)
            self.no_gan = bool(no_gan)   # v3
            if self.no_gan and self.lambda_dage > 0:
                raise ValueError("no_gan needs lambda_dage = 0 (the discriminator age head lives on the discriminator)")
            self.age_module = AgeModule(self.z_dim, mode="regression", n_datasets=None,
                                        n_offset_datasets=n_domain, head="linear", head_l2=head_l2)
            # v2, idea 1: age head on the discriminator's shared features (created only when used, so v1 is unchanged)
            self.disc_age = (AgeModule(DISC_FEATURES, mode="regression", n_datasets=None, n_offset_datasets=n_domain,
                                       head="linear", head_l2=head_l2) if self.lambda_dage > 0 else None)

        def _latent_age_loss(self, mu, at, am, ds, aw, donor, train=True):
            if self.donor_level:
                return donor_age_loss(self.age_module, mu, at, am, ds, donor, noise=self.z_noise if train else 0.0,
                                      l2=train)
            return self.age_module.age_loss(mu, at, am, ds, aw)

        def fit_age(self, dataloader, age_target, age_mask, age_weight, lr=2e-4, max_iteration=30000, device="cpu",
                    early_stopping=None, donor_idx=None, val_mask=None):
            """scCobra_model.fit (scCobra commit 1ddd6a6) with the age loss added to the VAE update (v2: + the
            discriminator age head; validation donors only monitored)."""
            self.to(device)
            at, am, aw = (torch.as_tensor(v, dtype=torch.float32, device=device) for v in (age_target, age_mask, age_weight))
            dn = torch.as_tensor(np.zeros(len(at)) if donor_idx is None else donor_idx, device=device).long()
            vm = torch.as_tensor(np.zeros(len(at)) if val_mask is None else val_mask, dtype=torch.float32, device=device)
            vae_optim = optim.AdaBelief(list(self.encoder.parameters()) + list(self.decoder.parameters())
                                        + list(self.age_module.parameters()),          # <- scCobra-Age
                                        lr=lr, betas=(0.5, 0.999), eps=1e-12)
            disc_params = list(self.discriminator.parameters()) + (
                list(self.disc_age.parameters()) if self.disc_age is not None else [])  # <- v2, idea 1
            disc_optim = optim.AdaBelief(disc_params, lr=lr, betas=(0.5, 0.999), eps=1e-12)
            batch_disc_optim = optim.AdaBelief(self.batch_discriminator.parameters(), lr=lr, betas=(0.5, 0.999),
                                               eps=1e-12)
            n_epoch = int(np.ceil(max_iteration / len(dataloader)))
            history = []
            for epoch in tqdm(range(n_epoch), total=n_epoch, desc="Epochs", disable=True):
                epoch_loss = defaultdict(float)
                vcount = defaultdict(int)   # validation losses: averaged over batches that contain held-out donors
                for i, (x, y, idx) in enumerate(dataloader):
                    real_data, batch_label = x.float().to(device), y.long().to(device)
                    idx = torch.as_tensor(idx, device=device).long()
                    if self.no_gan:   # v3: no discriminator, no batch discriminator
                        domin_loss = torch.zeros((), device=device)
                    else:
                        domin_loss = self._disc_steps(real_data, batch_label, idx, at, am, dn, vm, disc_optim, batch_disc_optim,
                                                      device, epoch_loss, vcount)
                    # 3. VAE update (+ age loss)
                    vae_optim.zero_grad()
                    self.update_fixed_encoder()
                    q, mu, sigma = self.encoder(real_data)
                    rec_data = self.decoder(q, batch_label)
                    KLD = kl_div(mu, sigma)
                    if self.no_gan:   # v3
                        GAN_loss = torch.zeros((), device=device)
                        batch_loss = torch.zeros((), device=device)
                    else:
                        rec_disc_out, rec_batch_out = self.discriminator(rec_data)
                        GAN_loss = -torch.mean(rec_disc_out)
                        batch_loss = F.cross_entropy(rec_batch_out, batch_label)
                    _, real_mu, _ = self.fixed_encoder(real_data)
                    _, rec_mu, _ = self.fixed_encoder(rec_data)
                    contrastive_loss_ = self.contrastive_loss(real_mu, rec_mu) + self.contrastive_loss(rec_mu, real_mu)
                    rec_loss = F.binary_cross_entropy(rec_data, real_data) * real_data.size(-1)
                    age_loss = self._latent_age_loss(mu, at[idx], am[idx], batch_label, aw[idx], dn[idx])  # <- scCobra-Age
                    vae_objective = (contrastive_loss_ + 0.5 * KLD + GAN_loss + rec_loss + batch_loss
                                     + self.lambda_age * age_loss)                                  # <- scCobra-Age
                    if self.disc_age is not None:   # v2, idea 1: the RECONSTRUCTED cell must show the donor's age
                        dage = donor_age_loss(self.disc_age, self.discriminator.dis_head(rec_data), at[idx], am[idx],
                                              batch_label, dn[idx], l2=False)
                        vae_objective = vae_objective + self.lambda_dage * dage
                        epoch_loss["dage_rec_loss"] += dage.item()
                    vae_objective.backward()
                    vae_optim.step()
                    if val_mask is not None and vm[idx].sum() > 0:   # monitor only: held-out age-training donors
                        with torch.no_grad():
                            epoch_loss["age_val_loss"] += self._latent_age_loss(
                                mu, at[idx], vm[idx], batch_label, aw[idx], dn[idx], train=False).item()
                        vcount["age_val_loss"] += 1
                    for k, v in {"contrastive_loss": contrastive_loss_, "KLD": KLD * 0.5, "GAN_loss": GAN_loss,
                                 "rec_loss": rec_loss, "batch_loss": batch_loss, "domin_loss": domin_loss,
                                 "age_loss": age_loss}.items():
                        epoch_loss[k] += v.item()
                epoch_loss = {k: v / max(vcount[k], 1) if k in vcount else v / (i + 1) for k, v in epoch_loss.items()}
                history.append(epoch_loss)
                if early_stopping is not None:   # monitored (validation) losses do not drive early stopping
                    early_stopping(sum(v for k, v in epoch_loss.items() if "val" not in k), self)
                    if early_stopping.early_stop:
                        break
            return pd.DataFrame(history)

        def _disc_steps(self, real_data, batch_label, idx, at, am, dn, vm, disc_optim, batch_disc_optim, device,
                        epoch_loss, vcount):
            """Steps 1-2 of scCobra's loop (discriminator + batch discriminator), unchanged from v2."""
            # 1. discriminator update (unchanged)
            disc_optim.zero_grad()
            q, mu, sigma = self.encoder(real_data)
            rec_data = self.decoder(q, batch_label)
            real_disc_out, real_batch_out = self.discriminator(real_data)
            rec_disc_out, rec_batch_out = self.discriminator(rec_data.detach())
            disc_loss = torch.mean(rec_disc_out) - torch.mean(real_disc_out)
            gradient_penalty = self.compute_gradient_penalty(self.discriminator, real_data, rec_data, device=device)
            batch_loss = (F.cross_entropy(real_batch_out, batch_label) + F.cross_entropy(rec_batch_out, batch_label)) / 2
            disc_objective = disc_loss + gradient_penalty + batch_loss
            if self.disc_age is not None:   # v2, idea 1: the discriminator learns age from REAL cells
                real_feat = self.discriminator.dis_head(real_data)
                dage_real = donor_age_loss(self.disc_age, real_feat, at[idx], am[idx], batch_label, dn[idx])
                disc_objective = disc_objective + self.lambda_dage * dage_real
                epoch_loss["dage_disc_loss"] += dage_real.item()
                if vm[idx].sum() > 0:
                    with torch.no_grad():
                        epoch_loss["dage_val_loss"] += donor_age_loss(
                            self.disc_age, real_feat, at[idx], vm[idx], batch_label, dn[idx], l2=False).item()
                    vcount["dage_val_loss"] += 1
            disc_objective.backward()
            disc_optim.step()
            # 2. batch discriminator update (unchanged; its loss is not used by the VAE, as in scCobra)
            batch_disc_optim.zero_grad()
            q, mu, sigma = self.encoder(real_data)
            domin_loss = self.domain_loss(self.batch_discriminator(mu), batch_label)
            domin_loss.backward()
            batch_disc_optim.step()
            return domin_loss

    return SCCobraAge


def run_sccobra_age(adata, lambda_age: float, shuffle: bool = False, seed: int = 0, smoke: bool = False,
                    max_iteration: int = 30000, device: str | None = None, num_workers: int = 2,
                    checkpoint: str | None = None, no_gan: bool = False, lambda_dage: float = 0.0, donor_level: bool = False,
                    z_noise: float = 0.0, head_l2: float = 0.01, val_frac: float = 0.0):
    """Train scCobra-Age on `adata` (raw counts in X, batch = dataset), scCobra's preprocessing and settings.
    seed = offset added to scCobra's default seed (124). checkpoint: file for scCobra's early stopping, which reloads the
    best model when it stops (as in the scCobra baseline, which writes it to its output folder).
    Returns (latent in adata order, info)."""
    import os
    import tempfile
    SCCobraAge = _classes()
    from scCobra.data import load_data
    from scCobra.logger import create_logger
    from scCobra.net.utils import EarlyStopping
    s = SCCOBRA_SEED + seed
    np.random.seed(s)
    torch.manual_seed(s)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    a = adata.copy()
    a.obs["batch"] = a.obs["dataset"].astype(str).astype("category")
    proc, trainloader, testloader = load_data(
        a, None, join="inner", profile="RNA", target_sum=None, n_top_features=list(a.var_names), batch_size=64,
        chunk_size=20000, min_features=0, min_cells=0, fraction=None, n_obs=None, processed=False, use_layer="X",
        backed=False, batch_name="batch", batch_key="batch", keep_mt=False, log=create_logger("scCobra-Age"),
        num_workers=0 if smoke else num_workers)
    target, mask, weight = age_labels(proc.obs, shuffle=shuffle, seed=config.SEED + seed, mode="regression",
                                      balanced=True)
    donor_keys = proc.obs["donor_key"].astype(str).values
    donor_idx = pd.factorize(donor_keys)[0]
    val_mask = None
    if val_frac > 0:   # fixed split (same for every seed and setting): held-out age-training donors, monitor only
        labelled = np.array(sorted(set(donor_keys[mask > 0])))
        val = np.random.default_rng(config.SEED).choice(labelled, int(round(val_frac * len(labelled))), replace=False)
        val_mask = (mask > 0) & np.isin(donor_keys, val)
        mask = np.where(val_mask, 0.0, mask)
        val_mask = val_mask.astype(float)
    model = SCCobraAge(proc.shape[1], n_domain=len(proc.obs["batch"].cat.categories), lambda_age=lambda_age,
                       head_l2=head_l2, lambda_dage=lambda_dage, donor_level=donor_level, z_noise=z_noise,
                       no_gan=no_gan)
    hist = model.fit_age(trainloader, target, mask, weight, lr=2e-4, max_iteration=20 if smoke else max_iteration,
                         device=device, early_stopping=EarlyStopping(patience=10, checkpoint_file=checkpoint or os.path.join(
                             tempfile.mkdtemp(prefix="sccobra_age_"), "model.pt")),
                         donor_idx=donor_idx, val_mask=val_mask)
    z = model.encodeBatch(testloader, device=device, eval=True)
    emb = pd.DataFrame(z, index=proc.obs_names).reindex(adata.obs_names)
    assert emb.notna().all().all(), "scCobra-Age dropped cells"
    info = {"lambda_age": lambda_age, "no_gan": no_gan, "lambda_dage": lambda_dage, "donor_level": donor_level, "z_noise": z_noise,
            "head_l2": head_l2, "val_frac": val_frac,
            "n_val_donors": 0 if val_mask is None else int(len(set(donor_keys[val_mask > 0]))),
            "val_losses_by_epoch": {k: [round(float(v), 4) for v in hist[k]] for k in hist.columns if "val" in k},
            "shuffle": shuffle, "seed": s, "n_cells_age_loss": int(mask.sum()),
            "n_donors_age_loss": int(proc.obs.loc[mask > 0, "donor_key"].nunique()), "epochs": len(hist),
            "age_loss_last": float(hist["age_loss"].iloc[-1]) if len(hist) else None, "device": device,
            "losses_last_epoch": {k: round(float(v), 4) for k, v in hist.iloc[-1].items()} if len(hist) else {}}
    return emb.values, info
