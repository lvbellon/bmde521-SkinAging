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


def _classes():
    if "Inf" not in np.__dict__:
        np.Inf = np.inf   # scCobra uses np.Inf, removed in numpy 2.0
    import torch_optimizer as optim
    from scCobra.function import kl_div, scCobra_model
    from tqdm import tqdm

    class SCCobraAge(scCobra_model):
        def __init__(self, input_dim, n_domain, lambda_age=0.0, head_l2=0.01):
            super().__init__(input_dim, n_domain=n_domain)
            self.lambda_age = float(lambda_age)
            self.age_module = AgeModule(self.z_dim, mode="regression", n_datasets=None,
                                        n_offset_datasets=n_domain, head="linear", head_l2=head_l2)

        def fit_age(self, dataloader, age_target, age_mask, age_weight, lr=2e-4, max_iteration=30000, device="cpu",
                    early_stopping=None):
            """scCobra_model.fit (scCobra commit 1ddd6a6) with the age loss added to the VAE update."""
            self.to(device)
            at, am, aw = (torch.as_tensor(v, dtype=torch.float32, device=device) for v in (age_target, age_mask, age_weight))
            vae_optim = optim.AdaBelief(list(self.encoder.parameters()) + list(self.decoder.parameters())
                                        + list(self.age_module.parameters()),          # <- scCobra-Age
                                        lr=lr, betas=(0.5, 0.999), eps=1e-12)
            disc_optim = optim.AdaBelief(self.discriminator.parameters(), lr=lr, betas=(0.5, 0.999), eps=1e-12)
            batch_disc_optim = optim.AdaBelief(self.batch_discriminator.parameters(), lr=lr, betas=(0.5, 0.999),
                                               eps=1e-12)
            n_epoch = int(np.ceil(max_iteration / len(dataloader)))
            history = []
            for epoch in tqdm(range(n_epoch), total=n_epoch, desc="Epochs", disable=True):
                epoch_loss = defaultdict(float)
                for i, (x, y, idx) in enumerate(dataloader):
                    real_data, batch_label = x.float().to(device), y.long().to(device)
                    idx = torch.as_tensor(idx, device=device).long()
                    # 1. discriminator update (unchanged)
                    disc_optim.zero_grad()
                    q, mu, sigma = self.encoder(real_data)
                    rec_data = self.decoder(q, batch_label)
                    real_disc_out, real_batch_out = self.discriminator(real_data)
                    rec_disc_out, rec_batch_out = self.discriminator(rec_data.detach())
                    disc_loss = torch.mean(rec_disc_out) - torch.mean(real_disc_out)
                    gradient_penalty = self.compute_gradient_penalty(self.discriminator, real_data, rec_data, device=device)
                    batch_loss = (F.cross_entropy(real_batch_out, batch_label) + F.cross_entropy(rec_batch_out, batch_label)) / 2
                    (disc_loss + gradient_penalty + batch_loss).backward()
                    disc_optim.step()
                    # 2. batch discriminator update (unchanged; its loss is not used by the VAE, as in scCobra)
                    batch_disc_optim.zero_grad()
                    q, mu, sigma = self.encoder(real_data)
                    domin_loss = self.domain_loss(self.batch_discriminator(mu), batch_label)
                    domin_loss.backward()
                    batch_disc_optim.step()
                    # 3. VAE update (+ age loss)
                    vae_optim.zero_grad()
                    self.update_fixed_encoder()
                    q, mu, sigma = self.encoder(real_data)
                    rec_data = self.decoder(q, batch_label)
                    KLD = kl_div(mu, sigma)
                    rec_disc_out, rec_batch_out = self.discriminator(rec_data)
                    GAN_loss = -torch.mean(rec_disc_out)
                    batch_loss = F.cross_entropy(rec_batch_out, batch_label)
                    _, real_mu, _ = self.fixed_encoder(real_data)
                    _, rec_mu, _ = self.fixed_encoder(rec_data)
                    contrastive_loss_ = self.contrastive_loss(real_mu, rec_mu) + self.contrastive_loss(rec_mu, real_mu)
                    rec_loss = F.binary_cross_entropy(rec_data, real_data) * real_data.size(-1)
                    age_loss = self.age_module.age_loss(mu, at[idx], am[idx], batch_label, aw[idx])   # <- scCobra-Age
                    vae_objective = (contrastive_loss_ + 0.5 * KLD + GAN_loss + rec_loss + batch_loss
                                     + self.lambda_age * age_loss)                                  # <- scCobra-Age
                    vae_objective.backward()
                    vae_optim.step()
                    for k, v in {"contrastive_loss": contrastive_loss_, "KLD": KLD * 0.5, "GAN_loss": GAN_loss,
                                 "rec_loss": rec_loss, "batch_loss": batch_loss, "domin_loss": domin_loss,
                                 "age_loss": age_loss}.items():
                        epoch_loss[k] += v.item()
                epoch_loss = {k: v / (i + 1) for k, v in epoch_loss.items()}
                history.append(epoch_loss)
                if early_stopping is not None:
                    early_stopping(sum(epoch_loss.values()), self)
                    if early_stopping.early_stop:
                        break
            return pd.DataFrame(history)

    return SCCobraAge


def run_sccobra_age(adata, lambda_age: float, shuffle: bool = False, seed: int = 0, smoke: bool = False,
                    max_iteration: int = 30000, device: str | None = None, num_workers: int = 2,
                    checkpoint: str | None = None):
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
    model = SCCobraAge(proc.shape[1], n_domain=len(proc.obs["batch"].cat.categories), lambda_age=lambda_age)
    hist = model.fit_age(trainloader, target, mask, weight, lr=2e-4, max_iteration=20 if smoke else max_iteration,
                         device=device, early_stopping=EarlyStopping(patience=10, checkpoint_file=checkpoint or os.path.join(
                             tempfile.mkdtemp(prefix="sccobra_age_"), "model.pt")))
    z = model.encodeBatch(testloader, device=device, eval=True)
    emb = pd.DataFrame(z, index=proc.obs_names).reindex(adata.obs_names)
    assert emb.notna().all().all(), "scCobra-Age dropped cells"
    info = {"lambda_age": lambda_age, "shuffle": shuffle, "seed": s, "n_cells_age_loss": int(mask.sum()),
            "n_donors_age_loss": int(proc.obs.loc[mask > 0, "donor_key"].nunique()), "epochs": len(hist),
            "age_loss_last": float(hist["age_loss"].iloc[-1]) if len(hist) else None, "device": device,
            "losses_last_epoch": {k: round(float(v), 4) for k, v in hist.iloc[-1].items()} if len(hist) else {}}
    return emb.values, info
