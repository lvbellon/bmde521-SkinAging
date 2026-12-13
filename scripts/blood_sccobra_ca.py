"""Amendment 17 (pre-registered 2026-12-11, docs/amendment16_17_preregistration.md): scCobra-CA, a latent dataset
adversary conditioned on age group (CDAN, Long et al. 2018), on the Amendment 15 "strong" subsamples.
Gate (17.1) opened on 2026-12-11: comparison 2 of Amendment 15 had a CI below 0 for scVI and base scCobra (men).

| Arm (17.2) | Change from base scCobra (src/sccobra_age wrapper, lambda_age = 0, same preprocessing and seed) |
|---|---|
| scCobra (base) | Amendment 15 embedding, not retrained |
| scCobra-adv | + dataset discriminator on mu (10 -> 16 -> datasets) through a gradient reversal layer, lambda_adv = 1. Uses no age, so one run per draw |
| scCobra-CA | same, discriminator input = mu (x) one-hot age group (20 dims); test-fold cells stay out of the adversarial loss; one run per fold |
| scCobra-CA, shuffled | age groups permuted among training-fold people within dataset x sex |
Run (skin-main env, from the repo root):
  python scripts/blood_sccobra_ca.py embed [--draws 0 1 2 3 4] [--arms adv ca ca_shuffled] [--smoke]
  python scripts/blood_sccobra_ca.py score
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blood_confounding as bc  # noqa: E402

from src import config  # noqa: E402

EMB17 = bc.CONF / "emb_a17"
LAMBDA_ADV = 1.0
FOLD_LIMIT_S = 3600      # 17.5: a fold over 1 h drops the method


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grl(x, lam=1.0):
    return _GRL.apply(x, lam)


def cdan_features(mu, age_onehot):
    """Outer product of the latent mean and the one-hot age group, flattened (CDAN multilinear map)."""
    return torch.bmm(mu.unsqueeze(2), age_onehot.unsqueeze(1)).flatten(1)


def _model_class():
    from src.sccobra_age import _classes
    SCCobraAge = _classes()
    import torch_optimizer as optim
    from scCobra.function import kl_div

    class SCCobraCA(SCCobraAge):
        """base scCobra loop (SCCobraAge with lambda_age = 0) + a GRL dataset adversary on the latent mean."""

        def __init__(self, input_dim, n_domain, conditional):
            super().__init__(input_dim, n_domain=n_domain, lambda_age=0.0)
            self.conditional = conditional
            d_in = self.z_dim * (2 if conditional else 1)
            self.adv = nn.Sequential(nn.Linear(d_in, 16), nn.ReLU(), nn.Linear(16, n_domain))

        def fit_ca(self, dataloader, age_onehot, adv_mask, lr=2e-4, max_iteration=30000, device="cpu",
                   early_stopping=None):
            self.to(device)
            oh = torch.as_tensor(age_onehot, dtype=torch.float32, device=device)
            am = torch.as_tensor(adv_mask, dtype=torch.bool, device=device)
            vae_optim = optim.AdaBelief(list(self.encoder.parameters()) + list(self.decoder.parameters())
                                        + list(self.adv.parameters()), lr=lr, betas=(0.5, 0.999), eps=1e-12)
            disc_optim = optim.AdaBelief(self.discriminator.parameters(), lr=lr, betas=(0.5, 0.999), eps=1e-12)
            batch_disc_optim = optim.AdaBelief(self.batch_discriminator.parameters(), lr=lr, betas=(0.5, 0.999),
                                               eps=1e-12)
            n_epoch = int(np.ceil(max_iteration / len(dataloader)))
            history = []
            for epoch in range(n_epoch):
                el = {}
                for i, (x, y, idx) in enumerate(dataloader):
                    real, lab = x.float().to(device), y.long().to(device)
                    idx = torch.as_tensor(idx, device=device).long()
                    domin_loss = self._disc_steps(real, lab, idx, None, None, None, None,   # no age heads
                                                  disc_optim, batch_disc_optim, device, {}, {})
                    vae_optim.zero_grad()
                    self.update_fixed_encoder()
                    q, mu, sigma = self.encoder(real)
                    rec = self.decoder(q, lab)
                    KLD = kl_div(mu, sigma)
                    rec_disc_out, rec_batch_out = self.discriminator(rec)
                    GAN_loss = -torch.mean(rec_disc_out)
                    batch_loss = F.cross_entropy(rec_batch_out, lab)
                    _, real_mu, _ = self.fixed_encoder(real)
                    _, rec_mu, _ = self.fixed_encoder(rec)
                    contrastive = self.contrastive_loss(real_mu, rec_mu) + self.contrastive_loss(rec_mu, real_mu)
                    rec_loss = F.binary_cross_entropy(rec, real) * real.size(-1)
                    m = am[idx]
                    if m.any():
                        f = cdan_features(mu[m], oh[idx][m]) if self.conditional else mu[m]
                        adv_loss = F.cross_entropy(self.adv(grl(f, 1.0)), lab[m])
                    else:
                        adv_loss = mu.sum() * 0.0
                    obj = contrastive + 0.5 * KLD + GAN_loss + rec_loss + batch_loss + LAMBDA_ADV * adv_loss
                    obj.backward()
                    vae_optim.step()
                    for k, v in {"contrastive_loss": contrastive, "KLD": 0.5 * KLD, "GAN_loss": GAN_loss,
                                 "rec_loss": rec_loss, "batch_loss": batch_loss, "domin_loss": domin_loss,
                                 "adv_loss": adv_loss}.items():
                        el[k] = el.get(k, 0.0) + float(v.item())
                el = {k: v / (i + 1) for k, v in el.items()}
                history.append(el)
                if early_stopping is not None:
                    # same stopping signal as base scCobra: the sum of its own losses (the adversary is not in it,
                    # because its reversed-gradient loss rises when mixing improves)
                    early_stopping(sum(v for k, v in el.items() if k != "adv_loss"), self)
                    if early_stopping.early_stop:
                        break
            return pd.DataFrame(history)

    return SCCobraCA


def run_ca(a, conditional, age_group=None, adv_mask=None, smoke=False):
    """a: raw counts, obs person/dataset. age_group: per-cell 'young'/'old'/'' (unknown). Returns (z, info)."""
    import os
    import tempfile

    from scCobra.data import load_data
    from scCobra.logger import create_logger
    from scCobra.net.utils import EarlyStopping

    from src.sccobra_age import SCCOBRA_SEED
    SCCobraCA = _model_class()
    np.random.seed(SCCOBRA_SEED)
    torch.manual_seed(SCCOBRA_SEED)
    b = a.copy()
    b.obs["batch"] = b.obs["dataset"].astype(str).astype("category")
    b.obs["age_cell"] = age_group if age_group is not None else ""
    b.obs["adv_cell"] = adv_mask if adv_mask is not None else True
    keep = ~b.var_names.str.startswith(("ERCC", "MT-", "mt-"))   # as for base scCobra in Amendment 15
    b = b[:, keep].copy()
    proc, trainloader, testloader = load_data(
        b, None, join="inner", profile="RNA", target_sum=None, n_top_features=list(b.var_names), batch_size=64,
        chunk_size=20000, min_features=0, min_cells=0, fraction=None, n_obs=None, processed=False, use_layer="X",
        backed=False, batch_name="batch", batch_key="batch", keep_mt=False, log=create_logger("scCobra-CA"),
        num_workers=0 if smoke else 2)
    g = proc.obs["age_cell"].astype(str).values
    onehot = np.stack([g == "young", g == "old"], 1).astype(np.float32)
    amask = proc.obs["adv_cell"].astype(bool).values
    if conditional:
        assert (onehot[amask].sum(1) == 1).all(), "every adversarial cell needs a known age group"
    model = SCCobraCA(proc.shape[1], n_domain=len(proc.obs["batch"].cat.categories), conditional=conditional)
    t0 = time.time()
    hist = model.fit_ca(trainloader, onehot, amask, max_iteration=20 if smoke else 30000, device="cpu",
                        early_stopping=EarlyStopping(patience=10, checkpoint_file=os.path.join(
                            tempfile.mkdtemp(prefix="sccobra_ca_"), "model.pt")))
    z = model.encodeBatch(testloader, device="cpu", eval=True)
    emb = pd.DataFrame(z, index=proc.obs_names).reindex(a.obs_names)
    assert emb.notna().all().all(), "scCobra-CA dropped cells"
    info = {"conditional": conditional, "lambda_adv": LAMBDA_ADV, "epochs": len(hist), "seconds": time.time() - t0,
            "adv_cells": int(amask.sum()), "losses_last_epoch": {k: round(float(v), 4) for k, v in hist.iloc[-1].items()}}
    return emb.values, info


def fold_ages(p, fold, shuffle):
    """Per-person age group known to the model: training-fold people only ('' for test-fold people).
    shuffle: permuted among training-fold people within dataset x sex (seed 0)."""
    tr = p[p.r0 != fold].copy()
    if shuffle:
        rng = np.random.default_rng(config.SEED + fold)
        for _, ix in tr.groupby(["dataset", "sex"]).groups.items():
            tr.loc[ix, "age_group"] = rng.permutation(tr.loc[ix, "age_group"].values)
    out = pd.Series("", index=p.person.astype(str).values)
    out[tr.person.astype(str).values] = tr.age_group.values
    return out


def embed(draws, arms, smoke=False):
    for dr in draws:
        t = bc.tag("strong", dr)
        d = EMB17 / (t + ("_smoke" if smoke else ""))
        d.mkdir(parents=True, exist_ok=True)
        for f in ("obs_names.npy", "obs.csv"):
            if not (d / f).exists():
                (d / f).write_bytes((bc.EMB / t / f).read_bytes())
        a, p = bc.load_subsample(t, smoke)
        assert smoke or (np.load(d / "obs_names.npy", allow_pickle=True).astype(str)
                         == a.obs_names.values.astype(str)).all()
        jobs = []
        if "adv" in arms:
            jobs.append(("sccobra_adv", False, None))
        for fold in range(1 if smoke else bc.FOLDS):
            for arm, shuf in (("ca", False), ("ca_shuffled", True)):
                if arm in arms:
                    jobs.append((f"sccobra_{arm}_f{fold}", True, (fold, shuf)))
        for name, cond, fs in jobs:
            if bc.done(d, name):
                continue
            if cond:
                ages = fold_ages(p, *fs)
                age_cell = a.obs.person.astype(str).map(ages).values
                z, info = run_ca(a, True, age_cell, age_cell != "", smoke)
            else:
                z, info = run_ca(a, False, None, None, smoke)
            bc.save(d, name, z, info)
            bc.log(t, name, round(info["seconds"]), "s, epochs", info["epochs"])
            if info["seconds"] > FOLD_LIMIT_S and not smoke:
                (EMB17 / "DROPPED.json").write_text(json.dumps({"reason": "fold over 1 h (17.5)", "run": f"{t}/{name}",
                                                               "seconds": info["seconds"]}))
                raise SystemExit(f"scCobra-CA dropped (17.5): {t}/{name} took {info['seconds']:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["embed", "score"])
    ap.add_argument("--draws", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--arms", nargs="+", default=["adv", "ca", "ca_shuffled"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.step == "embed":
        embed(args.draws, args.arms, args.smoke)
    else:
        raise SystemExit("score step: written once the embeddings exist")
