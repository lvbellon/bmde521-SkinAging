"""scVI-Age: scVI + the shared age module (code_agent_handoff.md, section 6b).

    cells ──► scVI encoder ──► z (mean of q(z|x)) ─┬──► scVI decoder (dataset as covariate) → ELBO
                                                   ├──► age head + per-dataset offset       → λ_age · age loss
                                                   └──► GRL ─► dataset classifier           → λ_adv · adversary loss

| Rule (section 6c) | Where |
|---|---|
| Age labels only from TRAIN donors with a usable young/old label (`age_label_ok`, split == "train") | `age_labels` |
| Test donors, middle-aged (40-59), pediatric, masked datasets (Ji, Boothby) and the external Gur data never enter the age loss | `age_labels` (mask = 0) |
| Within-dataset age only: per-dataset offset in the age head | `AgeModule(n_offset_datasets=...)` |
| Shuffled-age ablation: donor labels permuted inside each dataset, model unchanged | `age_labels(shuffle=True)` |

Training settings are those of the scVI baseline (src/gpu_baselines.run_scvi): 10 latent dims, 2 layers, negative
binomial, batch size 512, early stopping, Apple GPU when available.
"""
from __future__ import annotations

import anndata as ad_lib
import numpy as np
import pandas as pd
import torch

from . import config
from . import distill
from .age_module import AgeModule

AGE_TARGET, AGE_MASK, AGE_WEIGHT, AGE_PERSON = "age_target", "age_mask", "age_weight", "age_person"
SEX_TARGET, SEX_MASK, SEX_WEIGHT = "sex_target", "sex_mask", "sex_weight"   # Amendment 18: second protected head
GUR_DATASET = "Gur_2022_external"
DIST_TARGET, DIST_MASK, DIST_WEIGHT, DIST_GROUP = "dist_target", "dist_mask", "dist_weight", "dist_group"
DIST_COLS = [f"dist_t{i}" for i in range(distill.K)]


def person_codes(obs: pd.DataFrame) -> np.ndarray:
    """Integer code of the person (donor_key) of every cell, as float32 for an scvi-tools numerical field (v3)."""
    return pd.factorize(obs["donor_key"].astype(str))[0].astype(np.float32)


def age_labels(obs: pd.DataFrame, shuffle: bool = False, seed: int = config.SEED, mode: str = "classification",
               balanced: bool = False, center_dataset: bool = False,
               target: str = "age") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(age_target, age_mask, age_weight) per cell; mask 1 only for cells the age loss may use (TRAIN donors).

    classification (v1): target 1 = old, 0 = young; donors with a usable young/old label (`age_label_ok`).
    regression (v2): target = donor age in years, standardised over the labelled donors; every adult (>= 18) TRAIN
        donor with a known age, including 40-59-year-olds.
    balanced (v2): weight = 1 / (labelled cells of the donor), rescaled to mean 1, so each donor counts equally.
    shuffle: donor targets permuted inside each dataset (same donors, same values per dataset).
    center_dataset (v3): subtract the mean target of each dataset's labelled donors (after any shuffle), so only
        within-dataset age differences remain.
    Never used: test donors, the external Gur data, pediatric donors, masked datasets (Ji, Boothby).
    target "sex" (Amendment 18): same rules, target = 1 for men, 0 for women (people with recorded sex only), mode
        regression (standardised over the labelled people). Gur rows are excluded explicitly, whatever their split."""
    base = ((obs["split"].astype(str) == "train")
            & ~obs["dataset"].astype(str).isin(config.AGE_LABEL_EXCLUDED_DATASETS)
            & (obs["dataset"].astype(str) != GUR_DATASET)).values
    if target == "sex":
        if mode != "regression":
            raise ValueError("the sex target uses the v2 regression setting")
        sx = obs["sex"].astype(str)
        ok = base & sx.isin(["female", "male"]).values
        value = (sx == "male").astype(float)
    elif target != "age":
        raise ValueError(target)
    elif mode == "classification":
        grp = obs["age_group"].astype(str)
        ok = base & (obs["age_label_ok"].astype(bool) & grp.isin(["young", "old"])).values
        value = (grp == "old").astype(float)
    elif mode == "regression":
        age = obs["age_used"].astype(float)
        ok = base & (age >= config.ADULT_MIN).values & np.isfinite(age.values)
        value = age
    else:
        raise ValueError(mode)
    donors = obs.loc[ok].assign(v=value[ok]).drop_duplicates("donor_key").set_index("donor_key")
    donor_v = donors["v"].astype(float)
    if mode == "regression":
        donor_v = (donor_v - donor_v.mean()) / donor_v.std()
    if shuffle:   # permute donor targets inside each dataset
        rng = np.random.default_rng(seed)
        ds = donors["dataset"].astype(str)
        new = {}
        for d in ds.unique():
            keys = ds.index[ds == d]
            new.update(dict(zip(keys, rng.permutation(donor_v[keys].values))))
        donor_v = pd.Series(new)
    if center_dataset:
        ds = donors["dataset"].astype(str).reindex(donor_v.index)
        donor_v = donor_v - donor_v.groupby(ds).transform("mean")
    target = obs["donor_key"].astype(str).map(donor_v).astype(float).fillna(0.0).values
    target = np.where(ok, target, 0.0)
    weight = np.ones(len(obs))
    if balanced:
        n = obs.loc[ok, "donor_key"].astype(str).value_counts()
        weight = np.where(ok, 1.0 / obs["donor_key"].astype(str).map(n).fillna(1).astype(float).values, 0.0)
        weight = weight / weight[ok].mean()
    return target.astype(np.float32), ok.astype(np.float32), np.where(ok, weight, 0.0).astype(np.float32)


def _classes():
    """Built lazily so importing this file does not require scvi-tools."""
    from scvi import REGISTRY_KEYS
    from scvi.data import AnnDataManager
    from scvi.data.fields import (CategoricalJointObsField, CategoricalObsField, LayerField, NumericalJointObsField,
                                  NumericalObsField)
    from scvi.model import SCVI
    from scvi.module import VAE

    class AgeVAE(VAE):
        def __init__(self, n_input: int, n_batch: int = 0, *, lambda_age: float = 0.0, lambda_adv: float = 0.0,
                     age_mode: str = "classification", age_head: str = "mlp", head_l2: float = 0.0,
                     ridge_alpha: float = 0.1, pool_person: bool = False, mixup_sigma: float = 0.0,
                     lambda_distill: float = 0.0, n_distill_groups: int = 0, lambda_sex: float = 0.0, **kwargs):
            super().__init__(n_input, n_batch=n_batch, **kwargs)
            self.lambda_age, self.lambda_adv = float(lambda_age), float(lambda_adv)
            self.mixup_sigma, self.lambda_distill = float(mixup_sigma), float(lambda_distill)
            self.distill_head = (distill.DistillHead(self.n_latent, n_distill_groups)
                                 if self.lambda_distill > 0 else None)
            self.age_module = AgeModule(self.n_latent, mode=age_mode,
                                        n_datasets=n_batch if lambda_adv > 0 else None,
                                        n_offset_datasets=n_batch, head=age_head, head_l2=head_l2,
                                        ridge_alpha=ridge_alpha, pool_person=pool_person)
            # Amendment 18 (scVI-Multi): a second head, identical in form, for sex. Created only when used, so every
            # earlier model (and its random initialisation) is unchanged.
            self.lambda_sex = float(lambda_sex)
            self.sex_module = (AgeModule(self.n_latent, mode="regression", n_datasets=None, n_offset_datasets=n_batch,
                                         head=age_head, head_l2=head_l2) if self.lambda_sex > 0 else None)

        def loss(self, tensors, inference_outputs, generative_outputs, kl_weight=1.0):
            lo = super().loss(tensors, inference_outputs, generative_outputs, kl_weight=kl_weight)
            z = inference_outputs["qz"].loc
            batch = tensors[REGISTRY_KEYS.BATCH_KEY]
            out = self.age_module(z, tensors[AGE_TARGET], tensors[AGE_MASK], batch,
                                  lambda_age=0.0 if self.mixup_sigma > 0 else self.lambda_age,
                                  lambda_adv=self.lambda_adv, age_weight=tensors[AGE_WEIGHT],
                                  person=tensors.get(AGE_PERSON))
            extra = out["total"]
            age_loss = out["age_loss"]
            if self.mixup_sigma > 0 and self.lambda_age > 0:
                age_loss = self._mixup_age_loss(tensors, batch)
                extra = extra + self.lambda_age * age_loss
            if self.distill_head is not None:
                d_loss = self.distill_head(z, tensors[DIST_TARGET], tensors[DIST_MASK], tensors[DIST_WEIGHT],
                                           tensors[DIST_GROUP])
                extra = extra + self.lambda_distill * d_loss
                lo.extra_metrics["distill_loss"] = d_loss.detach()
            if self.sex_module is not None:
                sex_loss = self.sex_module.age_loss(z, tensors[SEX_TARGET], tensors[SEX_MASK], batch,
                                                    tensors[SEX_WEIGHT])
                extra = extra + self.lambda_sex * sex_loss
                lo.extra_metrics["sex_loss"] = sex_loss.detach()
            lo.loss = lo.loss + extra
            lo.extra_metrics.update({"age_loss": age_loss.detach(), "adv_loss": out["adv_loss"].detach()})
            return lo

        def _mixup_age_loss(self, tensors, batch):
            """v2m (C-Mixup on the INPUT, Yao et al. 2022): each labelled cell is mixed with a labelled cell of ANOTHER
            person of the same dataset, partner drawn with probability ~ exp(-(age difference)^2 / 2 sigma^2); counts
            and targets mixed with lam ~ Beta(2, 2); the mix goes through the encoder (nonlinear), so a per-person
            lookup in z does not fit mixed cells. Mixing latents instead would not help: with a linear head, the loss
            of a mix is zero whenever every person is fitted exactly."""
            y, w = tensors[AGE_TARGET].view(-1), tensors[AGE_WEIGHT].view(-1)
            p, d = tensors[AGE_PERSON].view(-1), batch.view(-1)
            idx = torch.nonzero(tensors[AGE_MASK].view(-1) > 0).view(-1)
            zero = y.sum() * 0.0
            if len(idx) < 2:
                return zero
            ok = (d[idx][:, None] == d[idx][None, :]) & (p[idx][:, None] != p[idx][None, :])
            has = ok.any(1)
            if not has.any():
                return zero
            yi = y[idx]
            logits = (-(yi[:, None] - yi[None, :]) ** 2 / (2 * self.mixup_sigma ** 2)).masked_fill(~ok, float("-inf"))
            rows = idx[has]
            j = idx[torch.multinomial(torch.softmax(logits[has], 1).cpu(), 1).view(-1).to(idx.device)]
            lam = torch.distributions.Beta(2.0, 2.0).sample((len(rows),)).to(y.device)
            x = tensors[REGISTRY_KEYS.X_KEY]
            xm = lam[:, None] * x[rows] + (1 - lam)[:, None] * x[j]
            zm = self._regular_inference(xm, batch[rows])["qz"].loc
            ym, wm = lam * y[rows] + (1 - lam) * y[j], lam * w[rows] + (1 - lam) * w[j]
            pred = self.age_module.predict_age(zm, d[rows])
            loss = (wm * (pred - ym) ** 2).sum() / wm.sum().clamp_min(1e-8)
            am = self.age_module
            if am.head_l2 > 0 and am.age_head is not None:
                loss = loss + am.head_l2 * sum((q ** 2).sum() for nm, q in am.age_head.named_parameters()
                                               if nm.endswith("weight"))
            return loss

    class SCVIAge(SCVI):
        _module_cls = AgeVAE

        @classmethod
        def setup_anndata(cls, adata, batch_key: str, layer: str | None = None, labels_key: str | None = None,
                          size_factor_key: str | None = None, categorical_covariate_keys: list | None = None,
                          continuous_covariate_keys: list | None = None, **kwargs):
            setup_method_args = cls._get_setup_method_args(**locals())
            fields = [   # same fields as SCVI.setup_anndata, plus the two age fields
                LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=True),
                CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
                CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, labels_key),
                NumericalObsField(REGISTRY_KEYS.SIZE_FACTOR_KEY, size_factor_key, required=False),
                CategoricalJointObsField(REGISTRY_KEYS.CAT_COVS_KEY, categorical_covariate_keys),
                NumericalJointObsField(REGISTRY_KEYS.CONT_COVS_KEY, continuous_covariate_keys),
                NumericalObsField(AGE_TARGET, AGE_TARGET),
                NumericalObsField(AGE_MASK, AGE_MASK),
                NumericalObsField(AGE_WEIGHT, AGE_WEIGHT),
                NumericalObsField(AGE_PERSON, AGE_PERSON),
                NumericalJointObsField(DIST_TARGET, DIST_COLS),
                NumericalObsField(DIST_MASK, DIST_MASK),
                NumericalObsField(DIST_WEIGHT, DIST_WEIGHT),
                NumericalObsField(DIST_GROUP, DIST_GROUP),
                NumericalObsField(SEX_TARGET, SEX_TARGET),
                NumericalObsField(SEX_MASK, SEX_MASK),
                NumericalObsField(SEX_WEIGHT, SEX_WEIGHT),
            ]
            manager = AnnDataManager(fields=fields, setup_method_args=setup_method_args)
            manager.register_fields(adata, **kwargs)
            cls.register_manager(manager)

    return AgeVAE, SCVIAge


def run_scvi_age(adata, lambda_age: float, lambda_adv: float = 0.0, shuffle: bool = False, smoke: bool = False,
                 max_epochs: int | None = None, accelerator: str = "auto", seed: int = config.SEED,
                 version: str = "v1", protect: tuple = ("age",)):
    """Train scVI-Age on `adata` (raw counts in X, batch = dataset). Returns (latent z, model, info).
    version v1: young/old classification, MLP head, per-cell loss.
    version v2: continuous age (all adult TRAIN donors), linear head with L2 penalty, donor-balanced loss.
    version v3: as v2, but the cross-fitted ridge head (person halves; docs/notes_age_module_math.md) and targets
        centred within dataset.
    version v3b: v3 fitted and scored on person means of z (one row per person per batch).
    version v2m: v2 with input mixup between people of similar age (C-Mixup; AgeVAE._mixup_age_loss).
    version v4: NO age loss; person-structure distillation (src/distill.py), weight = lambda_age; Gur not in teacher.
    version v4g: v4 with Gur in the teacher (transductive, still no ages).
    protect (Amendment 18, v2 only): ("age",) = scVI-Age; ("sex",) = scVI-Sex (sex labels in the same head, same
        settings; shuffle permutes sex within dataset); ("sex", "age") = scVI-Multi (v2 age head + a second head for
        sex, both with weight lambda_age). Gur sex labels never enter training (age_labels)."""
    opts = {"v1": dict(age_mode="classification", age_head="mlp", head_l2=0.0, balanced=False, center=False),
            "v2": dict(age_mode="regression", age_head="linear", head_l2=0.01, balanced=True, center=False),
            "v3": dict(age_mode="regression", age_head="crossfit", head_l2=0.0, balanced=True, center=True),
            "v3b": dict(age_mode="regression", age_head="crossfit", head_l2=0.0, balanced=True, center=True,
                        pool_person=True),
            "v2m": dict(age_mode="regression", age_head="linear", head_l2=0.01, balanced=True, center=False,
                        mixup_sigma=0.5),
            "v4": dict(age_mode="regression", age_head="linear", head_l2=0.0, balanced=True, center=False,
                       distill=True, distill_gur=False),
            "v4g": dict(age_mode="regression", age_head="linear", head_l2=0.0, balanced=True, center=False,
                        distill=True, distill_gur=True)}[version]
    import scvi
    if accelerator == "auto" and not torch.cuda.is_available() and torch.backends.mps.is_available():
        accelerator = "mps"
    _, SCVIAge = _classes()
    scvi.settings.seed = seed
    a = adata.copy()
    protect = tuple(protect)
    if protect != ("age",) and version != "v2":
        raise ValueError("sex heads are defined for v2 only")
    a.obs[AGE_TARGET], a.obs[AGE_MASK], a.obs[AGE_WEIGHT] = age_labels(
        a.obs, shuffle=shuffle, seed=seed, mode=opts["age_mode"], balanced=opts["balanced"],
        center_dataset=opts["center"], target="sex" if protect == ("sex",) else "age")
    lambda_sex = 0.0
    if protect == ("sex", "age"):
        a.obs[SEX_TARGET], a.obs[SEX_MASK], a.obs[SEX_WEIGHT] = age_labels(
            a.obs, shuffle=shuffle, seed=seed, mode="regression", balanced=True, target="sex")
        lambda_sex = lambda_age
    elif protect in (("age",), ("sex",)):
        a.obs[SEX_TARGET] = a.obs[SEX_MASK] = a.obs[SEX_WEIGHT] = np.zeros(a.n_obs, np.float32)
    else:
        raise ValueError(protect)
    a.obs[AGE_PERSON] = person_codes(a.obs)
    lambda_distill, n_groups, dist_info = 0.0, 0, {}
    if opts.get("distill"):
        # teacher on PEOPLE: Gur donor_key is a sample id in the data files (91 samples = 53 people, src/gur.py)
        from . import gur
        tmp = ad_lib.AnnData(a.X, obs=gur.to_person_level(a.obs) if opts["distill_gur"] else a.obs)
        t, m, w, g, summ = distill.teacher_targets(tmp, include_gur=opts["distill_gur"])
        lambda_distill, lambda_age, n_groups = lambda_age, 0.0, int(g.max()) + 1
        dist_info = {"lambda_distill": lambda_distill, "distill_groups": n_groups,
                     "distill_people": int(summ.people.sum()), "distill_cells": int(m.sum())}
    else:
        t, m, w, g = (np.zeros((a.n_obs, distill.K), np.float32), np.zeros(a.n_obs, np.float32),
                      np.zeros(a.n_obs, np.float32), np.zeros(a.n_obs))
    for i, c in enumerate(DIST_COLS):
        a.obs[c] = t[:, i]
    a.obs[DIST_MASK], a.obs[DIST_WEIGHT], a.obs[DIST_GROUP] = m, w, np.maximum(g, 0).astype(np.float32)
    SCVIAge.setup_anndata(a, batch_key="dataset")
    model = SCVIAge(a, n_latent=10, n_layers=2, gene_likelihood="nb",
                    lambda_age=lambda_age, lambda_adv=lambda_adv, age_mode=opts["age_mode"],
                    age_head=opts["age_head"], head_l2=opts["head_l2"], pool_person=opts.get("pool_person", False),
                    mixup_sigma=opts.get("mixup_sigma", 0.0), lambda_distill=lambda_distill,
                    n_distill_groups=n_groups, lambda_sex=lambda_sex)
    model.train(max_epochs=1 if smoke else max_epochs, early_stopping=not smoke,
                batch_size=128 if smoke else 512, accelerator=accelerator)
    info = {"version": version, "protect": list(protect), "lambda_sex": lambda_sex,
            "n_donors_sex_loss": int(a.obs.loc[a.obs[SEX_MASK] > 0, "donor_key"].nunique()), **opts, **dist_info, "lambda_age": lambda_age, "lambda_adv": lambda_adv, "shuffle": shuffle,
            "n_cells_age_loss": int(a.obs[AGE_MASK].sum()),
            "n_donors_age_loss": int(a.obs.loc[a.obs[AGE_MASK] > 0, "donor_key"].nunique()),
            "epochs": int(len(model.history["elbo_train"]))}
    return model.get_latent_representation(), model, info
