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

import numpy as np
import pandas as pd
import torch

from . import config
from .age_module import AgeModule

AGE_TARGET, AGE_MASK, AGE_WEIGHT, AGE_PERSON = "age_target", "age_mask", "age_weight", "age_person"


def person_codes(obs: pd.DataFrame) -> np.ndarray:
    """Integer code of the person (donor_key) of every cell, as float32 for an scvi-tools numerical field (v3)."""
    return pd.factorize(obs["donor_key"].astype(str))[0].astype(np.float32)


def age_labels(obs: pd.DataFrame, shuffle: bool = False, seed: int = config.SEED, mode: str = "classification",
               balanced: bool = False, center_dataset: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(age_target, age_mask, age_weight) per cell; mask 1 only for cells the age loss may use (TRAIN donors).

    classification (v1): target 1 = old, 0 = young; donors with a usable young/old label (`age_label_ok`).
    regression (v2): target = donor age in years, standardised over the labelled donors; every adult (>= 18) TRAIN
        donor with a known age, including 40-59-year-olds.
    balanced (v2): weight = 1 / (labelled cells of the donor), rescaled to mean 1, so each donor counts equally.
    shuffle: donor targets permuted inside each dataset (same donors, same values per dataset).
    center_dataset (v3): subtract the mean target of each dataset's labelled donors (after any shuffle), so only
        within-dataset age differences remain.
    Never used: test donors, the external Gur data, pediatric donors, masked datasets (Ji, Boothby)."""
    base = ((obs["split"].astype(str) == "train")
            & ~obs["dataset"].astype(str).isin(config.AGE_LABEL_EXCLUDED_DATASETS)).values
    if mode == "classification":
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
                     ridge_alpha: float = 0.1, pool_person: bool = False, **kwargs):
            super().__init__(n_input, n_batch=n_batch, **kwargs)
            self.lambda_age, self.lambda_adv = float(lambda_age), float(lambda_adv)
            self.age_module = AgeModule(self.n_latent, mode=age_mode,
                                        n_datasets=n_batch if lambda_adv > 0 else None,
                                        n_offset_datasets=n_batch, head=age_head, head_l2=head_l2,
                                        ridge_alpha=ridge_alpha, pool_person=pool_person)

        def loss(self, tensors, inference_outputs, generative_outputs, kl_weight=1.0):
            lo = super().loss(tensors, inference_outputs, generative_outputs, kl_weight=kl_weight)
            z = inference_outputs["qz"].loc
            out = self.age_module(z, tensors[AGE_TARGET], tensors[AGE_MASK], tensors[REGISTRY_KEYS.BATCH_KEY],
                                  lambda_age=self.lambda_age, lambda_adv=self.lambda_adv,
                                  age_weight=tensors[AGE_WEIGHT], person=tensors.get(AGE_PERSON))
            lo.loss = lo.loss + out["total"]
            lo.extra_metrics.update({"age_loss": out["age_loss"].detach(), "adv_loss": out["adv_loss"].detach()})
            return lo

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
            ]
            manager = AnnDataManager(fields=fields, setup_method_args=setup_method_args)
            manager.register_fields(adata, **kwargs)
            cls.register_manager(manager)

    return AgeVAE, SCVIAge


def run_scvi_age(adata, lambda_age: float, lambda_adv: float = 0.0, shuffle: bool = False, smoke: bool = False,
                 max_epochs: int | None = None, accelerator: str = "auto", seed: int = config.SEED,
                 version: str = "v1"):
    """Train scVI-Age on `adata` (raw counts in X, batch = dataset). Returns (latent z, model, info).
    version v1: young/old classification, MLP head, per-cell loss.
    version v2: continuous age (all adult TRAIN donors), linear head with L2 penalty, donor-balanced loss.
    version v3: as v2, but the cross-fitted ridge head (person halves; docs/notes_age_module_math.md) and targets
        centred within dataset.
    version v3b: v3 fitted and scored on person means of z (one row per person per batch)."""
    opts = {"v1": dict(age_mode="classification", age_head="mlp", head_l2=0.0, balanced=False, center=False),
            "v2": dict(age_mode="regression", age_head="linear", head_l2=0.01, balanced=True, center=False),
            "v3": dict(age_mode="regression", age_head="crossfit", head_l2=0.0, balanced=True, center=True),
            "v3b": dict(age_mode="regression", age_head="crossfit", head_l2=0.0, balanced=True, center=True,
                        pool_person=True)}[version]
    import scvi
    if accelerator == "auto" and not torch.cuda.is_available() and torch.backends.mps.is_available():
        accelerator = "mps"
    _, SCVIAge = _classes()
    scvi.settings.seed = seed
    a = adata.copy()
    a.obs[AGE_TARGET], a.obs[AGE_MASK], a.obs[AGE_WEIGHT] = age_labels(
        a.obs, shuffle=shuffle, seed=seed, mode=opts["age_mode"], balanced=opts["balanced"],
        center_dataset=opts["center"])
    a.obs[AGE_PERSON] = person_codes(a.obs)
    SCVIAge.setup_anndata(a, batch_key="dataset")
    model = SCVIAge(a, n_latent=10, n_layers=2, gene_likelihood="nb",
                    lambda_age=lambda_age, lambda_adv=lambda_adv, age_mode=opts["age_mode"],
                    age_head=opts["age_head"], head_l2=opts["head_l2"], pool_person=opts.get("pool_person", False))
    model.train(max_epochs=1 if smoke else max_epochs, early_stopping=not smoke,
                batch_size=128 if smoke else 512, accelerator=accelerator)
    info = {"version": version, **opts, "lambda_age": lambda_age, "lambda_adv": lambda_adv, "shuffle": shuffle,
            "n_cells_age_loss": int(a.obs[AGE_MASK].sum()),
            "n_donors_age_loss": int(a.obs.loc[a.obs[AGE_MASK] > 0, "donor_key"].nunique()),
            "epochs": int(len(model.history["elbo_train"]))}
    return model.get_latent_representation(), model, info
