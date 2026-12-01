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

AGE_TARGET, AGE_MASK = "age_target", "age_mask"


def age_labels(obs: pd.DataFrame, shuffle: bool = False, seed: int = config.SEED) -> tuple[np.ndarray, np.ndarray]:
    """(age_target, age_mask) per cell: target 1 = old, 0 = young; mask 1 only for cells the age loss may use."""
    grp = obs["age_group"].astype(str)
    ok = ((obs["split"].astype(str) == "train") & obs["age_label_ok"].astype(bool) & grp.isin(["young", "old"])
          & ~obs["dataset"].astype(str).isin(config.AGE_LABEL_EXCLUDED_DATASETS)).values
    donor_old = obs.loc[ok].drop_duplicates("donor_key").set_index("donor_key")["age_group"].astype(str) == "old"
    if shuffle:   # permute donor labels inside each dataset (same donors, same counts per dataset)
        rng = np.random.default_rng(seed)
        ds = obs.loc[ok].drop_duplicates("donor_key").set_index("donor_key")["dataset"].astype(str)
        new = {}
        for d in ds.unique():
            keys = ds.index[ds == d]
            new.update(dict(zip(keys, rng.permutation(donor_old[keys].values))))
        donor_old = pd.Series(new)
    target = obs["donor_key"].astype(str).map(donor_old).fillna(False).astype(float).values
    return np.where(ok, target, 0.0).astype(np.float32), ok.astype(np.float32)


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
                     age_mode: str = "classification", **kwargs):
            super().__init__(n_input, n_batch=n_batch, **kwargs)
            self.lambda_age, self.lambda_adv = float(lambda_age), float(lambda_adv)
            self.age_module = AgeModule(self.n_latent, mode=age_mode,
                                        n_datasets=n_batch if lambda_adv > 0 else None,
                                        n_offset_datasets=n_batch)

        def loss(self, tensors, inference_outputs, generative_outputs, kl_weight=1.0):
            lo = super().loss(tensors, inference_outputs, generative_outputs, kl_weight=kl_weight)
            z = inference_outputs["qz"].loc
            out = self.age_module(z, tensors[AGE_TARGET], tensors[AGE_MASK], tensors[REGISTRY_KEYS.BATCH_KEY],
                                  lambda_age=self.lambda_age, lambda_adv=self.lambda_adv)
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
            ]
            manager = AnnDataManager(fields=fields, setup_method_args=setup_method_args)
            manager.register_fields(adata, **kwargs)
            cls.register_manager(manager)

    return AgeVAE, SCVIAge


def run_scvi_age(adata, lambda_age: float, lambda_adv: float = 0.0, shuffle: bool = False, smoke: bool = False,
                 max_epochs: int | None = None, accelerator: str = "auto", seed: int = config.SEED):
    """Train scVI-Age on `adata` (raw counts in X, batch = dataset). Returns (latent z, model, info)."""
    import scvi
    if accelerator == "auto" and not torch.cuda.is_available() and torch.backends.mps.is_available():
        accelerator = "mps"
    _, SCVIAge = _classes()
    scvi.settings.seed = seed
    a = adata.copy()
    a.obs[AGE_TARGET], a.obs[AGE_MASK] = age_labels(a.obs, shuffle=shuffle, seed=seed)
    SCVIAge.setup_anndata(a, batch_key="dataset")
    model = SCVIAge(a, n_latent=10, n_layers=2, gene_likelihood="nb",
                    lambda_age=lambda_age, lambda_adv=lambda_adv)
    model.train(max_epochs=1 if smoke else max_epochs, early_stopping=not smoke,
                batch_size=128 if smoke else 512, accelerator=accelerator)
    info = {"lambda_age": lambda_age, "lambda_adv": lambda_adv, "shuffle": shuffle,
            "n_cells_age_loss": int(a.obs[AGE_MASK].sum()),
            "n_donors_age_loss": int(a.obs.loc[a.obs[AGE_MASK] > 0, "donor_key"].nunique()),
            "epochs": int(len(model.history["elbo_train"]))}
    return model.get_latent_representation(), model, info
