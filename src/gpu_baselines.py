"""Baselines that need a GPU (run on Colab): scVI, scCobra, CellANOVA.

Every function takes the combined AnnData (raw counts in X, batch = dataset)
and returns an embedding with one row per cell, in the order of `adata`.
Small settings (`smoke=True`) let the same code run on a CPU in a few seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

BATCH_KEY = "dataset"
N_LATENT = 10  # scCobra's latent size is fixed at 10; scVI uses the same


def subsample_per_donor(adata, max_cells: int, seed: int = config.SEED):
    """At most `max_cells` random cells per donor (keeps the original order)."""
    rng = np.random.default_rng(seed)
    keep = []
    for _, idx in adata.obs.groupby("donor_key", observed=True).indices.items():
        keep.append(idx if len(idx) <= max_cells else rng.choice(idx, max_cells, replace=False))
    return adata[np.sort(np.concatenate(keep))].copy()


# ---------------------------------------------------------------- scVI
def run_scvi(adata, smoke: bool = False, max_epochs: int | None = None,
             accelerator: str = "auto", seed: int | None = None):
    """accelerator: "auto" (CUDA on Colab, Apple GPU "mps" on a Mac, else CPU) or "cpu".
    seed: default config.SEED (the baseline run); other values for seed-variance checks."""
    import scvi
    import torch
    if accelerator == "auto" and not torch.cuda.is_available() and torch.backends.mps.is_available():
        accelerator = "mps"  # scvi-tools' "auto" does not pick the Apple GPU
    scvi.settings.seed = config.SEED if seed is None else seed
    a = adata.copy()
    scvi.model.SCVI.setup_anndata(a, batch_key=BATCH_KEY)
    model = scvi.model.SCVI(a, n_latent=N_LATENT, n_layers=2, gene_likelihood="nb")
    model.train(max_epochs=1 if smoke else max_epochs, early_stopping=not smoke,
                batch_size=512 if not smoke else 128, accelerator=accelerator)
    return model.get_latent_representation(), model


# ---------------------------------------------------------------- scCobra
def run_sccobra(adata, smoke: bool = False, max_iteration: int = 30000, outdir: str | None = None,
                seed: int = 124):
    """scCobra with its own preprocessing (normalize, log1p, per-batch MaxAbs scaling),
    keeping all cells and our 3,000 HVG."""
    import torch
    if "Inf" not in np.__dict__:
        np.Inf = np.inf   # scCobra uses np.Inf, removed in numpy 2.0
    from scCobra import scCobra as sccobra_fn
    a = adata.copy()
    a.obs["batch"] = a.obs[BATCH_KEY].astype(str).astype("category")
    out = sccobra_fn(
        a, batch_name="batch", min_features=0, min_cells=0,
        n_top_features=list(a.var_names),          # keep our HVG, no new selection
        max_iteration=20 if smoke else max_iteration,
        batch_size=64, lr=2e-4, seed=seed, outdir=outdir,
        ignore_umap=True, show=False, eval=True,
        num_workers=0 if smoke else 2,
    )
    emb = pd.DataFrame(out.obsm["latent"], index=out.obs_names).reindex(adata.obs_names)
    assert emb.notna().all().all(), "scCobra dropped cells"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return emb.values


# ---------------------------------------------------------------- CellANOVA
def cellanova_control_pool(adata) -> list[str]:
    """Datasets used to estimate the batch-effect space: adult datasets whose
    known-age donors are all younger than 50 (so age differences between them
    are small and are not learned as batch effect)."""
    d = adata.obs.drop_duplicates("donor_key")
    d = d[d["age_used"].notna()]
    g = d.groupby(BATCH_KEY, observed=True)["age_used"].agg(["min", "max"])
    return sorted(g.index[(g["min"] >= config.ADULT_MIN) & (g["max"] < 50)].astype(str))


def run_cellanova(adata, n_pcs: int = 50, smoke: bool = False, control_pool: list[str] | None = None,
                  return_denoised: bool = False, denoised_lognorm: bool = False, cell_state=None):
    """Returns (embedding = PCA of the CellANOVA 'denoised' matrix, control pool).
    Memory: several dense cells x genes layers; use a subsample (~70k cells for
    standard Colab). control_pool: default = `cellanova_control_pool(adata)`.
    return_denoised=True: also returns the denoised (corrected) expression, cells x genes, in `adata` order.
    It is on CellANOVA's standardised scale (each gene centred and scaled: values can be negative); a positive
    per-gene rescaling, so per-gene statistics such as t are unchanged.
    denoised_lognorm=True: undo the standardisation (x * gene SD + gene mean, CellANOVA's log1p of counts per 1e5),
    clip at 0 and convert to log1p(counts per 1e4), the scale of the other methods (needed e.g. by UNAGI).
    cell_state: optional (cells x d) embedding in `adata` order (Phase 2 H, docs/p2_cellanova_combo_preregistration.md).
    When given, CellANOVA's Harmony step is skipped: Cmat = left singular vectors of the column-centred embedding and
    the main effect comes from CellANOVA's own fit_M. None (default) = the original function."""
    import types

    import anndata as ad
    import cellanova as cnova
    import scanpy as sc

    # CellANOVA calls AnnData(..., dtype=...), removed in anndata >= 0.11.
    # Give CellANOVA (only) an AnnData that accepts it.
    class _AnnData(ad.AnnData):
        def __init__(self, X=None, *args, dtype=None, **kwargs):
            if dtype is not None and X is not None:
                X = X.astype(dtype)
            super().__init__(X, *args, **kwargs)
    cnova.model.ad = types.SimpleNamespace(**{k: getattr(ad, k) for k in dir(ad) if not k.startswith("__")})
    cnova.model.ad.AnnData = _AnnData

    pool = control_pool if control_pool is not None else cellanova_control_pool(adata)
    a = adata.copy()
    a.obs[BATCH_KEY] = a.obs[BATCH_KEY].astype(str)
    prep = cnova.model.preprocess_data(a, integrate_key=BATCH_KEY, n_hvgs=a.n_vars, hvg_only=False)
    k = 10 if smoke else 70
    if cell_state is None:
        prep = cnova.model.calc_ME(prep, integrate_key=BATCH_KEY, k_harmony=k, dim_ME=k)
    else:
        Z = pd.DataFrame(np.asarray(cell_state, dtype=np.float64), index=adata.obs_names).reindex(prep.obs_names).values
        assert not np.isnan(Z).any(), "cell_state does not cover every cell"
        Cmat = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[0]
        prep.obsm["Cmat"] = Cmat
        Mmat = cnova.model.fit_M(prep, BATCH_KEY)
        prep.varm["Mmat"] = Mmat.T
        prep.layers["main_effect"] = Cmat @ Mmat
    prep = cnova.model.calc_BE(prep, BATCH_KEY, {"pool1": pool})
    prep = cnova.model.calc_TE(prep, BATCH_KEY)
    den = ad.AnnData(np.asarray(prep.layers["denoised"], dtype=np.float32), obs=prep.obs[[]].copy())
    sc.pp.pca(den, n_comps=min(n_pcs, den.n_vars - 1, den.n_obs - 1), random_state=config.SEED)
    emb = pd.DataFrame(den.obsm["X_pca"], index=den.obs_names).reindex(adata.obs_names)
    assert emb.notna().all().all(), "CellANOVA cell order could not be matched"
    if return_denoised:
        order = pd.Index(den.obs_names).get_indexer(adata.obs_names)
        X = np.asarray(den.X)[order]
        if denoised_lognorm:
            X = X * prep.var["std"].values[None, :] + prep.var["mean"].values[None, :]
            X = np.log1p(np.expm1(np.clip(X, 0, None)) / 10.0)     # per 1e5 -> per 1e4
        return emb.values, pool, X
    return emb.values, pool
