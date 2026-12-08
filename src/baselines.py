"""Baseline integrations that run on a laptop: no integration (PCA) and Harmony.

Both use the same preprocessing: normalize to 10,000 counts per cell, log1p,
PCA with N_PCS components on the 3,000 HVG of the combined file.
Batch = dataset (same as every other method).

Embeddings are saved as <data>/processed/embeddings/<method>.npy with the cell
names in <method>.obs_names.npy (CellANOVA runs on a subsample, so the cell sets
can differ between methods).
"""
from __future__ import annotations

import json
import time

import anndata as ad
import numpy as np
import scanpy as sc

from . import config

N_PCS = 50
BATCH_KEY = "dataset"
EMB_DIR = config.PROCESSED_DIR / "embeddings"


def load_combined() -> ad.AnnData:
    return ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")


def save_embedding(name: str, emb: np.ndarray, obs_names, info: dict | None = None):
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_DIR / f"{name}.npy", emb.astype(np.float32))
    np.save(EMB_DIR / f"{name}.obs_names.npy", np.asarray(obs_names, dtype=str))
    (EMB_DIR / f"{name}.json").write_text(json.dumps({"method": name, "shape": list(emb.shape), **(info or {})}, indent=2))


def load_embedding(name: str):
    """(embedding, cell names) for one method."""
    return np.load(EMB_DIR / f"{name}.npy"), np.load(EMB_DIR / f"{name}.obs_names.npy")


def pca(adata: ad.AnnData) -> np.ndarray:
    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=N_PCS, svd_solver="arpack", random_state=config.SEED)  # sparse, implicit centering
    return a.obsm["X_pca"]


def harmony(pcs: np.ndarray, obs, seed: int | None = None) -> np.ndarray:
    import harmonypy
    ho = harmonypy.run_harmony(pcs, obs, [BATCH_KEY], random_state=config.SEED if seed is None else seed,
                               verbose=False)
    z = ho.Z_corr
    return np.asarray(z.T if z.shape[0] == pcs.shape[1] else z)  # (cells, PCs) in all harmonypy versions


def run_all():
    adata = load_combined()
    t = time.time()
    pcs = pca(adata)
    save_embedding("unintegrated_pca", pcs, adata.obs_names, {"n_pcs": N_PCS, "seconds": round(time.time() - t)})
    print(f"PCA done {pcs.shape} in {time.time() - t:.0f}s", flush=True)
    t = time.time()
    z = harmony(pcs, adata.obs)
    save_embedding("harmony", z, adata.obs_names, {"n_pcs": N_PCS, "batch_key": BATCH_KEY, "seconds": round(time.time() - t)})
    print(f"Harmony done {z.shape} in {time.time() - t:.0f}s", flush=True)


def run_d10(n_dims: int = 10):
    """10-dimension versions of the 50-dimension baselines, so every method is compared at the size of the
    scVI / scCobra latent space (a classifier finds more age signal in more dimensions).
    PCA and CellANOVA: first 10 PCs (identical to a 10-PC run). Harmony: rerun on the first 10 PCs."""
    adata = load_combined()
    pcs, names = load_embedding("unintegrated_pca")
    save_embedding(f"unintegrated_pca_d{n_dims}", pcs[:, :n_dims], names, {"n_pcs": n_dims, "from": "unintegrated_pca"})
    obs = adata.obs.loc[names]
    t = time.time()
    z = harmony(np.ascontiguousarray(pcs[:, :n_dims]), obs)
    save_embedding(f"harmony_d{n_dims}", z, names, {"n_pcs": n_dims, "batch_key": BATCH_KEY, "seconds": round(time.time() - t)})
    print(f"Harmony ({n_dims} PCs) done in {time.time() - t:.0f}s", flush=True)
    z, names = load_embedding("cellanova")
    save_embedding(f"cellanova_d{n_dims}", z[:, :n_dims], names, {"n_pcs": n_dims, "from": "cellanova", "cells": "eval_subset"})
