"""Build the combined dataset used by every method (step 1, Dec 3 baselines).

Steps (all streaming, one file at a time, so it runs with ~3 GB free memory):

1. Cells: at most MAX_CELLS_PER_DONOR cells per donor (random, seed 0), so the
   largest donors (Reynolds 2021, ~50k cells each, no age) do not dominate.
2. Genes: the genes shared by all files, then N_HVG highly variable genes (HVG),
   Seurat v3 method on raw counts with batch = dataset, computed on a subsample
   of HVG_CELLS_PER_DATASET cells per dataset.
3. Matrix: raw counts (`layers/raw_counts`) of the kept cells and HVG, in X
   (not normalized; each method normalizes as it needs).
4. obs: donor, dataset, cell type, age, age group, split (train / test) and
   age_label_ok from <data>/processed/donor_splits.csv.

Differential expression (pseudobulk DESeq2) later reads ALL genes from the
original files; the combined file only holds the HVG.
"""
from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from . import audit, config, io_utils, splits

MAX_CELLS_PER_DONOR = 5000
N_HVG = 3000
HVG_CELLS_PER_DATASET = 2000
COUNTS = "layers/raw_counts"

OBS_COLUMNS = {  # name in combined file: key in audit.COLUMNS
    "donor_id": "donor_id", "sample_id": "sample_id", "sex": "sex",
    "region_1": "region_1", "technology": "technology", "site_condition": "site_condition",
    "cell_type": "cell_type",
}


def shared_genes(files) -> pd.Index:
    genes = None
    for f in files:
        g = io_utils.read_var(f).index
        genes = g if genes is None else genes.intersection(g, sort=False)
    return genes


def cell_table(path, donor_splits: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """obs of the kept cells of one file (row position in `row`)."""
    obs = io_utils.read_obs(path)
    cols = audit.resolve_columns(obs)
    ds = audit.dataset_name(path, obs)
    t = pd.DataFrame({k: obs[cols[v]].astype(str).values for k, v in OBS_COLUMNS.items()}, index=obs.index)
    t["dataset"], t["file"], t["row"] = ds, path.stem, np.arange(len(obs))
    keep = []
    for _, idx in t.groupby("donor_id", observed=True).indices.items():
        keep.append(idx if len(idx) <= MAX_CELLS_PER_DONOR
                    else rng.choice(idx, MAX_CELLS_PER_DONOR, replace=False))
    t = t.iloc[np.sort(np.concatenate(keep))].copy()
    t["donor_key"] = splits.donor_key(t["dataset"], t["donor_id"])
    d = donor_splits.set_index("donor_key")[["age_used", "age_group", "age_source", "split", "age_label_ok"]]
    t = t.join(d, on="donor_key")
    assert t["split"].notna().all(), f"donors missing from donor_splits.csv in {path.name}"
    return t


def select_hvg(files, cell_tables, genes: pd.Index, rng) -> pd.Index:
    parts = []
    for f, t in zip(files, cell_tables):
        rows = np.sort(rng.choice(t["row"].values, min(HVG_CELLS_PER_DATASET, len(t)), replace=False))
        gpos = io_utils.read_var(f).index.get_indexer(genes)
        X = io_utils.read_csr_rows(f, COUNTS, rows, gpos)
        parts.append(ad.AnnData(X.astype(np.float32), obs=pd.DataFrame({"dataset": t["dataset"].iloc[0]},
                                                                      index=t.index[np.searchsorted(t["row"].values, rows)])))
    a = ad.concat(parts)
    a.var_names = genes
    # mitochondrial and ribosomal genes are not used as HVG
    a = a[:, ~a.var_names.str.match(r"^(MT-|RPL|RPS)")].copy()
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=N_HVG, batch_key="dataset")
    return a.var_names[a.var["highly_variable"]]


def build(out_path=None, verbose=True) -> ad.AnnData:
    files = config.h5ad_files()
    rng = np.random.default_rng(config.SEED)
    donor_splits = splits.load_splits()
    log = (lambda *m: print(*m, flush=True)) if verbose else (lambda *m: None)

    genes = shared_genes(files)
    log(f"{len(files)} files, {len(genes):,} shared genes")
    tables = [cell_table(f, donor_splits, rng) for f in files]
    log(f"{sum(map(len, tables)):,} cells kept (max {MAX_CELLS_PER_DONOR} per donor)")
    hvg = select_hvg(files, tables, genes, rng)
    log(f"{len(hvg)} HVG selected")

    mats = []
    for f, t in zip(files, tables):
        gpos = io_utils.read_var(f).index.get_indexer(hvg)
        assert (gpos >= 0).all()
        mats.append(io_utils.read_csr_rows(f, COUNTS, t["row"].values, gpos).astype(np.float32))
        log(f"  {f.stem}: {mats[-1].shape[0]:,} cells")
    obs = pd.concat(tables).drop(columns="row")
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = obs[c].astype("category")
    obs["age_label_ok"] = obs["age_label_ok"].astype(bool)
    X = sp.vstack(mats, format="csr")
    adata = ad.AnnData(X, obs=obs, var=pd.DataFrame(index=hvg))
    adata.obs["n_counts"] = np.asarray(X.sum(1)).ravel()
    adata.uns["combine"] = {"max_cells_per_donor": MAX_CELLS_PER_DONOR, "n_hvg": N_HVG,
                            "hvg_cells_per_dataset": HVG_CELLS_PER_DATASET, "seed": config.SEED,
                            "n_shared_genes": int(len(genes)), "counts_source": COUNTS}
    out_path = out_path or (config.PROCESSED_DIR / "combined_hvg.h5ad")
    adata.write_h5ad(out_path, compression="gzip")
    (out_path.with_suffix(".json")).write_text(json.dumps(adata.uns["combine"], indent=2))
    log(f"wrote {out_path} {adata.shape}")
    return adata
