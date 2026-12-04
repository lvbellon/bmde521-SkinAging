"""Inputs for the UNAGI pilot (design C, agreed 2026-12-01): virtual skin ageing of fibroblasts.

| Run | Cells | Expression (log-normalized, as UNAGI expects) | Genes |
|---|---|---|---|
| gur (A, main) | Gur 2022 healthy fibroblasts, 91 donors, one study (no batch effect) | log1p(counts / total * 1e4) | 2,500 HVG chosen inside Gur from ALL genes |
| int_raw (B0) | fibroblasts of our datasets (evaluation subset; adult donors with age; no Ji / Boothby / Gur) | same, uncorrected | our 3,000 HVG |
| int_cellanova (B1) | same cells | CellANOVA denoised (integration of the 86,522-cell data), standardisation undone, log1p per 1e4 | our 3,000 HVG |
| int_scviage (B2) | same cells | scVI-Age v2 (lambda 10) corrected: get_normalized_expression, transform_batch = all datasets, log1p | our 3,000 HVG |

Stages: 0 = young (18-39), 1 = middle (40-59), 2 = old (>= 60). Label (`name.simple`): Gur fibroblast subtype
(`cluster_robust` of the atlas) for gur; "Fibroblasts" for the integrated runs (no subtype labels).
Writes plain files (X.npz, obs.csv, var.csv) to <data>/unagi/inputs/<run>/; scripts/unagi_assemble.py (UNAGI
environment, anndata 0.8) turns them into <data>/unagi/<run>/dataset.h5ad.
| gur_hvg3000 (A', added 2026-12-03) | same Gur cells and labels as gur | log1p(counts / total * 1e4), as int_raw | our 3,000 HVG |

Usage: python scripts/prepare_unagi.py [gur] [integrated] [gur_hvg3000]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from src import config, scvi_age  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

ATLAS = Path.home() / "bmde521_data" / "external" / "steele" / "human_dermal_fibroblast_atlas.h5ad"
OUT = config.PROCESSED_DIR.parent / "unagi" / "inputs"
GUR = "Gur_2022_external"


def stage(age):
    age = np.asarray(age, dtype=float)
    return np.where(age < config.YOUNG_MAX, "0", np.where(age < config.OLD_MIN, "1", "2"))


def write(run, X, obs, var_names):
    d = OUT / run
    d.mkdir(parents=True, exist_ok=True)
    sp.save_npz(d / "X.npz", sp.csr_matrix(np.asarray(X, dtype=np.float32) if not sp.issparse(X) else X.astype(np.float32)))
    obs.to_csv(d / "obs.csv")
    pd.DataFrame(index=pd.Index(var_names, name="gene")).to_csv(d / "var.csv")
    print(time.strftime("%H:%M:%S"), run, X.shape, obs.stage.value_counts().sort_index().to_dict(),
          "donors per stage:", obs.drop_duplicates("donor").stage.value_counts().sort_index().to_dict(), flush=True)


def prepare_gur(n_hvg=2500):
    a = ad.read_h5ad(ATLAS)
    o = a.obs
    age = pd.to_numeric(o.development_stage.astype(str).str.extract(r"(\d+)-year")[0], errors="coerce")
    m = ((o.Author.astype(str) == "Gur_2022") & (o.disease.astype(str) == "normal") & age.notna()).values
    g = a.raw.to_adata()[m].copy()
    g.var_names = pd.Index(a.var.loc[g.var_names, "feature_name"].astype(str).values)
    g.var_names_make_unique()
    sc.pp.filter_genes(g, min_cells=int(0.01 * g.n_obs))
    sc.pp.normalize_total(g, target_sum=1e4)
    sc.pp.log1p(g)
    sc.pp.highly_variable_genes(g, n_top_genes=n_hvg, flavor="seurat")
    g = g[:, g.var.highly_variable].copy()
    obs = pd.DataFrame({"donor": o.donor_id.astype(str).values[m], "age": age.values[m],
                        "sex": o.sex.astype(str).values[m], "stage": stage(age.values[m]),
                        "name.simple": o.cluster_robust.astype(str).values[m]}, index=g.obs_names)
    write("gur", g.X, obs, g.var_names)


def prepare_integrated():
    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg_gur.h5ad")
    adata.X = adata.X.tocsr()
    o = adata.obs
    fib = ((o.cell_type.astype(str) == "Fibroblasts") & (o.age_used.astype(float) >= config.ADULT_MIN)
           & ~o.dataset.astype(str).isin(config.AGE_LABEL_EXCLUDED_DATASETS + [GUR])).values
    fi = np.where(fib)[0]
    obs = pd.DataFrame({"donor": o.donor_key.astype(str).values[fib], "dataset": o.dataset.astype(str).values[fib],
                        "age": o.age_used.astype(float).values[fib], "sex": o.sex.astype(str).values[fib],
                        "stage": stage(o.age_used.astype(float).values[fib]), "name.simple": "Fibroblasts"},
                       index=adata.obs_names[fib])
    # B0: uncorrected
    ln = adata[fi].copy()
    sc.pp.normalize_total(ln, target_sum=1e4)
    sc.pp.log1p(ln)
    write("int_raw", ln.X, obs, adata.var_names)
    # B1: CellANOVA denoised (same control pool as the baselines)
    pool = gb.cellanova_control_pool(adata[(o.dataset.astype(str) != GUR).values])
    _, _, den = gb.run_cellanova(adata, n_pcs=10, control_pool=pool, return_denoised=True, denoised_lognorm=True)
    write("int_cellanova", np.asarray(den)[fi], obs, adata.var_names)
    # B2: scVI-Age v2, lambda 10 (selected), seed 0
    _, model, _ = scvi_age.run_scvi_age(adata, lambda_age=10, version="v2", seed=config.SEED)
    expr = model.get_normalized_expression(indices=fi, library_size=1e4,
                                           transform_batch=sorted(o.dataset.astype(str).unique()), return_numpy=True)
    write("int_scviage", np.log1p(expr), obs, adata.var_names)


def prepare_gur_hvg3000():
    """A' (added 2026-12-03): the same Gur cells and labels as `gur`, but on OUR 3,000 HVG and normalised exactly like
    int_raw (log1p per 1e4 over these genes). A' vs B0-B2 differ only in the cells, not in the genes (gur and the
    integrated runs share only 449 genes, which limits the A vs B comparison)."""
    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg_gur.h5ad")
    g_obs = pd.read_csv(OUT / "gur" / "obs.csv", index_col=0, dtype={"stage": str})
    m = (adata.obs.dataset.astype(str) == GUR).values
    names = pd.Index(adata.obs_names[m].str.replace(r"^gur_", "", regex=True))   # combined file prefixes "gur_"
    common = g_obs.index.intersection(names)
    print("Gur cells: gur run", len(g_obs), "| combined", len(names), "| shared", len(common), flush=True)
    ln = adata[np.where(m)[0][names.get_indexer(common)]].copy()
    ln.obs_names = common
    ln.X = ln.X.tocsr()
    sc.pp.normalize_total(ln, target_sum=1e4)
    sc.pp.log1p(ln)
    write("gur_hvg3000", ln.X, g_obs.loc[common], adata.var_names)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["gur", "integrated"]
    if "gur_hvg3000" in todo:
        prepare_gur_hvg3000()
    if "cellanova" in todo:    # rebuild B1 only
        adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg_gur.h5ad")
        adata.X = adata.X.tocsr()
        o = adata.obs
        fib = ((o.cell_type.astype(str) == "Fibroblasts") & (o.age_used.astype(float) >= config.ADULT_MIN)
               & ~o.dataset.astype(str).isin(config.AGE_LABEL_EXCLUDED_DATASETS + [GUR])).values
        obs = pd.read_csv(OUT / "int_raw" / "obs.csv", index_col=0, dtype={"stage": str})
        assert (obs.index == adata.obs_names[fib]).all()
        pool = gb.cellanova_control_pool(adata[(o.dataset.astype(str) != GUR).values])
        _, _, den = gb.run_cellanova(adata, n_pcs=10, control_pool=pool, return_denoised=True, denoised_lognorm=True)
        write("int_cellanova", den[np.where(fib)[0]], obs, adata.var_names)
    if "gur" in todo:
        prepare_gur()
    if "integrated" in todo:
        prepare_integrated()
