"""Simulated age effect: build the simulated data and run every integration method on it (src/simulate.py).

For each confounding level (balanced / partial / full) and each kind (effect = age effect added in fibroblasts,
null = same labels, no effect), runs the methods on the evaluation subset (<= 500 cells per donor) and saves:
  <data>/processed/simulation/<level>_<kind>/<method>.npy     embedding (10 dims), rows = obs.csv
  <data>/processed/simulation/<level>_<kind>/<method>.pseudobulk.csv   mean expression per donor, fibroblasts
  <data>/processed/simulation/<level>_<kind>/obs.csv           cells: dataset, donor, cell type, sim_age
  <data>/processed/simulation/truth.csv                        true log2 fold change per gene
Effect strengths (--strength): weak = 100 genes, |log2 FC| 0.5-1.5; strong = 300 genes, |log2 FC| 1-2.5.
Outputs go to <data>/processed/simulation/<strength>/...
Usage: python scripts/run_simulation.py --strength weak|strong [--methods pca harmony scvi cellanova sccobra] [--levels ...] [--smoke]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402

from src import baselines, config, scvi_age, simulate  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

N_DIMS = 10
CELL_TYPE = "Fibroblasts"   # the affected cell type
SIM_DIR = config.PROCESSED_DIR / "simulation"
METHODS = ["pca", "harmony", "scvi", "cellanova", "sccobra", "scvi_age"]
STRENGTHS = {"weak": dict(n_genes=100, lfc_range=(0.5, 1.5)), "strong": dict(n_genes=300, lfc_range=(1.0, 2.5))}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lognorm(X):
    a = ad.AnnData(X.copy())
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return a.X


def pseudobulk(expr, obs, mask) -> pd.DataFrame:
    """Mean expression per donor over the cells in `mask` (donors x genes)."""
    e = expr[mask]
    e = e.toarray() if hasattr(e, "toarray") else np.asarray(e)
    return pd.DataFrame(e).groupby(obs.donor_key.values[mask]).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="*", default=["pca", "harmony", "scvi", "cellanova"], choices=METHODS)
    p.add_argument("--levels", nargs="*", default=simulate.LEVELS, choices=simulate.LEVELS)
    p.add_argument("--kinds", nargs="*", default=["effect", "null"], choices=["effect", "null"])
    p.add_argument("--strength", required=True, choices=list(STRENGTHS))
    p.add_argument("--smoke", action="store_true", help="tiny run (3,000 cells, 1 scVI epoch) to test the code")
    args = p.parse_args()

    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    ev = np.load(baselines.EMB_DIR / "eval_subset.obs_names.npy")
    adata = adata[ev].copy()
    if args.smoke:
        adata = adata[np.random.default_rng(0).choice(adata.n_obs, 3000, replace=False)].copy()
    adata.X = adata.X.tocsr()
    adata.X.data = np.rint(adata.X.data)        # Smart-seq2 (Belote) counts can be non-integer
    out_root = (SIM_DIR if not args.smoke else SIM_DIR.parent / "simulation_smoke") / args.strength
    out_root.mkdir(parents=True, exist_ok=True)

    fib = (adata.obs.cell_type.astype(str) == CELL_TYPE).values
    pool = gb.cellanova_control_pool(adata)
    st = STRENGTHS[args.strength]
    truth = simulate.choose_effect_genes(adata.X, fib, adata.var_names, lfc_range=st["lfc_range"],
                                         n_genes=20 if args.smoke else st["n_genes"])
    truth.to_csv(out_root / "truth.csv", index=False)
    (out_root / "settings.json").write_text(json.dumps(
        {"strength": args.strength, **st, "cell_type": CELL_TYPE, "n_dims": N_DIMS, "control_pool": pool, "n_cells": int(adata.n_obs),
         "n_effect_genes": int((truth.lfc != 0).sum()), "seed": config.SEED}, indent=2))
    log(adata.shape, f"{fib.sum()} fibroblasts;", int((truth.lfc != 0).sum()), "effect genes")

    for level in args.levels:
        sim_age = simulate.assign_sim_age(adata.obs, level, pool)
        obs = adata.obs[["dataset", "donor_key", "cell_type"]].astype(str).copy()
        obs["sim_age"] = obs.donor_key.map(sim_age).values
        is_old = (obs.sim_age == "old").values
        for kind in args.kinds:
            out = out_root / f"{level}_{kind}"
            out.mkdir(exist_ok=True)
            obs.to_csv(out / "obs.csv")
            X = simulate.inject_effect(adata.X, fib, is_old, truth) if kind == "effect" else adata.X.copy()
            a = ad.AnnData(X, obs=adata.obs.copy(), var=adata.var[[]].copy())
            log(f"=== {level} / {kind}: {is_old.mean():.2f} of cells old")

            def save(m, z, info=None):
                np.save(out / f"{m}.npy", np.asarray(z, dtype=np.float32))
                (out / f"{m}.json").write_text(json.dumps({"method": m, "shape": list(np.shape(z)), **(info or {})}))

            t = time.time()
            ln = lognorm(X)
            pseudobulk(ln, obs, fib).to_csv(out / "lognorm.pseudobulk.csv")   # no integration, gene level
            pcs = None
            if {"pca", "harmony"} & set(args.methods):
                b = ad.AnnData(ln)
                sc.pp.pca(b, n_comps=N_DIMS, svd_solver="arpack", random_state=config.SEED)
                pcs = b.obsm["X_pca"]
            if "pca" in args.methods:
                save("pca", pcs)
            if "harmony" in args.methods:
                save("harmony", baselines.harmony(np.ascontiguousarray(pcs), obs))
            log("pca + harmony", f"{time.time() - t:.0f}s")
            if "scvi" in args.methods:
                t = time.time()
                z, model = gb.run_scvi(a, smoke=args.smoke)
                save("scvi", z)
                # corrected expression: averaged over all datasets (transform_batch = every dataset)
                expr = model.get_normalized_expression(indices=np.where(fib)[0], library_size=1e4,
                                                       transform_batch=sorted(obs.dataset.unique()),
                                                       return_numpy=True)
                pb = pseudobulk(np.log1p(expr), obs[fib], np.ones(fib.sum(), bool))
                pb.to_csv(out / "scvi.pseudobulk.csv")
                log("scvi", f"{time.time() - t:.0f}s")
            if "cellanova" in args.methods:
                t = time.time()
                z, _, den = gb.run_cellanova(a, n_pcs=N_DIMS, smoke=args.smoke, control_pool=pool, return_denoised=True)
                save("cellanova", z, {"control_pool": pool})
                pseudobulk(den, obs, fib).to_csv(out / "cellanova.pseudobulk.csv")
                log("cellanova", f"{time.time() - t:.0f}s")
            if "scvi_age" in args.methods:
                # scVI-Age v2, lambda 10 (selected by the rule, scripts/robust_celltype_metrics.py). The age loss sees
                # the SIMULATED labels of TRAIN donors only (young = 25, old = 70 years); score on test donors only
                # (scripts/evaluate_simulation.py --test-donors).
                t = time.time()
                a2 = a.copy()
                a2.obs["age_used"] = np.where(is_old, 70.0, 25.0)
                a2.obs["age_group"] = np.where(is_old, "old", "young")
                a2.obs["age_label_ok"] = True
                z, model, info = scvi_age.run_scvi_age(a2, lambda_age=10, version="v2", smoke=args.smoke)
                save("scvi_age", z, info)
                expr = model.get_normalized_expression(indices=np.where(fib)[0], library_size=1e4,
                                                       transform_batch=sorted(obs.dataset.unique()),
                                                       return_numpy=True)
                pseudobulk(np.log1p(expr), obs[fib], np.ones(fib.sum(), bool)).to_csv(out / "scvi_age.pseudobulk.csv")
                log("scvi_age", f"{time.time() - t:.0f}s")
            if "sccobra" in args.methods:
                t = time.time()
                z = gb.run_sccobra(a, smoke=args.smoke, outdir=str(out / "sccobra_model"))
                save("sccobra", z)
                log("sccobra", f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
