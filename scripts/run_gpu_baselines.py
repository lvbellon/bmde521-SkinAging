"""CellANOVA, scVI and scCobra on a local machine (same steps as notebooks/02_gpu_baselines_colab.ipynb).

On a Mac, scVI trains on the Apple GPU (MPS); scCobra only knows CUDA, so it trains on the CPU.
Usage: python scripts/run_gpu_baselines.py [cellanova scvi sccobra] [--smoke]
Outputs: <data>/processed/embeddings/<method>.npy (+ .obs_names.npy, .json); models in <data>/models/.
"""
import argparse
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402

from src import baselines, config  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

METHODS = ["cellanova", "scvi", "sccobra"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("methods", nargs="*", choices=METHODS, help="default: all three")
    p.add_argument("--smoke", action="store_true", help="tiny run on 4,000 cells to test the code")
    args = p.parse_args()
    args.methods = args.methods or METHODS

    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    if args.smoke:
        adata = adata[np.random.default_rng(0).choice(adata.n_obs, 4000, replace=False)].copy()
    suffix = "_smoke" if args.smoke else ""
    models = config.DATA_DIR / "models"
    print(adata.shape, "| methods:", args.methods, flush=True)

    # Evaluation subset: <= 500 cells per donor, seed 0. All methods are scored on it.
    ev = gb.subsample_per_donor(adata, max_cells=500)
    if not args.smoke:
        np.save(baselines.EMB_DIR / "eval_subset.obs_names.npy", np.asarray(ev.obs_names, dtype=str))
    print(ev.n_obs, "cells in the evaluation subset", flush=True)

    for m in args.methods:
        t = time.time()
        print(f"--- {m}", flush=True)
        if m == "cellanova":
            z, pool = gb.run_cellanova(ev, smoke=args.smoke)
            info, names = {"control_pool": pool, "cells": "eval_subset"}, ev.obs_names
        elif m == "scvi":
            z, model = gb.run_scvi(adata, smoke=args.smoke)
            model.save(str(models / f"scvi{suffix}"), overwrite=True)
            info, names = {"n_latent": gb.N_LATENT}, adata.obs_names
        else:
            z = gb.run_sccobra(adata, smoke=args.smoke, outdir=str(models / f"sccobra{suffix}"))
            info, names = {"max_iteration": 20 if args.smoke else 30000}, adata.obs_names
        info["minutes"] = round((time.time() - t) / 60, 1)
        baselines.save_embedding(m + suffix, z, names, info)
        print(m, z.shape, f"{info['minutes']} min", flush=True)
        del z
        gc.collect()


if __name__ == "__main__":
    main()
