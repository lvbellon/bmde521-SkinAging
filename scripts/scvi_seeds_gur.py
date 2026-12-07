"""Seed variance of the plain scVI baseline on the Gur evaluation data (2026-12-07).

The scVI baseline in gur_external.csv / nonlinear_probe.csv is ONE run (seed config.SEED): Gur donor AUC 0.70 linear.
scVI-Age at lambda 0 (same architecture, no age loss) scores 0.79-0.81 in all 3 seeds. If plain scVI with other seeds
also reaches ~0.80, the "setup gain" and part of the "integration loses age signal" claim are one unlucky run.

Trains plain scVI (src/gpu_baselines.run_scvi, unchanged settings) with seed SEED (re-run, checks reproducibility),
SEED+1, SEED+2 and saves embeddings_gur/scvi_seed{0,1,2}.npy (+ obs_names, json) for evaluate_gur.py and
nonlinear_probe.py.
Usage: python scripts/scvi_seeds_gur.py
"""
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402

from src import config  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

_spec = importlib.util.spec_from_file_location("rge", Path(__file__).with_name("run_gur_external.py"))
rge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rge)

adata = ad.read_h5ad(rge.DATA)
adata.X = adata.X.tocsr()
for k in range(3):
    t = time.time()
    z, model = gb.run_scvi(adata, seed=config.SEED + k)
    rge.save(f"scvi_seed{k}", z, adata.obs_names, {"seed": config.SEED + k,
                                                    "epochs": int(len(model.history["elbo_train"]))})
    print(time.strftime("%H:%M:%S"), f"scvi seed {k}: {time.time() - t:.0f}s", flush=True)
