"""Extra seeds for the Gur scorecard (2026-12-07): is scVI-Age v2 really above scVI, and are the baselines stable?

| Group | Runs | Saved as (embeddings_gur/) |
|---|---|---|
| gpu | plain scVI seeds --scvi-seeds (default 3-9; 0-2 from scvi_seeds_gur.py) | scvi_seed<k> |
| cpu | Harmony seeds 0-2 (on the same PCA as harmony_d10; s0 = re-run of the baseline); scCobra seeds 0-2 (seed 124 + k; s0 = re-run of the baseline) | harmony_d10_s<k>, sccobra_s<k> |

scVI-Age v2 lambda 10 extra seeds come from scripts/run_scvi_age.py --version v2 --runs 10:0@3 ... 10:0@9.
PCA and CellANOVA are deterministic up to a fixed PCA seed and get no extra seeds.
Usage: python scripts/seed_runs_gur.py gpu | cpu
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402

from src import baselines, config  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

_spec = importlib.util.spec_from_file_location("rge", Path(__file__).with_name("run_gur_external.py"))
rge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rge)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


adata = ad.read_h5ad(rge.DATA)
adata.X = adata.X.tocsr()
if sys.argv[1] == "gpu":
    for k in range(3, 10):
        t = time.time()
        z, model = gb.run_scvi(adata, seed=config.SEED + k)
        rge.save(f"scvi_seed{k}", z, adata.obs_names, {"seed": config.SEED + k,
                                                        "epochs": int(len(model.history["elbo_train"]))})
        log(f"scvi seed {k}: {time.time() - t:.0f}s")
else:
    pcs = np.load(rge.EMB / "unintegrated_pca_d10.npy")
    for k in (0, 1, 2):
        rge.save(f"harmony_d10_s{k}", baselines.harmony(np.ascontiguousarray(pcs), adata.obs, seed=config.SEED + k),
                 adata.obs_names, {"seed": config.SEED + k})
        log(f"harmony seed {k}")
    for k in (0, 1, 2):
        t = time.time()
        z = gb.run_sccobra(adata, seed=124 + k,
                           outdir=str(config.PROCESSED_DIR.parent / "models" / f"sccobra_gur_s{k}"))
        rge.save(f"sccobra_s{k}", z, adata.obs_names, {"seed": 124 + k})
        log(f"sccobra seed {k}: {time.time() - t:.0f}s")
