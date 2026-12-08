"""Extra seeds for the Gur scorecard (2026-12-07): is scVI-Age v2 really above scVI, and are the baselines stable?

| Group | Runs | Saved as (embeddings_gur/) |
|---|---|---|
| gpu | plain scVI seeds 3-9 (0-2 from scvi_seeds_gur.py) | scvi_seed<k> |
| harmony | Harmony seeds 0-2 on the same PCA as harmony_d10 (s0 = re-run of the baseline) | harmony_d10_s<k> |
| sccobra | scCobra seeds 0-2 (seed 124 + k; s0 = re-run of the baseline) | sccobra_s<k> |

scVI-Age v2 lambda 10 extra seeds come from scripts/run_scvi_age.py --version v2 --runs 10:0@3 ... 10:0@9.
PCA and CellANOVA are deterministic up to a fixed PCA seed and get no extra seeds.
The main guard matters: scCobra's data loader starts worker processes that re-import this file on macOS.
Usage: python scripts/seed_runs_gur.py gpu | harmony | sccobra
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


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main(group):
    spec = importlib.util.spec_from_file_location("rge", Path(__file__).with_name("run_gur_external.py"))
    rge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rge)
    adata = ad.read_h5ad(rge.DATA)
    adata.X = adata.X.tocsr()
    if group == "gpu":
        for k in range(3, 10):
            t = time.time()
            z, model = gb.run_scvi(adata, seed=config.SEED + k)
            rge.save(f"scvi_seed{k}", z, adata.obs_names, {"seed": config.SEED + k,
                                                            "epochs": int(len(model.history["elbo_train"]))})
            log(f"scvi seed {k}: {time.time() - t:.0f}s")
    elif group == "harmony":
        pcs = np.load(rge.EMB / "unintegrated_pca_d10.npy")
        for k in (0, 1, 2):
            z = baselines.harmony(np.ascontiguousarray(pcs), adata.obs, seed=config.SEED + k)
            rge.save(f"harmony_d10_s{k}", z, adata.obs_names, {"seed": config.SEED + k})
            log(f"harmony seed {k}")
    elif group == "sccobra":
        for k in (0, 1, 2):
            t = time.time()
            z = gb.run_sccobra(adata, seed=124 + k,
                               outdir=str(config.PROCESSED_DIR.parent / "models" / f"sccobra_gur_s{k}"))
            rge.save(f"sccobra_s{k}", z, adata.obs_names, {"seed": 124 + k})
            log(f"sccobra seed {k}: {time.time() - t:.0f}s")
    else:
        raise SystemExit(f"unknown group {group!r}")


if __name__ == "__main__":
    main(sys.argv[1])
