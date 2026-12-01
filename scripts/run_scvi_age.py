"""Train scVI-Age (src/scvi_age.py) for a grid of (lambda_age, lambda_adv), on the evaluation subset + external Gur data
(combined_hvg_gur.h5ad, 86,522 cells; same data as the Gur baselines). Gur and test donors never enter the age loss.

Each run is saved as <data>/processed/embeddings_gur/scvi_age_la<lambda_age>_ad<lambda_adv>[_shuffled].npy (+ .json).
Usage: python scripts/run_scvi_age.py                      (default grid)
       python scripts/run_scvi_age.py --runs 100:10 100:10:shuffled 10:0@1   (@n = seed offset n)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402

from src import config, scvi_age  # noqa: E402

DATA = config.PROCESSED_DIR / "combined_hvg_gur.h5ad"
EMB = config.PROCESSED_DIR / "embeddings_gur"
DEFAULT = ["0:0", "0:10", "0:100", "10:0", "100:0", "1000:0", "100:10", "1000:10"]


def name(la, ad_, shuffle, seed=0):
    fmt = lambda v: f"{v:g}"  # noqa: E731
    return (f"scvi_age_la{fmt(la)}_ad{fmt(ad_)}" + ("_shuffled" if shuffle else "")
            + (f"_s{seed}" if seed else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=DEFAULT, help="lambda_age:lambda_adv[:shuffled]")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    adata = ad.read_h5ad(DATA)
    adata.X = adata.X.tocsr()
    if args.smoke:
        adata = adata[np.random.default_rng(0).choice(adata.n_obs, 4000, replace=False)].copy()
    EMB.mkdir(exist_ok=True)
    for r in args.runs:
        r, _, seed = r.partition("@")
        seed = int(seed or 0)
        parts = r.split(":")
        la, ad_ = float(parts[0]), float(parts[1])
        shuffle = len(parts) > 2 and parts[2] == "shuffled"
        n = name(la, ad_, shuffle, seed) + ("_smoke" if args.smoke else "")
        t = time.time()
        z, model, info = scvi_age.run_scvi_age(adata, lambda_age=la, lambda_adv=ad_, shuffle=shuffle, smoke=args.smoke,
                                                seed=config.SEED + seed)
        h = model.history
        info["seed"] = config.SEED + seed
        info.update({k: float(h[k].iloc[-1, 0]) for k in ("elbo_train", "age_loss_train", "adv_loss_train") if k in h},
                    seconds=round(time.time() - t))
        np.save(EMB / f"{n}.npy", z.astype(np.float32))
        np.save(EMB / f"{n}.obs_names.npy", np.asarray(adata.obs_names, dtype=str))
        (EMB / f"{n}.json").write_text(json.dumps({"method": n, **info}, indent=2))
        print(time.strftime("%H:%M:%S"), n, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}),
              flush=True)


if __name__ == "__main__":
    main()
