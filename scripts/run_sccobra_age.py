"""Train scCobra-Age (src/sccobra_age.py) for a list of lambda_age values and seeds, on the evaluation subset + external
Gur data (combined_hvg_gur.h5ad; same data and settings as the scCobra Gur baseline). CPU (the Apple GPU is not faster).

Each run: <data>/processed/embeddings_gur/sccobra_age_la<lambda>[_shuffled][_s<seed>].npy (+ .json).
Usage: python scripts/run_sccobra_age.py --runs 0 10 30 10:shuffled 0@1 10@1 ...   (@n = seed offset n)

v2 (--version v2; src/sccobra_age.py): runs are lambda_age/lambda_dage[:shuffled][@seed], e.g. 10/10 10/30:shuffled@1;
names sccobra_age2_la<lambda_age>_d<lambda_dage>[_shuffled][_s<seed>]. Fixed v2 settings: donor-level loss,
noise 0.5 on z before the latent head, head L2 0.1, 20% of the age-training donors held out as a memorisation monitor.

v3 (--version v3): scCobra-Age WITHOUT the GAN (no_gan; src/sccobra_age.py) and the v2 latent settings; runs are
lambda_age[:shuffled][@seed]; names sccobra_age3_la<lambda_age>[_shuffled][_s<seed>]. la0 = the no-GAN base model.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402

from src import config, sccobra_age  # noqa: E402

DATA = config.PROCESSED_DIR / "combined_hvg_gur.h5ad"
EMB = config.PROCESSED_DIR / "embeddings_gur"
MODELS = config.PROCESSED_DIR.parent / "models" / "sccobra_age"


V2 = dict(donor_level=True, z_noise=0.5, head_l2=0.1, val_frac=0.2)


def name(la, shuffle, seed, dla=None, version="v1"):
    if version == "v3":
        base = f"sccobra_age3_la{la:g}"
    else:
        base = f"sccobra_age_la{la:g}" if dla is None else f"sccobra_age2_la{la:g}_d{dla:g}"
    return base + ("_shuffled" if shuffle else "") + (f"_s{seed}" if seed else "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="lambda_age[:shuffled][@seed]")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--version", default="v1", choices=["v1", "v2", "v3"])
    args = p.parse_args()
    adata = ad.read_h5ad(DATA)
    adata.X = adata.X.tocsr()
    if args.smoke:
        adata = adata[np.random.default_rng(0).choice(adata.n_obs, 4000, replace=False)].copy()
    MODELS.mkdir(parents=True, exist_ok=True)
    for r in args.runs:
        r, _, seed = r.partition("@")
        seed = int(seed or 0)
        la, _, sh = r.partition(":")
        shuffle = sh == "shuffled"
        la, _, dla = la.partition("/")
        la = float(la)
        dla = float(dla or 0) if args.version == "v2" else None
        extra = {} if dla is None else dict(V2, lambda_dage=dla)
        if args.version == "v3":
            extra = dict(V2, no_gan=True)
        n = name(la, shuffle, seed, dla, args.version) + ("_smoke" if args.smoke else "")
        if (EMB / f"{n}.npy").exists() and not args.smoke:
            print("exists, skipped:", n, flush=True)
            continue
        t = time.time()
        z, info = sccobra_age.run_sccobra_age(adata, lambda_age=la, shuffle=shuffle, seed=seed, smoke=args.smoke,
                                              device="cpu", checkpoint=str(MODELS / f"{n}.pt"), **extra)
        info["seconds"] = round(time.time() - t)
        np.save(EMB / f"{n}.npy", z.astype(np.float32))
        np.save(EMB / f"{n}.obs_names.npy", np.asarray(adata.obs_names, dtype=str))
        (EMB / f"{n}.json").write_text(json.dumps({"method": n, **info}, indent=2))
        print(time.strftime("%H:%M:%S"), n, json.dumps({k: v for k, v in info.items() if k not in ("losses_last_epoch", "val_losses_by_epoch")}),
              "| last epoch:", json.dumps(info.get("losses_last_epoch", {})),
              flush=True)


if __name__ == "__main__":
    main()
