"""Amendment 13, EXPLORATORY (2026-12-09): MrVI's two spaces as an integration method, through the frozen Gur test.

| Setting | Value |
|---|---|
| Data | config.GUR_DATA: the same 86,522 cells, 3,000 HVG, raw counts as every method in Table 2 |
| Model | scvi.external.MRVI; sample_key = person (Gur samples merged per person, src/gur.py), batch_key = dataset, no labels |
| Size | n_latent = n_latent_u = 10 (same as the other methods); max 200 epochs, early stopping, batch 256; seeds 0-2 |
| Output | embeddings_gur/mrvi_z[_s1|_s2].npy (sample-aware z, primary) and mrvi_u[...].npy (sample-blind u) |
Scored by scripts/gur_person_ci.py (families "MrVI z" and "MrVI u").
Usage: python scripts/run_mrvi_integration.py [--smoke] [--seeds 0 1 2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402

from src import config, gur  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    args = ap.parse_args()
    import scvi
    from scvi.external import MRVI
    a = ad.read_h5ad(config.GUR_DATA)
    a.X = a.X.tocsr()
    a.obs = gur.to_person_level(a.obs)
    a.obs["person"] = a.obs.donor_key.astype(str).astype("category")
    a.obs["dataset"] = a.obs.dataset.astype(str).astype("category")
    if args.smoke:
        a = a[np.random.default_rng(0).choice(a.n_obs, 4000, replace=False)].copy()
    print("cells", a.n_obs, "people", a.obs.person.nunique(), "datasets", a.obs.dataset.nunique(), flush=True)
    for k in args.seeds:
        t = time.time()
        scvi.settings.seed = config.SEED + k
        b = a.copy()
        MRVI.setup_anndata(b, sample_key="person", batch_key="dataset")
        model = MRVI(b, n_latent=10, n_latent_u=10)
        model.train(max_epochs=2 if args.smoke else 200, batch_size=256, early_stopping=not args.smoke)
        info = {"seed": config.SEED + k, "epochs": int(len(model.history["elbo_validation"]))
                if "elbo_validation" in model.history else None, "seconds": None}
        for space, give_z in (("z", True), ("u", False)):
            z = model.get_latent_representation(give_z=give_z)
            n = f"mrvi_{space}" + (f"_s{k}" if k else "") + ("_smoke" if args.smoke else "")
            np.save(config.GUR_EMB / f"{n}.npy", np.asarray(z, dtype=np.float32))
            np.save(config.GUR_EMB / f"{n}.obs_names.npy", np.asarray(b.obs_names, dtype=str))
            info["seconds"] = round(time.time() - t)
            (config.GUR_EMB / f"{n}.json").write_text(json.dumps({"method": n, "space": space, **info}, indent=2))
        print(time.strftime("%H:%M:%S"), f"mrvi seed {k}: {round(time.time() - t)}s", flush=True)


if __name__ == "__main__":
    main()
