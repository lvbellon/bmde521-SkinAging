"""Phase 2 F: fibroblast-only integration (docs/p2_fibro_preregistration.md, written before this ran). 2026-12-15.

| Step | What | Output |
|---|---|---|
| build | combined_hvg_gur.h5ad, cell_type == Fibroblasts (26,284 cells, Gur 15,393) | <data>/processed/combined_hvg_gur_fibro.h5ad |
| run <method> | pca, harmony, scvi, cellanova, sccobra (seeds as pre-registered) | <data>/processed/embeddings_gur_fibro/*.npy |
| eval | frozen endpoint + 119-pair p + continuous age + iLISI / Gur mixing; vs scVI and vs full tissue | results/tables/p2_fibro*.csv |

Phase 2 only: no result enters the Dec 22 report (user decision 2026-12-15).
Usage: python scripts/p2_fibro.py build | run pca harmony scvi cellanova sccobra | eval
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402

from src import baselines, config, gur  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

GUR = "Gur_2022_external"
DATA = config.PROCESSED_DIR / "combined_hvg_gur_fibro.h5ad"
EMB = config.PROCESSED_DIR / "embeddings_gur_fibro"
N = 10
FAMILIES = {
    "No integration (PCA)": ["fibro_pca_d10"],
    "Harmony": [f"fibro_harmony_s{i}" for i in range(3)],
    "CellANOVA": ["fibro_cellanova_d10"],
    "scCobra": [f"fibro_sccobra_s{i}" for i in range(3)],
    "scVI": [f"fibro_scvi_seed{i}" for i in range(10)],
}
FULL = {"No integration (PCA)": ["unintegrated_pca_d10"], "Harmony": [f"harmony_d10_s{i}" for i in range(3)],
        "CellANOVA": ["cellanova_d10"], "scCobra": [f"sccobra_s{i}" for i in range(3)],
        "scVI": [f"scvi_seed{i}" for i in range(10)]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(name, z, names, info=None):
    EMB.mkdir(parents=True, exist_ok=True)
    np.save(EMB / f"{name}.npy", np.asarray(z, dtype=np.float32))
    np.save(EMB / f"{name}.obs_names.npy", np.asarray(names, dtype=str))
    (EMB / f"{name}.json").write_text(json.dumps({"method": name, **(info or {})}))
    log("saved", name, z.shape)


def build():
    a = ad.read_h5ad(config.GUR_DATA)
    f = a[a.obs.cell_type.astype(str) == "Fibroblasts"].copy()
    f.write_h5ad(DATA)
    log("built", f.shape, "Gur", int((f.obs.dataset == GUR).sum()))


def run(methods):
    a = ad.read_h5ad(DATA)
    if {"pca", "harmony"} & set(methods):
        pcs = baselines.pca(a)
        save("fibro_pca_d10", pcs[:, :N], a.obs_names)
        if "harmony" in methods:
            for s in range(3):
                save(f"fibro_harmony_s{s}", baselines.harmony(np.ascontiguousarray(pcs[:, :N]), a.obs, seed=s),
                     a.obs_names, {"seed": s})
    if "scvi" in methods:
        for s in range(10):
            if not (EMB / f"fibro_scvi_seed{s}.npy").exists():
                z, _ = gb.run_scvi(a, seed=s)
                save(f"fibro_scvi_seed{s}", z, a.obs_names, {"seed": s})
    if "cellanova" in methods:
        pool = gb.cellanova_control_pool(a[a.obs.dataset != GUR])
        log("CellANOVA control pool", pool)
        z, pool = gb.run_cellanova(a, n_pcs=N, control_pool=pool)
        save("fibro_cellanova_d10", z, a.obs_names, {"control_pool": pool})
    if "sccobra" in methods:
        for s in range(3):
            if not (EMB / f"fibro_sccobra_s{s}.npy").exists():
                z = gb.run_sccobra(a, seed=124 + s,
                                   outdir=str(config.PROCESSED_DIR.parent / "models" / f"sccobra_gur_fibro_s{s}"))
                save(f"fibro_sccobra_s{s}", z, a.obs_names, {"seed": 124 + s})


def evaluate_all():
    import pandas as pd
    from p2_eval_common import evaluate
    a = ad.read_h5ad(DATA)
    obs = gur.to_person_level(a.obs)
    embs = {}
    for v in FAMILIES.values():
        for m in v:
            embs[m] = pd.DataFrame(np.load(EMB / f"{m}.npy"),
                                   index=np.load(EMB / f"{m}.obs_names.npy")).reindex(obs.index).values
    t1, t2 = evaluate(obs, embs, FAMILIES, "scVI", full_tissue=FULL, prefix="p2_fibro")
    log("\n" + t1.round(3).to_string() + "\n\n" + t2.round(3).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "run":
        run(sys.argv[2:])
    else:
        evaluate_all()
