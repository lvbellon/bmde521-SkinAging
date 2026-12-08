"""Gur 2022 fibroblasts as an EXTERNAL real-age test dataset (26th dataset; never used for training or tuning).

| Step | What | Output |
|---|---|---|
| build | Evaluation subset (<= 500 cells per donor, 71,129 cells) + Gur healthy fibroblasts with age (raw counts on our 3,000 HVG; genes missing in Gur = 0), dataset label `Gur_2022_external`, split `external` | <data>/processed/combined_hvg_gur.h5ad |
| run | Every baseline on that data, 10 dimensions: PCA, Harmony, scVI, CellANOVA (same control pool), scCobra | <data>/processed/embeddings_gur/<method>.npy |

Source: human dermal fibroblast atlas (Steele et al. 2025; CELLxGENE dataset e0df3c48), author label Gur_2022.
Usage: python scripts/run_gur_external.py build
       python scripts/run_gur_external.py run [pca harmony scvi cellanova sccobra]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from src import baselines, config  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

ATLAS = Path.home() / "bmde521_data" / "external" / "steele" / "human_dermal_fibroblast_atlas.h5ad"
DATA = config.GUR_DATA   # SKIN_GUR_VARIANT selects the gene-set variant
EMB = config.GUR_EMB
GUR = "Gur_2022_external"
N_DIMS = 10
METHODS = ["pca", "harmony", "scvi", "cellanova", "sccobra"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def age_group(a):
    return "young" if config.ADULT_MIN <= a < config.YOUNG_MAX else ("old" if a >= config.OLD_MIN else "middle")


def build():
    # REPRODUCIBILITY NOTE (2026-12-08, code review): combined_hvg_gur.h5ad used for EVERY reported result was built on
    # 2026-12-01 by commit ac20d95: Gur donor_id = SAMPLE id (91), at most 500 cells per SAMPLE (15,393 cells).
    # Evaluations convert samples to the 53 people afterwards (src/gur.to_person_level). The code below (since
    # 35b8a72) writes PERSON ids and so subsamples <= 500 cells per PERSON: a different cell set. To reproduce the
    # reported results, run build() from commit ac20d95 (git show ac20d95:scripts/run_gur_external.py).
    base = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    base = base[np.load(baselines.EMB_DIR / "eval_subset.obs_names.npy")].copy()
    a = ad.read_h5ad(ATLAS)
    o = a.obs
    age = pd.to_numeric(o.development_stage.astype(str).str.extract(r"(\d+)-year")[0], errors="coerce")
    m = ((o.Author.astype(str) == "Gur_2022") & (o.disease.astype(str) == "normal") & age.notna()).values
    raw = a.raw.to_adata()[m]
    name_map = a.var["feature_name"].astype(str)
    sym = pd.Series(raw.var_names).map(name_map).fillna(pd.Series(raw.var_names)).values
    X = sp.csr_matrix(raw.X)
    # sum duplicate symbols, then align to our HVG (missing genes = 0)
    col = pd.Series(np.arange(len(sym)), index=sym)
    idx = {g: col[g].values if isinstance(col[g], pd.Series) else np.array([col[g]]) for g in base.var_names if g in col.index}
    G = sp.lil_matrix((len(sym), base.n_vars))
    for j, g in enumerate(base.var_names):
        if g in idx:
            for i in idx[g]:
                G[i, j] = 1.0
    Xg = sp.csr_matrix(X @ G.tocsr())
    Xg.data = np.rint(Xg.data)
    donors = ("Gur-22-" + o["Donor identifier"].astype(str)).values[m]   # PERSON (53); was the sample id (fixed 2026-12-05)
    obs = pd.DataFrame(index=[f"gur_{i}" for i in raw.obs_names])
    obs["donor_id"] = donors
    obs["sample_id"] = o.donor_id.astype(str).values[m]
    obs["sex"] = o.sex.astype(str).values[m]
    obs["region_1"] = "unknown"
    obs["technology"] = "MARS-seq"
    obs["site_condition"] = "healthy"
    obs["cell_type"] = "Fibroblasts"
    obs["dataset"] = GUR
    obs["file"] = "steele_atlas"
    obs["donor_key"] = GUR + "|" + obs.donor_id
    obs["age_used"] = age.values[m].astype(float)
    obs["age_group"] = [age_group(x) for x in obs.age_used]
    obs["age_source"] = "years"
    obs["split"] = "external"
    obs["age_label_ok"] = True
    obs["n_counts"] = np.asarray(Xg.sum(1)).ravel().astype(np.float32)
    keep = obs.n_counts.values > 0
    gur = ad.AnnData(Xg[keep], obs=obs[keep], var=pd.DataFrame(index=base.var_names))
    gur = gb.subsample_per_donor(gur, 500)
    cols = list(base.obs.columns)
    comb = ad.concat([base, gur], join="outer")
    comb.obs = comb.obs[cols]
    for c in cols:
        if comb.obs[c].dtype == object:
            comb.obs[c] = comb.obs[c].astype("category")
    comb.obs["age_label_ok"] = comb.obs["age_label_ok"].astype(bool)
    comb.uns["gur_external"] = {"source": "CELLxGENE e0df3c48 (Steele et al. 2025 atlas), Author == Gur_2022, normal",
                                "hvg_present_in_gur": int(len(idx)), "n_cells": int(gur.n_obs),
                                "n_donors": int(gur.obs.donor_id.nunique())}
    comb.write_h5ad(DATA)
    log(f"built {DATA.name}: {comb.shape}; Gur {gur.n_obs} cells, {gur.obs.donor_id.nunique()} donors, "
        f"{len(idx)} of {base.n_vars} HVG present; median counts per Gur cell {np.median(gur.obs.n_counts):.0f} "
        f"(ours: {np.median(base.obs.n_counts):.0f})")
    print(gur.obs.drop_duplicates("donor_id").age_group.value_counts().to_string())


def save(name, z, names, info=None):
    EMB.mkdir(parents=True, exist_ok=True)
    np.save(EMB / f"{name}.npy", np.asarray(z, dtype=np.float32))
    np.save(EMB / f"{name}.obs_names.npy", np.asarray(names, dtype=str))
    (EMB / f"{name}.json").write_text(json.dumps({"method": name, "shape": list(np.shape(z)), **(info or {})}))


def run(methods):
    adata = ad.read_h5ad(DATA)
    adata.X = adata.X.tocsr()
    log(adata.shape, "methods:", methods)
    if {"pca", "harmony"} & set(methods):
        t = time.time()
        pcs = baselines.pca(adata)
        save("unintegrated_pca_d10", pcs[:, :N_DIMS], adata.obs_names)
        if "harmony" in methods:
            save("harmony_d10", baselines.harmony(np.ascontiguousarray(pcs[:, :N_DIMS]), adata.obs), adata.obs_names)
        log("pca + harmony", f"{time.time() - t:.0f}s")
    if "scvi" in methods:
        t = time.time()
        z, _ = gb.run_scvi(adata)
        save("scvi", z, adata.obs_names)
        log("scvi", f"{time.time() - t:.0f}s")
    if "cellanova" in methods:
        t = time.time()
        pool = gb.cellanova_control_pool(adata[adata.obs.dataset != GUR])
        z, pool = gb.run_cellanova(adata, n_pcs=N_DIMS, control_pool=pool)
        save("cellanova_d10", z, adata.obs_names, {"control_pool": pool})
        log("cellanova", f"{time.time() - t:.0f}s")
    if "sccobra" in methods:
        t = time.time()
        z = gb.run_sccobra(adata, outdir=str(config.PROCESSED_DIR.parent / "models" / "sccobra_gur"))
        save("sccobra", z, adata.obs_names)
        log("sccobra", f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(sys.argv[2:] or METHODS)
